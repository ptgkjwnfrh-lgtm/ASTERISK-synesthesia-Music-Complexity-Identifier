"""Shared, lazily computed analysis representations.

All extractors draw from one ``AnalysisContext`` so that every axis sees the
same decoded signal, the same STFT, and the same beat hypothesis. Each cached
representation is deterministic for fixed bytes + configuration.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ..audio import Audio

HOP = 512
N_FFT = 2048


@dataclass
class BeatHypothesis:
    tempo_bpm: float
    beat_times: np.ndarray
    beat_frames: np.ndarray
    pulse_clarity: float  # peak prominence of the global tempogram, 0..1
    supported: bool
    reasons: tuple[str, ...]


def entropy_bits(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    p = p / p.sum()
    return float(-(p * np.log2(p)).sum())


def block_bootstrap_se(series: np.ndarray, stat=np.mean, block: int = 20, n_boot: int = 200, seed: int = 0) -> float | None:
    """Moving-block bootstrap SE (Künsch, 1989) for statistics of a time series."""
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 2 * block:
        return None
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    vals = np.empty(n_boot)
    idx = np.arange(block)
    for b in range(n_boot):
        sample = x[(starts[b][:, None] + idx[None, :]).ravel()[:n]]
        vals[b] = stat(sample)
    return float(np.std(vals, ddof=1))


class AnalysisContext:
    def __init__(self, audio: Audio):
        self.audio = audio
        self.sr = audio.sr
        self.y = np.ascontiguousarray(audio.mono, dtype=np.float32)
        self.duration = audio.duration_s

    # ---- spectral -------------------------------------------------------
    @cached_property
    def stft_mag(self) -> np.ndarray:
        import librosa

        return np.abs(librosa.stft(self.y, n_fft=N_FFT, hop_length=HOP))

    @cached_property
    def frame_times(self) -> np.ndarray:
        import librosa

        return librosa.frames_to_time(np.arange(self.stft_mag.shape[1]), sr=self.sr, hop_length=HOP)

    @cached_property
    def hpss(self) -> tuple[np.ndarray, np.ndarray]:
        import librosa

        return librosa.effects.hpss(self.y)

    @cached_property
    def rms(self) -> np.ndarray:
        import librosa

        return librosa.feature.rms(S=self.stft_mag, frame_length=N_FFT, hop_length=HOP)[0]

    @cached_property
    def active_frames(self) -> np.ndarray:
        """Frames more than 50 dB below the loudest are not evidence."""
        db = 20 * np.log10(np.maximum(self.rms, 1e-10))
        return db > (db.max() - 50.0)

    @cached_property
    def cqt_mag(self) -> np.ndarray:
        import librosa

        return np.abs(librosa.cqt(self.y, sr=self.sr, hop_length=HOP, n_bins=84, bins_per_octave=12))

    @cached_property
    def tuning(self) -> float:
        import librosa

        return float(librosa.estimate_tuning(y=self.hpss[0], sr=self.sr))

    @cached_property
    def chroma(self) -> np.ndarray:
        import librosa

        return librosa.feature.chroma_cqt(y=self.hpss[0], sr=self.sr, hop_length=HOP, tuning=self.tuning)

    @cached_property
    def mfcc(self) -> np.ndarray:
        import librosa

        mel = librosa.feature.melspectrogram(S=self.stft_mag**2, sr=self.sr, n_mels=64)
        return librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=20)

    # ---- temporal -------------------------------------------------------
    @cached_property
    def onset_env(self) -> np.ndarray:
        import librosa

        return librosa.onset.onset_strength(y=self.y, sr=self.sr, hop_length=HOP)

    @cached_property
    def onset_frames(self) -> np.ndarray:
        import librosa

        return librosa.onset.onset_detect(onset_envelope=self.onset_env, sr=self.sr, hop_length=HOP, units="frames")

    @cached_property
    def onset_times(self) -> np.ndarray:
        import librosa

        return librosa.frames_to_time(self.onset_frames, sr=self.sr, hop_length=HOP)

    @cached_property
    def band_onset_env(self) -> np.ndarray:
        """Onset strength in four frequency bands (layer-independence evidence)."""
        import librosa

        mel = librosa.feature.melspectrogram(S=self.stft_mag**2, sr=self.sr, n_mels=64)
        return librosa.onset.onset_strength_multi(
            S=librosa.power_to_db(mel), sr=self.sr, hop_length=HOP, channels=[0, 8, 20, 40, 64]
        )

    @cached_property
    def beats(self) -> BeatHypothesis:
        import librosa

        env = self.onset_env
        reasons: list[str] = []
        tempo, frames = librosa.beat.beat_track(onset_envelope=env, sr=self.sr, hop_length=HOP, units="frames")
        tempo = float(np.atleast_1d(tempo)[0])
        times = librosa.frames_to_time(frames, sr=self.sr, hop_length=HOP)
        # pulse clarity: prominence of the strongest tempogram autocorrelation peak
        tg = librosa.feature.tempogram(onset_envelope=env, sr=self.sr, hop_length=HOP)
        ac = tg.mean(axis=1)
        ac = ac / max(ac[0], 1e-12)
        lags = np.arange(len(ac))
        bpm = 60.0 * self.sr / (HOP * np.maximum(lags, 1))
        rng = (bpm >= 40) & (bpm <= 240)
        clarity = float(np.clip(ac[rng].max(), 0, 1)) if rng.any() else 0.0
        if len(times) < 8:
            reasons.append("too_few_beats")
        if clarity < 0.1:
            reasons.append("no_supported_pulse")
        return BeatHypothesis(tempo, times, frames, clarity, not reasons, tuple(reasons))

    @cached_property
    def beat_chroma(self) -> np.ndarray | None:
        import librosa

        b = self.beats
        if not b.supported:
            return None
        return librosa.util.sync(self.chroma, b.beat_frames, aggregate=np.median)

    @cached_property
    def beat_mfcc(self) -> np.ndarray | None:
        import librosa

        b = self.beats
        if not b.supported:
            return None
        return librosa.util.sync(self.mfcc, b.beat_frames, aggregate=np.mean)

    @cached_property
    def f0(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """pYIN f0 on the harmonic component (Mauch & Dixon, ICASSP 2014)."""
        import librosa

        f0, voiced, prob = librosa.pyin(
            self.hpss[0], fmin=65.0, fmax=1050.0, sr=self.sr, frame_length=2048, hop_length=HOP
        )
        return f0, voiced, prob
