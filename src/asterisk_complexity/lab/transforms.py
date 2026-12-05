"""Audio-level counterfactual transformations (spec §11).

Invariance transforms should leave scores inside the equivalence margins;
degradations (hiss, reverb, delay, clipping) are robustness probes that may
legitimately move timbre/dynamics but must not create complexity on
structure axes.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np

Transform = Callable[[np.ndarray, int], np.ndarray]


def gain(db: float) -> Transform:
    return lambda x, sr: x * 10 ** (db / 20)


def resample_roundtrip(mid_sr: int) -> Transform:
    def f(x, sr):
        import librosa

        y = librosa.resample(x, orig_sr=sr, target_sr=mid_sr, res_type="soxr_hq")
        z = librosa.resample(y, orig_sr=mid_sr, target_sr=sr, res_type="soxr_hq")
        return librosa.util.fix_length(z, size=x.shape[-1], axis=-1)

    return f


def channel_swap(x: np.ndarray, sr: int) -> np.ndarray:
    return x[::-1].copy() if x.ndim == 2 and x.shape[0] == 2 else x


def transpose(semitones: float) -> Transform:
    def f(x, sr):
        import librosa

        return np.stack([librosa.effects.pitch_shift(c, sr=sr, n_steps=semitones) for c in np.atleast_2d(x)])

    return f


def tempo_scale(rate: float) -> Transform:
    def f(x, sr):
        import librosa

        return np.stack([librosa.effects.time_stretch(c, rate=rate) for c in np.atleast_2d(x)])

    return f


def add_hiss(snr_db: float, seed: int = 0) -> Transform:
    def f(x, sr):
        rng = np.random.default_rng(seed)
        p = np.mean(x**2)
        return x + rng.standard_normal(x.shape) * np.sqrt(p / 10 ** (snr_db / 10))

    return f


def add_reverb(rt60_s: float = 1.2, wet: float = 0.35, seed: int = 0) -> Transform:
    def f(x, sr):
        from scipy.signal import fftconvolve

        rng = np.random.default_rng(seed)
        n = int(rt60_s * sr)
        ir = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
        ir /= np.sqrt(np.sum(ir**2))
        y = np.stack([fftconvolve(c, ir)[: x.shape[-1]] for c in np.atleast_2d(x)])
        return (1 - wet) * x + wet * y

    return f


def add_delay(delay_s: float = 0.3, feedback: float = 0.4, taps: int = 4) -> Transform:
    def f(x, sr):
        y = x.copy()
        d = int(delay_s * sr)
        for k in range(1, taps + 1):
            if d * k >= x.shape[-1]:
                break
            y[..., d * k :] += (feedback**k) * x[..., : -d * k]
        return y / max(np.max(np.abs(y)), 1e-9) * np.max(np.abs(x))

    return f


def hard_clip(drive_db: float = 12.0) -> Transform:
    return lambda x, sr: np.clip(x * 10 ** (drive_db / 20), -1.0, 1.0)


def mono_fold(x: np.ndarray, sr: int) -> np.ndarray:
    m = np.atleast_2d(x).mean(axis=0)
    return np.stack([m, m])


def codec_roundtrip(codec: str = "libmp3lame", bitrate: str = "192k") -> Transform:
    """Lossy encode/decode with a pinned FFmpeg configuration. Raises
    RuntimeError when FFmpeg is unavailable, so the test is reported as not
    run rather than silently passed."""

    def f(x, sr):
        import soundfile as sf

        ff = shutil.which("ffmpeg")
        if ff is None:
            raise RuntimeError("ffmpeg_unavailable")
        with tempfile.TemporaryDirectory() as d:
            src, enc, dst = Path(d) / "a.wav", Path(d) / "a.mp3", Path(d) / "b.wav"
            sf.write(src, np.atleast_2d(x).T, sr, subtype="FLOAT")
            subprocess.run([ff, "-v", "error", "-y", "-i", str(src), "-c:a", codec, "-b:a", bitrate, str(enc)], check=True)
            subprocess.run([ff, "-v", "error", "-y", "-i", str(enc), "-ar", str(sr), str(dst)], check=True)
            y, _ = sf.read(dst, always_2d=True, dtype="float32")
        y = y.T
        n = x.shape[-1]
        # encoder priming delay: align by cross-correlation on the first channel
        a, b = np.atleast_2d(x)[0][: sr * 5], y[0][: sr * 5 + 4096]
        lag = int(np.argmax(np.correlate(b, a[:4096], mode="valid"))) if len(b) > 4096 else 0
        y = y[:, lag : lag + n]
        if y.shape[1] < n:
            y = np.pad(y, ((0, 0), (0, n - y.shape[1])))
        return y

    return f


INVARIANCE_SUITE: dict[str, Transform] = {
    "gain_-6dB": gain(-6.0),
    "gain_+3dB": gain(3.0),
    "resample_44100": resample_roundtrip(44100),
    "channel_swap": channel_swap,
    "codec_mp3_192k": codec_roundtrip(),
    "transpose_+2": transpose(2.0),
    "tempo_x1.06": tempo_scale(1.06),
}

DEGRADATION_SUITE: dict[str, Transform] = {
    "hiss_30dB": add_hiss(30.0),
    "reverb_1.2s": add_reverb(1.2),
    "delay_300ms": add_delay(0.3),
    "clip_12dB": hard_clip(12.0),
}
