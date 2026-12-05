"""Decoding and the technical-observation layer (spec §4, layer 1).

Decoding is pinned: the decoder name/version and the analysis sample rate are
recorded with every result so that identical bytes + configuration reproduce
identical scores (spec §12.5).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

ANALYSIS_SR = 22050
DECODER = f"libsndfile/{sf.__libsndfile_version__} via soundfile/{sf.__version__}"


@dataclass
class Audio:
    """Decoded audio. ``stereo`` is (channels, samples) at ANALYSIS_SR."""

    stereo: np.ndarray
    sr: int
    source_sr: int
    source_channels: int
    sha256: str
    decoder: str = DECODER

    @property
    def mono(self) -> np.ndarray:
        return self.stereo.mean(axis=0)

    @property
    def duration_s(self) -> float:
        return self.stereo.shape[1] / self.sr

    @property
    def is_stereo(self) -> bool:
        return self.stereo.shape[0] == 2 and not np.allclose(self.stereo[0], self.stereo[1], atol=1e-5)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x, dtype=np.float32).tobytes()).hexdigest()


def load(path: str | Path, sr: int = ANALYSIS_SR) -> Audio:
    import librosa

    data, src_sr = sf.read(str(path), always_2d=True, dtype="float32")
    x = data.T  # (channels, samples)
    return from_array(x, src_sr, sr=sr, sha256=sha256_file(path))


def from_array(x: np.ndarray, source_sr: int, sr: int = ANALYSIS_SR, sha256: str | None = None) -> Audio:
    import librosa

    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    n_ch = x.shape[0]
    if n_ch > 2:
        raise ValueError("more than two channels are out of scope for v1")
    if source_sr != sr:
        x = librosa.resample(x, orig_sr=source_sr, target_sr=sr, res_type="soxr_hq")
    return Audio(
        stereo=np.ascontiguousarray(x, dtype=np.float32),
        sr=sr,
        source_sr=source_sr,
        source_channels=n_ch,
        sha256=sha256 or sha256_array(x),
    )


# --------------------------------------------------------------------------
# Technical observation
# --------------------------------------------------------------------------


@dataclass
class TechnicalReport:
    duration_s: float
    channels: int
    source_sr: int
    peak_dbfs: float
    clipped_fraction: float
    silence_fraction: float
    dc_offset: float
    non_finite: bool
    integrated_lufs: float | None
    noise_floor_db: float
    music_fraction: float
    music_fraction_method: str
    problems: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def _frame_rms_db(y: np.ndarray, frame: int, hop: int) -> np.ndarray:
    import librosa

    rms = librosa.feature.rms(y=y, frame_length=frame, hop_length=hop, center=True)[0]
    return 20 * np.log10(np.maximum(rms, 1e-10))


def music_fraction_proxy(y: np.ndarray, sr: int, win_s: float = 3.0) -> np.ndarray:
    """Per-window music-likelihood proxy in [0, 1].

    Heuristic speech/music discrimination after Scheirer & Slaney (1997):
    speech shows strong ~4 Hz syllabic modulation and a high proportion of
    low-energy frames; music shows sustained tonal peaks. This is a declared
    *proxy* — a trained classifier (e.g. an AudioSet-derived model, spec §16.2)
    can replace it without changing the admission contract.
    """
    import librosa

    hop = 512
    win = int(win_s * sr / hop)
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop))
    flat = librosa.feature.spectral_flatness(S=S)[0]
    frame_rate = sr / hop
    out = []
    for s in range(0, max(1, len(rms) - win + 1), win):
        seg = rms[s : s + win]
        if len(seg) < win // 2 or seg.max() < 1e-4:
            out.append(np.nan)  # silence: not eligible
            continue
        env = seg - seg.mean()
        spec = np.abs(np.fft.rfft(env * np.hanning(len(env)))) ** 2
        freqs = np.fft.rfftfreq(len(env), d=1 / frame_rate)
        band = (freqs >= 3) & (freqs <= 6)
        mod4 = spec[band].sum() / max(spec[freqs > 0.5].sum(), 1e-12)
        low_energy = np.mean(seg < 0.5 * seg.mean())
        tonal = 1.0 - np.median(flat[s : s + win])
        # logistic combination; coefficients chosen so that clean speech
        # (mod4 ~ 0.4, low_energy ~ 0.5) scores low and sustained music high.
        z = 4.0 * tonal - 6.0 * mod4 - 3.0 * low_energy + 1.5
        out.append(1 / (1 + np.exp(-z)))
    return np.asarray(out, dtype=float)


def observe(audio: Audio) -> TechnicalReport:
    x = audio.stereo
    y = audio.mono
    sr = audio.sr
    problems: list[str] = []
    non_finite = not np.all(np.isfinite(x))
    if non_finite:
        problems.append("non_finite_samples")
        x = np.nan_to_num(x)
        y = np.nan_to_num(y)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    clipped = float(np.mean(np.abs(x) >= 0.999)) if x.size else 0.0
    db = _frame_rms_db(y, 2048, 512) if y.size else np.array([-200.0])
    silence = float(np.mean(db < -60.0))
    noise_floor = float(np.percentile(db, 5))
    lufs = None
    try:
        import pyloudnorm

        meter = pyloudnorm.Meter(sr)
        val = meter.integrated_loudness(x.T if x.shape[0] > 1 else x[0])
        lufs = float(val) if np.isfinite(val) else None
    except Exception:
        problems.append("loudness_unavailable")
    mf = music_fraction_proxy(y, sr) if y.size > sr else np.array([np.nan])
    eligible = mf[np.isfinite(mf)]
    music_fraction = float(np.mean(eligible > 0.5)) if eligible.size else 0.0
    if clipped > 0.01:
        problems.append("heavy_clipping")
    if silence > 0.5:
        problems.append("mostly_silent")
    return TechnicalReport(
        duration_s=audio.duration_s,
        channels=audio.source_channels,
        source_sr=audio.source_sr,
        peak_dbfs=float(20 * np.log10(max(peak, 1e-10))),
        clipped_fraction=clipped,
        silence_fraction=silence,
        dc_offset=float(np.mean(y)) if y.size else 0.0,
        non_finite=non_finite,
        integrated_lufs=lufs,
        noise_floor_db=noise_floor,
        music_fraction=music_fraction,
        music_fraction_method="scheirer_slaney_proxy_v1",
        problems=problems,
    )


# --------------------------------------------------------------------------
# Perceptual fingerprint (Haitsma & Kalker, 2002)
# --------------------------------------------------------------------------


def fingerprint(y: np.ndarray, sr: int) -> np.ndarray:
    """32-bit sub-fingerprints from 33 log-spaced bands, 300–2000 Hz.

    Bit F(n, m) = 1 iff E(n,m) - E(n,m+1) - (E(n-1,m) - E(n-1,m+1)) > 0,
    following Haitsma & Kalker, "A Highly Robust Audio Fingerprinting System",
    ISMIR 2002. Frames of 0.37 s with overlap 31/32 are approximated at the
    analysis rate with hop ~11.6 ms.
    """
    import librosa

    target = 5512
    z = librosa.resample(y, orig_sr=sr, target_sr=target, res_type="soxr_hq") if sr != target else y
    n_fft = 2048
    hop = 64
    S = np.abs(librosa.stft(z, n_fft=n_fft, hop_length=hop, window="hann")) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1 / target)
    edges = np.geomspace(300, 2000, 34)
    E = np.stack([S[(freqs >= lo) & (freqs < hi)].sum(axis=0) for lo, hi in zip(edges[:-1], edges[1:])])
    dE = E[:-1] - E[1:]  # (32, frames)
    bits = (dE[:, 1:] - dE[:, :-1]) > 0
    return bits.T.astype(np.uint8)  # (frames, 32)


def fingerprint_ber(a: np.ndarray, b: np.ndarray, max_offset: int = 64) -> float:
    """Minimum bit-error rate over small alignments. Haitsma & Kalker use a
    BER threshold of 0.35 for declaring a match."""
    best = 1.0
    n = min(len(a), len(b))
    if n < 32:
        return 1.0
    for off in range(-max_offset, max_offset + 1, 4):
        if off >= 0:
            x, y = a[off:n], b[: n - off]
        else:
            x, y = a[: n + off], b[-off:n]
        if len(x) < 32:
            continue
        best = min(best, float(np.mean(x != y)))
    return best


FINGERPRINT_MATCH_BER = 0.35
