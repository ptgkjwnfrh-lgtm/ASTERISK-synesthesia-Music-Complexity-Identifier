"""Timbre and sound-design evidence (spec §4.2).

MFCC statistics follow standard MIR practice (Logan, ISMIR 2000; Aucouturier &
Pachet 2004). The modulation feature measures 2–20 Hz envelope modulation per
band (cf. spectro-temporal modulation accounts of timbre, e.g. Elliott, Hamilton
& Theunissen, J. Acoust. Soc. Am. 133(1), 2013). Spatial features are invalid for mono input (spec §3.2).
"""

from __future__ import annotations

import numpy as np

from .context import AnalysisContext, block_bootstrap_se
from .record import EvidenceTier as T
from .record import FeatureRecord, SourceScope, Window, invalid, valid
from .sequence import foote_novelty, peak_pick

V = "timbre-1.0.1"


def extract(ctx: AnalysisContext) -> list[FeatureRecord]:
    import librosa

    win = Window(0.0, ctx.duration)
    out: list[FeatureRecord] = []
    act = ctx.active_frames
    M = ctx.mfcc[1:13, : len(act)][:, act]
    if M.shape[1] < 100:
        for n, u in [("mfcc_diversity", "MFCC variance"), ("spectral_centroid_spread", "octaves"),
                     ("spectral_flatness_mean", "ratio"), ("timbral_flux", "MFCC units/frame"),
                     ("transient_diversity", "bits"), ("harmonic_noise_variation", "std"),
                     ("modulation_depth", "ratio"), ("timbral_novelty_rate", "peaks/min"),
                     ("timbral_recurrence", "share"), ("spatial_motion", "std")]:
            out.append(invalid(n, u, ("too_few_active_frames",), version=V, window=win))
        return out

    out.append(valid("mfcc_diversity", float(np.trace(np.cov(M))), "MFCC variance", tier=T.MEASURED, version=V,
                     window=win, coverage=float(act.mean())))
    S = ctx.stft_mag[:, : len(act)][:, act]
    cent = librosa.feature.spectral_centroid(S=S, sr=ctx.sr)[0]
    lc = np.log2(np.maximum(cent, 20))
    out.append(valid("spectral_centroid_spread", float(np.percentile(lc, 90) - np.percentile(lc, 10)), "octaves",
                     tier=T.MEASURED, version=V, window=win))
    # Flatness is restricted to 50 Hz–8 kHz with a floor 80 dB below each
    # frame's peak: near-empty bins close to Nyquist otherwise dominate the
    # geometric mean and swing with resampling filters and lossy codecs.
    freqs = np.fft.rfftfreq(2048, 1 / ctx.sr)
    band = (freqs >= 50) & (freqs <= 8000)
    P = S[band] ** 2
    P = np.maximum(P, P.max(axis=0, keepdims=True) * 1e-8 + 1e-20)
    flat = np.exp(np.mean(np.log(P), axis=0)) / np.mean(P, axis=0)
    out.append(valid("spectral_flatness_mean", float(np.mean(flat)), "ratio", tier=T.MEASURED, version=V, window=win,
                     reasons=("band_50_8000_hz_floor_-80db",)))
    flux = np.linalg.norm(np.diff(M, axis=1), axis=0)
    out.append(valid("timbral_flux", float(np.mean(flux)), "MFCC units/frame", tier=T.MEASURED, version=V, window=win,
                     se=block_bootstrap_se(flux, block=40), se_method="block_bootstrap"))

    # transient diversity: entropy of k-means clusters of MFCC at onsets
    of = ctx.onset_frames[ctx.onset_frames < ctx.mfcc.shape[1]]
    if len(of) >= 16:
        from sklearn.cluster import KMeans

        X = ctx.mfcc[1:13, of].T
        X = (X - X.mean(0)) / np.maximum(X.std(0), 1e-9)
        k = int(min(8, len(of) // 4))
        lab = KMeans(n_clusters=k, n_init=4, random_state=0).fit_predict(X)
        p = np.bincount(lab) / len(lab)
        out.append(valid("transient_diversity", float(-(p[p > 0] * np.log2(p[p > 0])).sum()), "bits", tier=T.ESTIMATED,
                         version=V, window=win))
    else:
        out.append(invalid("transient_diversity", "bits", ("too_few_onsets",), version=V, window=win))

    harm, perc = ctx.hpss
    hr = librosa.feature.rms(y=harm, hop_length=512)[0]
    pr = librosa.feature.rms(y=perc, hop_length=512)[0]
    ratio = hr / np.maximum(hr + pr, 1e-9)
    ratio = ratio[: len(act)][act[: len(ratio)]]
    out.append(valid("harmonic_noise_variation", float(np.std(ratio)), "std", tier=T.MEASURED, version=V, window=win))

    out.append(_modulation(ctx, win))

    # novelty and recurrence on beat- or fixed-synchronous MFCC
    B = ctx.beat_mfcc if ctx.beat_mfcc is not None else ctx.mfcc[:, :: 43]
    B = B[1:13]
    Bn = (B - B.mean(axis=1, keepdims=True)) / np.maximum(B.std(axis=1, keepdims=True), 1e-9)
    Bn = Bn / np.maximum(np.linalg.norm(Bn, axis=0, keepdims=True), 1e-9)
    ssm = Bn.T @ Bn
    nov = foote_novelty(ssm, kernel_half=8)
    pk = peak_pick(nov, min_gap=8, rel_height=0.3)
    out.append(valid("timbral_novelty_rate", len(pk) / (ctx.duration / 60), "peaks/min", tier=T.ESTIMATED, version=V,
                     window=win))
    np.fill_diagonal(ssm, -1)
    out.append(valid("timbral_recurrence", float(np.mean(ssm.max(axis=1) > 0.8)), "share", tier=T.ESTIMATED,
                     version=V, window=win))

    if ctx.audio.is_stereo:
        L, R = ctx.audio.stereo
        mid = librosa.feature.rms(y=(L + R) / 2, hop_length=2048)[0]
        side = librosa.feature.rms(y=(L - R) / 2, hop_length=2048)[0]
        width = side / np.maximum(mid + side, 1e-9)
        lr = 20 * np.log10(np.maximum(librosa.feature.rms(y=L, hop_length=2048)[0], 1e-9) /
                           np.maximum(librosa.feature.rms(y=R, hop_length=2048)[0], 1e-9))
        motion = float(np.std(width) + 0.05 * np.std(np.clip(lr, -20, 20)))
        out.append(valid("spatial_motion", motion, "std", tier=T.MEASURED, version=V, window=win,
                         scope=SourceScope.STEREO_IMAGE))
    else:
        out.append(invalid("spatial_motion", "std", ("mono_input",), version=V, window=win, scope=SourceScope.STEREO_IMAGE))
    return out


def _modulation(ctx: AnalysisContext, win: Window) -> FeatureRecord:
    import librosa

    mel = librosa.feature.melspectrogram(S=ctx.stft_mag**2, sr=ctx.sr, n_mels=16)
    env = np.log1p(mel)
    fr = ctx.sr / 512
    n = env.shape[1]
    if n < int(4 * fr):
        return invalid("modulation_depth", "ratio", ("too_short",), version=V, window=win)
    seg = int(4 * fr)
    ratios = []
    for s in range(0, n - seg + 1, seg):
        x = env[:, s : s + seg]
        x = x - x.mean(axis=1, keepdims=True)
        P = np.abs(np.fft.rfft(x * np.hanning(seg), axis=1)) ** 2
        f = np.fft.rfftfreq(seg, 1 / fr)
        band = (f >= 2) & (f <= 20)
        ratios.append(P[:, band].sum() / max(P[:, f > 0.25].sum(), 1e-12))
    ratios = np.asarray(ratios)
    return valid("modulation_depth", float(np.mean(ratios)), "ratio", tier=T.MEASURED, version=V, window=win,
                 se=float(np.std(ratios, ddof=1) / np.sqrt(len(ratios))) if len(ratios) > 1 else None,
                 se_method="analytic")
