"""Dynamics and expression evidence (spec §4.2).

Loudness follows ITU-R BS.1770-4 K-weighting (via pyloudnorm's filter
implementation) with EBU Tech 3341 momentary (400 ms) and short-term (3 s)
windows. Loudness range (LRA) follows EBU Tech 3342: the 10th–95th percentile
spread of short-term loudness after a -70 LUFS absolute gate and a -20 LU
relative gate. "EBU-style range where valid" (spec §4.2): LRA is invalid when
fewer than 20 gated short-term blocks remain.
"""

from __future__ import annotations

import numpy as np

from .context import AnalysisContext, block_bootstrap_se
from .record import EvidenceTier as T
from .record import FeatureRecord, Window, invalid, valid

V = "dynamics-1.0.0"


def k_weighted_power_blocks(x: np.ndarray, sr: int, block_s: float, hop_s: float) -> np.ndarray:
    """Per-block mean-square of the K-weighted signal summed over channels
    (BS.1770 channel weights 1.0 for L/R)."""
    import pyloudnorm

    meter = pyloudnorm.Meter(sr)
    chans = x if x.ndim == 2 else x[None, :]
    filt = []
    for ch in chans:
        y = ch.astype(np.float64)
        for f in meter._filters.values():
            y = f.apply_filter(y)
        filt.append(y)
    filt = np.asarray(filt)
    B, Hh = int(block_s * sr), int(hop_s * sr)
    n = 1 + max(0, (filt.shape[1] - B) // Hh)
    out = np.empty(n)
    for i in range(n):
        out[i] = np.sum(np.mean(filt[:, i * Hh : i * Hh + B] ** 2, axis=1))
    return out


def to_lufs(ms: np.ndarray) -> np.ndarray:
    return -0.691 + 10 * np.log10(np.maximum(ms, 1e-12))


def loudness_range(short_term_lufs: np.ndarray) -> float | None:
    st = short_term_lufs[short_term_lufs > -70.0]
    if st.size < 20:
        return None
    rel = 10 * np.log10(np.mean(10 ** (st / 10))) - 20.0
    st = st[st > rel]
    if st.size < 20:
        return None
    return float(np.percentile(st, 95) - np.percentile(st, 10))


def extract(ctx: AnalysisContext) -> list[FeatureRecord]:
    win = Window(0.0, ctx.duration)
    out: list[FeatureRecord] = []
    x = ctx.audio.stereo
    m = to_lufs(k_weighted_power_blocks(x, ctx.sr, 0.4, 0.1))
    s = to_lufs(k_weighted_power_blocks(x, ctx.sr, 3.0, 1.0))
    mg, sg = m[m > -70], s[s > -70]
    if mg.size < 50 or sg.size < 10:
        for n, u in [("momentary_loudness_iqr", "LU"), ("short_term_loudness_iqr", "LU"), ("loudness_range_ebu", "LU"),
                     ("macro_contour_turns", "turns/min"), ("section_loudness_contrast", "LU"),
                     ("crest_variation", "dB"), ("accent_variation", "CV"), ("articulation_fill", "ratio"),
                     ("density_adjusted_intensity_spread", "LU"), ("rendered_musical_gap", "1-r")]:
            out.append(invalid(n, u, ("too_little_gated_audio",), version=V, window=win))
        return out
    iqr = lambda v: float(np.percentile(v, 75) - np.percentile(v, 25))  # noqa: E731
    out.append(valid("momentary_loudness_iqr", iqr(mg), "LU", tier=T.MEASURED, version=V, window=win,
                     se=block_bootstrap_se(mg, stat=iqr, block=30), se_method="block_bootstrap"))
    out.append(valid("short_term_loudness_iqr", iqr(sg), "LU", tier=T.MEASURED, version=V, window=win,
                     se=block_bootstrap_se(sg, stat=iqr, block=10), se_method="block_bootstrap"))
    lra = loudness_range(s)
    out.append(valid("loudness_range_ebu", lra, "LU", tier=T.MEASURED, version=V, window=win) if lra is not None
               else invalid("loudness_range_ebu", "LU", ("lra_gate_insufficient_blocks",), version=V, window=win))

    from scipy.ndimage import gaussian_filter1d

    smooth = gaussian_filter1d(np.clip(s, -70, None), sigma=4)
    d = np.diff(smooth)
    sig = np.abs(d) > 0.15
    turns = np.sum(np.diff(np.sign(d[sig])) != 0) if sig.sum() > 2 else 0
    out.append(valid("macro_contour_turns", float(turns) / (ctx.duration / 60), "turns/min", tier=T.MEASURED,
                     version=V, window=win))
    w = 10
    sec = [np.mean(sg[i : i + w]) for i in range(0, len(sg) - w + 1, w)]
    out.append(valid("section_loudness_contrast", float(np.std(sec)) if len(sec) >= 3 else 0.0, "LU", tier=T.MEASURED,
                     version=V, window=win, reasons=() if len(sec) >= 3 else ("few_sections",)))

    y = ctx.y
    B = int(3 * ctx.sr)
    crest = []
    for i in range(0, len(y) - B + 1, ctx.sr):
        seg = y[i : i + B]
        r = np.sqrt(np.mean(seg**2))
        if r > 1e-4:
            crest.append(20 * np.log10(np.max(np.abs(seg)) / r))
    out.append(valid("crest_variation", float(np.std(crest)) if len(crest) > 2 else 0.0, "dB", tier=T.MEASURED,
                     version=V, window=win))

    env = ctx.onset_env
    of = ctx.onset_frames[ctx.onset_frames < len(env)]
    if len(of) >= 8:
        a = env[of]
        out.append(valid("accent_variation", float(np.std(a) / max(np.mean(a), 1e-9)), "CV", tier=T.ESTIMATED,
                         version=V, window=win))
        # articulation: share of each inter-onset span where RMS stays above half its local peak
        rms = ctx.rms
        fills = []
        for a0, a1 in zip(of[:-1], of[1:]):
            seg = rms[a0:a1]
            if len(seg) >= 3:
                fills.append(np.mean(seg > 0.5 * seg.max()))
        out.append(valid("articulation_fill", float(np.mean(fills)), "ratio", tier=T.PROXY, version=V, window=win,
                         reasons=("legato_high_staccato_low",)))
    else:
        out.append(invalid("accent_variation", "CV", ("too_few_onsets",), version=V, window=win))
        out.append(invalid("articulation_fill", "ratio", ("too_few_onsets",), version=V, window=win))

    # density-adjusted intensity: loudness spread after regressing out onset density
    on = ctx.onset_times
    dens = np.histogram(on, bins=np.arange(0, len(s) + 1, 1.0))[0][: len(s)].astype(float)
    mask = s > -70
    if mask.sum() > 20 and np.std(dens[mask]) > 0:
        A = np.c_[np.ones(mask.sum()), dens[mask]]
        coef, *_ = np.linalg.lstsq(A, s[mask], rcond=None)
        resid = s[mask] - A @ coef
        out.append(valid("density_adjusted_intensity_spread", iqr(resid), "LU", tier=T.ESTIMATED, version=V, window=win))
    else:
        out.append(invalid("density_adjusted_intensity_spread", "LU", ("density_constant",), version=V, window=win))

    # rendered-vs-musical gap: how far loudness movement diverges from timbral-brightness movement
    import librosa

    cent = librosa.feature.spectral_centroid(S=ctx.stft_mag, sr=ctx.sr)[0]
    per_s = int(ctx.sr / 512)
    cs = np.array([np.mean(cent[i * per_s : (i + 1) * per_s]) for i in range(len(s))])[: len(s)]
    if mask.sum() > 20 and np.std(cs[mask]) > 0 and np.std(s[mask]) > 0:
        r = np.corrcoef(s[mask], np.log2(np.maximum(cs[mask], 20)))[0, 1]
        out.append(valid("rendered_musical_gap", float(1 - r), "1-r", tier=T.PROXY, version=V, window=win))
    else:
        out.append(invalid("rendered_musical_gap", "1-r", ("flat_signal",), version=V, window=win))
    return out
