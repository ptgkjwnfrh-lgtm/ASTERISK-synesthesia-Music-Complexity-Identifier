"""Harmony and tonal-organization evidence (spec §4.2).

Sources:
- key profiles: Krumhansl & Kessler (1982), via Krumhansl, *Cognitive
  Foundations of Musical Pitch* (1990); windowed key-finding after Temperley.
- harmonic change: Harte, Sandler & Gasser (2006), "Detecting harmonic change
  in musical audio" (tonal-centroid HCDF).
- voice-leading distance: circular earth-mover's distance on pitch-class
  distributions, after Tymoczko (2006), "The geometry of musical chords".
- roughness: Plomp & Levelt (1965) dissonance curve in Sethares' (1993/2005)
  parametrisation, summed over spectral-peak pairs.

Functional-tonal features are disabled when tuning is unknown or outside the
supported 12-TET tolerance (spec §3.2).
"""

from __future__ import annotations

import numpy as np

from .context import AnalysisContext, block_bootstrap_se, entropy_bits
from .record import EvidenceTier as T
from .record import FeatureRecord, SourceScope, Window, invalid, valid
from .sequence import peak_pick, state_entropy, transition_entropy

V = "harmony-1.0.0"
H = SourceScope.HARMONIC_COMPONENT

KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def _key_correlations(chroma_vec: np.ndarray) -> np.ndarray:
    profs = [np.roll(KK_MAJOR, k) for k in range(12)] + [np.roll(KK_MINOR, k) for k in range(12)]
    c = chroma_vec - chroma_vec.mean()
    out = []
    for p in profs:
        q = p - p.mean()
        den = np.linalg.norm(c) * np.linalg.norm(q)
        out.append(float(c @ q / den) if den > 0 else 0.0)
    return np.asarray(out)


def _chord_templates() -> tuple[np.ndarray, list[str]]:
    T_, names = [], []
    for root in range(12):
        for q, ints in (("maj", (0, 4, 7)), ("min", (0, 3, 7))):
            v = np.zeros(12)
            v[[(root + i) % 12 for i in ints]] = 1
            T_.append(v / np.linalg.norm(v))
            names.append(f"{root}{q}")
    return np.asarray(T_), names


def circular_emd(p: np.ndarray, q: np.ndarray) -> float:
    """EMD between two distributions on the 12-step pitch-class circle."""
    p = p / max(p.sum(), 1e-12)
    q = q / max(q.sum(), 1e-12)
    c = np.cumsum(p - q)
    return float(np.sum(np.abs(c - np.median(c))))


def sethares_roughness(freqs: np.ndarray, amps: np.ndarray) -> float:
    b1, b2, s1, s2, d_star = 3.5, 5.75, 0.0207, 19.96, 0.24
    total = 0.0
    for i in range(len(freqs)):
        for j in range(i + 1, len(freqs)):
            fmin = min(freqs[i], freqs[j])
            s = d_star / (s1 * fmin + s2)
            d = abs(freqs[j] - freqs[i])
            total += amps[i] * amps[j] * (np.exp(-b1 * s * d) - np.exp(-b2 * s * d))
    return total


def extract(ctx: AnalysisContext) -> list[FeatureRecord]:
    win = Window(0.0, ctx.duration)
    out: list[FeatureRecord] = []
    harm, perc = ctx.hpss
    eh, ep = float(np.sum(harm**2)), float(np.sum(perc**2))
    pitched_fraction = eh / max(eh + ep, 1e-12)
    out.append(valid("pitched_energy_fraction", pitched_fraction, "ratio", tier=T.MEASURED, version=V, window=win, scope=H))

    tuning_cents = 100.0 * ctx.tuning
    out.append(valid("tuning_deviation_cents", abs(tuning_cents), "cents", tier=T.ESTIMATED, version=V, window=win, scope=H))
    # tuning fit: fraction of CQT energy within +-25 cents of tuned 12-TET bins
    out.append(_tuning_fit(ctx, win))

    chroma = ctx.chroma
    act = ctx.active_frames[: chroma.shape[1]]
    if pitched_fraction < 0.05 or act.sum() < 50:
        names = ["pitch_class_entropy", "harmonic_change_rate", "chord_state_entropy", "chord_transition_entropy",
                 "tonal_ambiguity", "key_change_rate", "voice_leading_cost", "roughness", "pitch_set_recurrence"]
        for n in names:
            out.append(invalid(n, "-", ("insufficient_pitched_content",), version=V, window=win, scope=H))
        return out

    pcd = chroma[:, act].sum(axis=1)
    out.append(valid("pitch_class_entropy", entropy_bits(pcd), "bits", tier=T.MEASURED, version=V, window=win, scope=H))

    # HCDF on tonal centroid
    import librosa

    tz = librosa.feature.tonnetz(chroma=chroma, sr=ctx.sr)
    from scipy.ndimage import gaussian_filter1d

    tz_s = gaussian_filter1d(tz, sigma=8, axis=1)
    hcdf = np.sqrt(np.sum(np.diff(tz_s, axis=1) ** 2, axis=0))
    frame_rate = ctx.sr / 512
    peaks = peak_pick(hcdf, min_gap=int(0.25 * frame_rate), rel_height=0.25)
    rate = len(peaks) / max(act.mean() * ctx.duration, 1e-6)
    out.append(valid("harmonic_change_rate", rate, "changes/s", tier=T.ESTIMATED, version=V, window=win, scope=H,
                     coverage=float(act.mean())))

    tuned = abs(tuning_cents) <= 25.0
    beat_chroma = ctx.beat_chroma if ctx.beat_chroma is not None else _fixed_sync(chroma, int(0.5 * frame_rate))
    if tuned:
        Tm, _ = _chord_templates()
        bc = beat_chroma / np.maximum(np.linalg.norm(beat_chroma, axis=0, keepdims=True), 1e-9)
        sim = Tm @ bc
        labels = np.where(sim.max(axis=0) > 0.6, sim.argmax(axis=0), -1)  # -1 = no-chord
        out.append(valid("chord_state_entropy", state_entropy(labels.tolist()), "bits", tier=T.ESTIMATED, version=V,
                         window=win, scope=H))
        te = transition_entropy(labels.tolist())
        out.append(valid("chord_transition_entropy", te, "bits", tier=T.ESTIMATED, version=V, window=win, scope=H)
                   if np.isfinite(te) else invalid("chord_transition_entropy", "bits", ("too_few_states",), version=V, window=win, scope=H))
        # windowed key-finding (~8 s windows, 50% hop)
        w = max(4, int(8 * frame_rate))
        keys, amb = [], []
        for s in range(0, chroma.shape[1] - w + 1, w // 2):
            seg = chroma[:, s : s + w]
            if ctx.active_frames[s : s + w].mean() < 0.5:
                continue
            r = np.sort(_key_correlations(seg.sum(axis=1)))[::-1]
            keys.append(int(np.argmax(_key_correlations(seg.sum(axis=1)))))
            amb.append(1.0 - (r[0] - r[1]) / max(abs(r[0]), 1e-6))
        if len(keys) >= 3:
            amb = np.asarray(amb)
            out.append(valid("tonal_ambiguity", float(np.mean(amb)), "1-(r1-r2)/r1", tier=T.ESTIMATED, version=V,
                             window=win, scope=H, se=float(np.std(amb, ddof=1) / np.sqrt(len(amb))), se_method="analytic"))
            changes = sum(1 for a, b in zip(keys[:-1], keys[1:]) if a != b)
            out.append(valid("key_change_rate", changes / (ctx.duration / 60), "changes/min", tier=T.ESTIMATED,
                             version=V, window=win, scope=H))
        else:
            for n, u in (("tonal_ambiguity", "1-(r1-r2)/r1"), ("key_change_rate", "changes/min")):
                out.append(invalid(n, u, ("too_few_key_windows",), version=V, window=win, scope=H))
    else:
        for n, u in (("chord_state_entropy", "bits"), ("chord_transition_entropy", "bits"),
                     ("tonal_ambiguity", "1-(r1-r2)/r1"), ("key_change_rate", "changes/min")):
            out.append(invalid(n, u, ("tuning_unsupported",), version=V, window=win, scope=H))

    vl = np.array([circular_emd(beat_chroma[:, i], beat_chroma[:, i + 1]) for i in range(beat_chroma.shape[1] - 1)])
    out.append(valid("voice_leading_cost", float(np.mean(vl)), "semitone-mass/step", tier=T.ESTIMATED, version=V,
                     window=win, scope=H, se=block_bootstrap_se(vl, block=8), se_method="block_bootstrap"))

    out.append(_roughness(ctx, win))

    bc = beat_chroma / np.maximum(np.linalg.norm(beat_chroma, axis=0, keepdims=True), 1e-9)
    S = bc.T @ bc
    np.fill_diagonal(S, 0)
    out.append(valid("pitch_set_recurrence", float(np.mean(S.max(axis=1) > 0.95)), "share of states", tier=T.ESTIMATED,
                     version=V, window=win, scope=H))
    return out


def _fixed_sync(X: np.ndarray, step: int) -> np.ndarray:
    n = X.shape[1] // step
    return X[:, : n * step].reshape(X.shape[0], n, step).mean(axis=2)


def _tuning_fit(ctx: AnalysisContext, win: Window) -> FeatureRecord:
    import librosa

    harm = ctx.hpss[0]
    C = np.abs(librosa.cqt(harm[: ctx.sr * 60], sr=ctx.sr, hop_length=1024, bins_per_octave=60, n_bins=300,
                           tuning=ctx.tuning))
    e = C.sum(axis=1)
    if e.sum() <= 0:
        return invalid("tuning_fit", "ratio", ("no_pitched_energy",), version=V, window=win, scope=H)
    on_grid = e[np.arange(len(e)) % 5 == 0].sum() + 0.5 * e[np.isin(np.arange(len(e)) % 5, (1, 4))].sum()
    return valid("tuning_fit", float(on_grid / e.sum()), "ratio", tier=T.ESTIMATED, version=V, window=win, scope=H,
                 coverage=min(1.0, 60 / max(ctx.duration, 1e-6)))


def _roughness(ctx: AnalysisContext, win: Window) -> FeatureRecord:
    S = ctx.stft_mag
    freqs = np.fft.rfftfreq(2048, 1 / ctx.sr)
    idx = np.linspace(0, S.shape[1] - 1, num=min(200, S.shape[1])).astype(int)
    vals = []
    for i in idx:
        if not ctx.active_frames[i]:
            continue
        col = S[:, i]
        top = np.argsort(col)[-12:]
        top = top[freqs[top] > 40]
        a = col[top] / max(col[top].max(), 1e-12)
        vals.append(sethares_roughness(freqs[top], a))
    if len(vals) < 10:
        return invalid("roughness", "Sethares units", ("too_few_active_frames",), version=V, window=win)
    vals = np.asarray(vals)
    return valid("roughness", float(np.mean(vals)), "Sethares units", tier=T.MEASURED, version=V, window=win,
                 se=float(np.std(vals, ddof=1) / np.sqrt(len(vals))), se_method="analytic",
                 coverage=len(vals) / len(idx))
