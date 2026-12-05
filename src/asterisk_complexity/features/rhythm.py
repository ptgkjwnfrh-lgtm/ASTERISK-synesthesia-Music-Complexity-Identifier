"""Rhythm and meter evidence (spec §4.2).

Syncopation uses the Longuet-Higgins & Lee (1984, Music Perception 1(4))
metrical-weight model, generalised to accent strength for polyphonic audio,
evaluated on duple and triple subdivision grids; the
grid that explains the onsets best is reported alongside the per-grid values
("multi-grid"). Pulse-dependent features are invalid, not zero, when no pulse
is supported (spec §3.2).
"""

from __future__ import annotations

import numpy as np

from .context import AnalysisContext, block_bootstrap_se, entropy_bits
from .record import EvidenceTier as T
from .record import FeatureRecord, SourceScope, Window, invalid, valid
from .sequence import online_surprisal

V = "rhythm-1.0.0"

# Longuet-Higgins & Lee metrical weights for one beat subdivided into
# 4 (duple) or 3 (triple) positions; higher = metrically weaker (more negative).
LHL_DUPLE = np.array([0, -2, -1, -2], dtype=float)
LHL_TRIPLE = np.array([0, -2, -2], dtype=float)


def _ioi_classes(iois: np.ndarray, beat_s: float | None) -> np.ndarray:
    """Quantise inter-onset intervals on a log scale (1/6-octave classes),
    relative to the beat when one is supported."""
    ref = beat_s if beat_s else np.median(iois)
    return np.round(6 * np.log2(np.maximum(iois, 1e-3) / ref)).astype(int)


def _lhl_syncopation(env: np.ndarray, frame_rate: float, onset_t: np.ndarray, beats: np.ndarray,
                     weights: np.ndarray) -> tuple[float, float]:
    """Accent-weighted LHL syncopation per beat, and grid-fit error.

    The original LHL measure is defined on a monophonic onset/rest pattern: a
    note on a weak position followed by a rest on the next stronger position
    contributes w(strong) − w(weak). A full mix rarely has true rests (hi-hats
    and pads fill every slot), so the binary pattern is replaced by accent
    strength: each weak position g followed by a stronger position h
    contributes max(0, s_g − s_h)·(w_h − w_g), normalised by total grid
    strength (docs/DECISIONS.md, D-05). With binary strengths it reduces to
    LHL.
    """
    sub = len(weights)
    if len(beats) < 4:
        return float("nan"), float("nan")
    ibi = np.diff(beats)
    grid = np.concatenate([b + np.arange(sub) * d / sub for b, d in zip(beats[:-1], ibi)])
    w = np.tile(weights, len(ibi))
    step = np.repeat(ibi / sub, sub)
    # accent strength at each grid point: max onset envelope within ±25% of a subdivision
    s = np.empty(len(grid))
    for g, (t, st) in enumerate(zip(grid, step)):
        a = int(max(0, (t - 0.25 * st) * frame_rate))
        b = int(min(len(env), (t + 0.25 * st) * frame_rate + 1))
        s[g] = env[a:b].max() if b > a else 0.0
    total = 0.0
    for g in range(len(grid) - 1):
        for h in range(g + 1, min(g + sub + 1, len(grid))):
            if w[h] > w[g]:
                total += max(0.0, s[g] - s[h]) * (w[h] - w[g])
                break
    sync = total / max(s.sum(), 1e-12) * sub
    idx = np.clip(np.searchsorted(grid, onset_t), 1, len(grid) - 1)
    nearest = np.where(onset_t - grid[idx - 1] < grid[idx] - onset_t, idx - 1, idx)
    err = np.abs(onset_t - grid[nearest]) / step[nearest]
    return float(sync), float(np.mean(err))


def extract(ctx: AnalysisContext) -> list[FeatureRecord]:
    win = Window(0.0, ctx.duration)
    out: list[FeatureRecord] = []
    on = ctx.onset_times
    env = ctx.onset_env
    beats = ctx.beats
    active_s = ctx.active_frames.mean() * ctx.duration

    if len(on) < 8 or active_s < 5:
        reason = ("too_few_onsets",)
        for name, unit in [
            ("onset_density_per_s", "onsets/s"), ("onset_density_per_beat", "onsets/beat"),
            ("ioi_entropy", "bits"), ("ioi_ratio_entropy", "bits"), ("rhythm_self_surprisal", "bits/event"),
            ("rhythm_reference_surprisal", "bits/event"), ("syncopation_lhl", "LHL units/beat"),
            ("pulse_ambiguity", "ratio"), ("tempo_variability", "CV"), ("microtiming_deviation", "fraction of subdivision"),
            ("layer_independence", "1-|r|"), ("bar_pattern_variation", "mean cosine distance"),
        ]:
            out.append(invalid(name, unit, reason, version=V, window=win))
        return out

    # density
    per_s_series = np.histogram(on, bins=np.arange(0, ctx.duration + 1, 1.0))[0]
    out.append(valid("onset_density_per_s", len(on) / max(active_s, 1e-6), "onsets/s", tier=T.ESTIMATED,
                     version=V, window=win, se=block_bootstrap_se(per_s_series, block=8), se_method="block_bootstrap",
                     coverage=float(ctx.active_frames.mean())))
    beat_s = 60.0 / beats.tempo_bpm if beats.supported and beats.tempo_bpm > 0 else None
    if beat_s:
        out.append(valid("onset_density_per_beat", len(on) / max(active_s / beat_s, 1e-6), "onsets/beat",
                         tier=T.ESTIMATED, version=V, window=win))
    else:
        out.append(invalid("onset_density_per_beat", "onsets/beat", beats.reasons, version=V, window=win))

    iois = np.diff(on)
    iois = iois[iois > 0.03]
    cls = _ioi_classes(iois, beat_s)
    out.append(valid("ioi_entropy", entropy_bits(np.bincount(cls - cls.min())), "bits", tier=T.ESTIMATED,
                     version=V, window=win))
    ratios = np.round(4 * np.log2(iois[1:] / iois[:-1])).astype(int) if len(iois) > 2 else np.array([0])
    out.append(valid("ioi_ratio_entropy", entropy_bits(np.bincount(ratios - ratios.min())), "bits",
                     tier=T.ESTIMATED, version=V, window=win))
    ic = online_surprisal(cls.tolist(), order=2)
    out.append(valid("rhythm_self_surprisal", float(ic.mean()), "bits/event", tier=T.ESTIMATED, version=V,
                     window=win, se=block_bootstrap_se(ic, block=16), se_method="block_bootstrap"))
    out.append(invalid("rhythm_reference_surprisal", "bits/event", ("no_reference_corpus_model",), version=V, window=win))

    # syncopation, multi-grid
    if beats.supported:
        fr = ctx.sr / 512
        s2, e2 = _lhl_syncopation(env, fr, on, beats.beat_times, LHL_DUPLE)
        s3, e3 = _lhl_syncopation(env, fr, on, beats.beat_times, LHL_TRIPLE)
        best = s2 if e2 <= e3 else s3
        out.append(valid("syncopation_lhl", best, "LHL units/beat", tier=T.ESTIMATED, version=V, window=win,
                         reasons=(f"grid={'duple' if e2 <= e3 else 'triple'}",)))
        out.append(valid("microtiming_deviation", min(e2, e3), "fraction of subdivision", tier=T.ESTIMATED,
                         version=V, window=win))
        ibi = np.diff(beats.beat_times)
        out.append(valid("tempo_variability", float(np.std(ibi) / np.mean(ibi)), "CV", tier=T.ESTIMATED,
                         version=V, window=win, se=block_bootstrap_se(ibi, stat=lambda v: np.std(v) / np.mean(v), block=8),
                         se_method="block_bootstrap"))
    else:
        for name, unit in [("syncopation_lhl", "LHL units/beat"), ("microtiming_deviation", "fraction of subdivision"),
                           ("tempo_variability", "CV")]:
            out.append(invalid(name, unit, beats.reasons, version=V, window=win))

    # pulse ambiguity: 1 - clarity of the strongest periodicity
    out.append(valid("pulse_ambiguity", 1.0 - beats.pulse_clarity, "ratio", tier=T.ESTIMATED, version=V, window=win))

    # layer independence: decorrelation of band-wise onset envelopes
    B = ctx.band_onset_env
    if B.shape[0] >= 2 and np.all(B.std(axis=1) > 0):
        r = np.corrcoef(B)
        iu = np.triu_indices(B.shape[0], 1)
        out.append(valid("layer_independence", float(np.mean(1 - np.abs(r[iu]))), "1-|r|", tier=T.PROXY,
                         version=V, window=win))
    else:
        out.append(invalid("layer_independence", "1-|r|", ("flat_band_envelope",), version=V, window=win))

    # bar-level pattern variation: beat-synchronous onset profiles grouped in bars
    if beats.supported and len(beats.beat_times) >= 16:
        out.append(_bar_variation(ctx, win))
    else:
        out.append(invalid("bar_pattern_variation", "mean cosine distance", ("insufficient_beats",), version=V, window=win))
    return out


def _bar_variation(ctx: AnalysisContext, win: Window) -> FeatureRecord:
    beats = ctx.beats
    env = ctx.onset_env
    sub = 4
    fr = beats.beat_frames
    prof = []
    for a, b in zip(fr[:-1], fr[1:]):
        edges = np.linspace(a, b, sub + 1).astype(int)
        prof.append([env[edges[k] : max(edges[k] + 1, edges[k + 1])].max() for k in range(sub)])
    prof = np.asarray(prof)
    # meter: choose beats-per-bar in {2,3,4} maximising periodicity of beat strength
    strength = prof.sum(axis=1)
    best_m, best_score = 4, -np.inf
    for m in (2, 3, 4):
        if len(strength) < 3 * m:
            continue
        score = np.corrcoef(strength[:-m], strength[m:])[0, 1]
        if np.isfinite(score) and score > best_score:
            best_m, best_score = m, score
    n_bars = len(prof) // best_m
    bars = prof[: n_bars * best_m].reshape(n_bars, -1)
    bars = bars / np.maximum(np.linalg.norm(bars, axis=1, keepdims=True), 1e-9)
    d = 1 - np.sum(bars[1:] * bars[:-1], axis=1)
    return valid("bar_pattern_variation", float(np.mean(d)), "mean cosine distance", tier=T.ESTIMATED, version=V,
                 window=win, se=block_bootstrap_se(d, block=4), se_method="block_bootstrap",
                 reasons=(f"beats_per_bar={best_m}",))
