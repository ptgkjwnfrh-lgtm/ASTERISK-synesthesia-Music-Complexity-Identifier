"""Melody and voice-leading evidence (spec §4.2).

Salient pitch comes from pYIN (Mauch & Dixon, ICASSP 2014) on the harmonic
component. When stable pitch coverage is too low the melody axis abstains
rather than describing a melody that the extractor could not hear
(spec §3.2). Interval and contour statistics follow the IDyOM viewpoints
(Pearce 2005); motif recurrence uses interval n-grams, which are invariant to
transposition by construction.
"""

from __future__ import annotations

import numpy as np

from .context import AnalysisContext, block_bootstrap_se, entropy_bits
from .record import EvidenceTier as T
from .record import FeatureRecord, SourceScope, Window, invalid, valid
from .sequence import ngram_repeat_rate, online_surprisal

V = "melody-1.0.0"
H = SourceScope.HARMONIC_COMPONENT
MIN_NOTE_S = 0.06
ORNAMENT_MAX_S = 0.12
PHRASE_GAP_S = 0.30


def segment_notes(f0: np.ndarray, voiced: np.ndarray, frame_s: float) -> list[tuple[float, float, int]]:
    """(onset_s, duration_s, midi) for stable semitone-quantised runs."""
    midi = np.where(voiced & np.isfinite(f0), np.round(69 + 12 * np.log2(np.maximum(f0, 1e-6) / 440.0)), -1).astype(int)
    notes = []
    start = 0
    for i in range(1, len(midi) + 1):
        if i == len(midi) or midi[i] != midi[start]:
            if midi[start] >= 0 and (i - start) * frame_s >= MIN_NOTE_S:
                notes.append((start * frame_s, (i - start) * frame_s, int(midi[start])))
            start = i
    return notes


def extract(ctx: AnalysisContext) -> list[FeatureRecord]:
    win = Window(0.0, ctx.duration)
    out: list[FeatureRecord] = []
    f0, voiced, prob = ctx.f0
    n = min(len(f0), len(ctx.active_frames))
    act = ctx.active_frames[:n]
    stable = voiced[:n] & (prob[:n] > 0.5)
    coverage = float(stable[act].mean()) if act.any() else 0.0
    out.append(valid("stable_pitch_coverage", coverage, "share of active frames", tier=T.ESTIMATED, version=V,
                     window=win, scope=H, coverage=float(act.mean())))
    names = [("melodic_event_density", "notes/s"), ("pitch_range_robust", "semitones"), ("interval_entropy", "bits"),
             ("contour_entropy", "bits"), ("melodic_self_surprisal", "bits/note"),
             ("melodic_reference_surprisal", "bits/note"), ("motif_recurrence", "share of 3-grams"),
             ("motif_transformation", "share of 3-grams"), ("phrase_irregularity", "CV"),
             ("ornamentation_rate", "share of notes"), ("voice_independence", "share of frames")]
    frame_s = 512 / ctx.sr
    notes = segment_notes(f0[:n], stable, frame_s)
    if coverage < 0.05 or len(notes) < 12:
        for nm, u in names:
            out.append(invalid(nm, u, ("unstable_salient_pitch",), version=V, window=win, scope=H, coverage=coverage))
        return out

    onsets = np.array([a for a, _, _ in notes])
    durs = np.array([d for _, d, _ in notes])
    pitch = np.array([p for _, _, p in notes])
    voiced_s = stable.sum() * frame_s
    out.append(valid("melodic_event_density", len(notes) / max(voiced_s, 1e-6), "notes/s", tier=T.ESTIMATED,
                     version=V, window=win, scope=H, coverage=coverage))
    out.append(valid("pitch_range_robust", float(np.percentile(pitch, 95) - np.percentile(pitch, 5)), "semitones",
                     tier=T.ESTIMATED, version=V, window=win, scope=H, coverage=coverage))
    intervals = np.diff(pitch)
    iv = np.clip(intervals, -12, 12)
    out.append(valid("interval_entropy", entropy_bits(np.bincount(iv + 12, minlength=25)), "bits", tier=T.ESTIMATED,
                     version=V, window=win, scope=H, coverage=coverage))
    contour = np.sign(intervals).astype(int)
    tri = [tuple(contour[i : i + 3]) for i in range(len(contour) - 2)]
    from collections import Counter

    out.append(valid("contour_entropy", entropy_bits(np.array(list(Counter(tri).values()))), "bits", tier=T.ESTIMATED,
                     version=V, window=win, scope=H, coverage=coverage))
    ic = online_surprisal(iv.tolist(), order=2, alphabet=25)
    out.append(valid("melodic_self_surprisal", float(ic.mean()), "bits/note", tier=T.ESTIMATED, version=V, window=win,
                     scope=H, se=block_bootstrap_se(ic, block=12), se_method="block_bootstrap", coverage=coverage))
    out.append(invalid("melodic_reference_surprisal", "bits/note", ("no_reference_corpus_model",), version=V,
                       window=win, scope=H))
    exact = ngram_repeat_rate(iv.tolist(), 3)
    out.append(valid("motif_recurrence", exact, "share of 3-grams", tier=T.ESTIMATED, version=V, window=win, scope=H)
               if np.isfinite(exact) else invalid("motif_recurrence", "share of 3-grams", ("too_few_notes",), version=V, window=win))
    # transformed recurrence: contour-only repeats that are not exact interval repeats
    cont_rep = ngram_repeat_rate(contour.tolist(), 3)
    trans = max(0.0, cont_rep - exact) if np.isfinite(cont_rep) and np.isfinite(exact) else float("nan")
    out.append(valid("motif_transformation", trans, "share of 3-grams", tier=T.ESTIMATED, version=V, window=win, scope=H)
               if np.isfinite(trans) else invalid("motif_transformation", "share of 3-grams", ("too_few_notes",), version=V, window=win))
    gaps = onsets[1:] - (onsets[:-1] + durs[:-1])
    breaks = np.where(gaps > PHRASE_GAP_S)[0]
    lengths = np.diff(np.r_[0, breaks + 1, len(notes)])
    lengths = lengths[lengths > 0]
    if len(lengths) >= 3:
        out.append(valid("phrase_irregularity", float(np.std(lengths) / np.mean(lengths)), "CV", tier=T.ESTIMATED,
                         version=V, window=win, scope=H))
    else:
        out.append(invalid("phrase_irregularity", "CV", ("too_few_phrases",), version=V, window=win, scope=H))
    out.append(valid("ornamentation_rate", float(np.mean(durs <= ORNAMENT_MAX_S)), "share of notes", tier=T.ESTIMATED,
                     version=V, window=win, scope=H))
    out.append(_voice_independence(ctx, win))
    return out


def _voice_independence(ctx: AnalysisContext, win: Window) -> FeatureRecord:
    """Proxy: share of active frames with two or more salient, non-octave-related
    pitch peaks in the harmonic CQT. A multi-f0 transcriber (e.g. Basic Pitch on
    cleared stems, spec §16.2) supersedes this proxy when available."""
    C = ctx.cqt_mag
    act = ctx.active_frames[: C.shape[1]]
    if act.sum() < 50:
        return invalid("voice_independence", "share of frames", ("too_few_active_frames",), version=V, window=win)
    from scipy.signal import find_peaks

    idx = np.where(act)[0][:: max(1, act.sum() // 600)]
    multi = 0
    for i in idx:
        col = C[:, i]
        pk, props = find_peaks(col, height=0.3 * col.max(), distance=3)
        pk = pk[np.argsort(props["peak_heights"])[::-1]][:4]
        ok = [p for p in pk if all(abs(p - q) % 12 not in (0,) for q in pk if q != p)]
        if len(ok) >= 2:
            multi += 1
    return valid("voice_independence", multi / len(idx), "share of frames", tier=T.PROXY, version=V, window=win,
                 coverage=float(act.mean()))
