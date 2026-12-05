"""Form and repetition evidence (spec §4.2).

Boundaries are found with Foote (2000) checkerboard novelty on three cue
representations (chroma, MFCC, loudness) at two time scales; consensus is the
share of boundaries supported by at least two cues within a 3 s tolerance (the
coarse tolerance used in structure-analysis evaluation, Nieto et al., TISMIR
2020). Segments are grouped into families by agglomerative clustering on
segment-mean features. Clips and incomplete tracks never receive form evidence
(spec §3.2).
"""

from __future__ import annotations

import numpy as np

from .context import AnalysisContext, entropy_bits
from .record import EvidenceTier as T
from .record import FeatureRecord, Window, invalid, valid
from .sequence import foote_novelty, peak_pick, transition_entropy

V = "form-1.0.0"
TOL_S = 3.0
NAMES = [("boundary_salience", "novelty"), ("representation_consensus", "share"),
         ("effective_segment_families", "exp(bits)"), ("family_transition_entropy", "bits"),
         ("exact_recurrence", "share of duration"), ("transformed_recurrence", "share of duration"),
         ("hierarchy_depth", "ratio"), ("long_return_share", "share of families"),
         ("development_index", "mean distance"), ("novel_material_share", "share of duration")]


def _sync(X: np.ndarray, step: int) -> np.ndarray:
    n = X.shape[-1] // step
    return X[..., : n * step].reshape(*X.shape[:-1], n, step).mean(axis=-1)


def _ssm(X: np.ndarray) -> np.ndarray:
    Z = (X - X.mean(axis=1, keepdims=True)) / np.maximum(X.std(axis=1, keepdims=True), 1e-9)
    Z = Z / np.maximum(np.linalg.norm(Z, axis=0, keepdims=True), 1e-9)
    return Z.T @ Z


def extract(ctx: AnalysisContext, full_track: bool = True) -> list[FeatureRecord]:
    win = Window(0.0, ctx.duration)
    if not full_track:
        return [invalid(n, u, ("not_full_track",), version=V, window=win) for n, u in NAMES]
    if ctx.duration < 45:
        return [invalid(n, u, ("too_short_for_form",), version=V, window=win) for n, u in NAMES]
    out: list[FeatureRecord] = []
    step = int(round(0.5 * ctx.sr / 512))  # 0.5 s analysis frames
    seg_s = step * 512 / ctx.sr
    cues = {
        "chroma": _sync(ctx.chroma, step),
        "mfcc": _sync(ctx.mfcc[1:13], step),
        "loud": _sync(np.log1p(ctx.rms)[None, :], step),
    }
    n = min(c.shape[1] for c in cues.values())
    cues = {k: v[:, :n] for k, v in cues.items()}
    bounds_by_cue = {}
    novs = []
    for k, X in cues.items():
        S = _ssm(X) if X.shape[0] > 1 else -np.abs(X.T - X)  # loudness: negative distance
        if X.shape[0] == 1:
            S = (S - S.min()) / max(S.max() - S.min(), 1e-9)
        nov = foote_novelty(S, kernel_half=int(8 / seg_s))
        novs.append(nov)
        bounds_by_cue[k] = peak_pick(nov, min_gap=int(8 / seg_s), rel_height=0.25) * seg_s
    combined = np.mean(novs, axis=0)
    cand = peak_pick(combined, min_gap=int(8 / seg_s), rel_height=0.2)
    cand_t = cand * seg_s
    support = np.array([sum(np.any(np.abs(b - t) <= TOL_S) for b in bounds_by_cue.values()) for t in cand_t])
    bounds = cand_t[support >= 2]
    out.append(valid("boundary_salience", float(np.mean(combined[cand])) if len(cand) else 0.0, "novelty",
                     tier=T.ESTIMATED, version=V, window=win))
    out.append(valid("representation_consensus", float(np.mean(support >= 2)) if len(cand) else 0.0, "share",
                     tier=T.ESTIMATED, version=V, window=win))

    edges = np.r_[0.0, bounds, n * seg_s]
    segs = [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b - a >= 4.0]
    seg_reason: tuple[str, ...] = ()
    if len(segs) < 2:
        # No supported boundary in a full track is itself evidence of
        # homogeneous form: analyse fixed 8 s blocks instead of abstaining.
        blk = 8.0
        total_s = n * seg_s
        segs = [(a, min(a + blk, total_s)) for a in np.arange(0, total_s - 4.0, blk)]
        seg_reason = ("fixed_block_segmentation",)
    feats = []
    for a, b in segs:
        i, j = int(a / seg_s), max(int(a / seg_s) + 1, int(b / seg_s))
        feats.append(np.r_[cues["chroma"][:, i:j].mean(1), cues["mfcc"][:, i:j].mean(1) / 50.0])
    F = np.asarray(feats)
    F = F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-9)
    D = 1 - F @ F.T
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    Z = linkage(squareform(np.clip(D, 0, None), checks=False), method="average")
    fam = fcluster(Z, t=0.08, criterion="distance")
    durs = np.array([b - a for a, b in segs])
    fam_dur = np.array([durs[fam == f].sum() for f in np.unique(fam)])
    out.append(valid("effective_segment_families", float(2 ** entropy_bits(fam_dur)), "exp(bits)", tier=T.ESTIMATED,
                     version=V, window=win, reasons=seg_reason))
    te = transition_entropy(fam.tolist())
    out.append(valid("family_transition_entropy", te if np.isfinite(te) else 0.0, "bits", tier=T.ESTIMATED, version=V,
                     window=win, reasons=() if np.isfinite(te) else ("few_segments",)))
    total = durs.sum()
    exact = transformed = 0.0
    dev = []
    for k in range(len(segs)):
        earlier = [m for m in range(k) if fam[m] == fam[k]]
        if earlier:
            d = min(D[k, m] for m in earlier)
            dev.append(d)
            if d < 0.02:
                exact += durs[k]
            else:
                transformed += durs[k]
    out.append(valid("exact_recurrence", exact / total, "share of duration", tier=T.ESTIMATED, version=V, window=win))
    out.append(valid("transformed_recurrence", transformed / total, "share of duration", tier=T.ESTIMATED, version=V,
                     window=win))
    # hierarchy: fine-scale boundaries nested inside coarse-scale sections
    fine = peak_pick(foote_novelty(_ssm(cues["mfcc"]), kernel_half=int(3 / seg_s)), min_gap=int(3 / seg_s), rel_height=0.25)
    out.append(valid("hierarchy_depth", float(len(fine)) / max(len(bounds) + 1, 1), "ratio", tier=T.ESTIMATED,
                     version=V, window=win))
    starts = np.array([a for a, _ in segs])
    longret = 0
    fams = np.unique(fam)
    for f in fams:
        idx = np.where(fam == f)[0]
        if len(idx) > 1 and np.max(np.diff(starts[idx])) > 0.3 * total:
            longret += 1
    out.append(valid("long_return_share", longret / len(fams), "share of families", tier=T.ESTIMATED, version=V,
                     window=win))
    out.append(valid("development_index", float(np.mean(dev)) if dev else 0.0, "mean distance", tier=T.ESTIMATED,
                     version=V, window=win))
    singletons = [f for f in fams if np.sum(fam == f) == 1]
    out.append(valid("novel_material_share", float(sum(durs[fam == f].sum() for f in singletons) / total),
                     "share of duration", tier=T.ESTIMATED, version=V, window=win))
    return out
