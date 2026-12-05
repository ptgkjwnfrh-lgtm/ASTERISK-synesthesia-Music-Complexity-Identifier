"""Human ceiling and ceiling fraction (spec §10.3).

Qualified raters are split at random into two balanced panels; the latent
model is refitted on each. Panel A's θ predicts panel B's held-out judgements
and vice versa. Repeating the split gives the empirical human-ceiling
distribution H.

    ceiling_fraction = (M − B) / (H − B)

where M is model accuracy, B the strongest preregistered simple baseline on
exactly the same held-out pairs, and H the median panel-to-panel accuracy.
A raw M/H ratio is prohibited (chance/baseline would receive credit). If
H − B is not reliably positive, the axis is withheld. Uncertainty comes from
a recording-family cluster bootstrap recomputing M, H and B in every
replicate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr

from ..comparisons.davidson import Comparisons, fit_davidson
from .metrics import FamilyIndex, decided_accuracy


@dataclass
class PanelSplit:
    theta_a: np.ndarray
    theta_b: np.ndarray
    mask_a: np.ndarray  # judgements by panel A raters
    rank_corr: float


def panel_splits(comps: Comparisons, n_items: int, n_raters: int, n_splits: int = 20, seed: int = 0) -> list[PanelSplit]:
    rng = np.random.default_rng(seed)
    out = []
    for s in range(n_splits):
        perm = rng.permutation(n_raters)
        a_set = np.zeros(n_raters, bool)
        a_set[perm[: n_raters // 2]] = True
        ma = a_set[comps.rater]
        fa = fit_davidson(comps.subset(ma), n_items, n_raters, laplace=False)
        fb = fit_davidson(comps.subset(~ma), n_items, n_raters, laplace=False)
        out.append(PanelSplit(fa.theta, fb.theta, ma, float(spearmanr(fa.theta, fb.theta).statistic)))
    return out


def _panel_accuracy(comps: Comparisons, split: PanelSplit, w: np.ndarray) -> float:
    ma = split.mask_a
    ca, cb = comps.subset(ma), comps.subset(~ma)
    wa, wb = w[ma], w[~ma]
    acc_b = decided_accuracy(split.theta_a, cb, wb) if wb.sum() > 0 else np.nan
    acc_a = decided_accuracy(split.theta_b, ca, wa) if wa.sum() > 0 else np.nan
    return float(np.nanmean([acc_a, acc_b]))


def ceiling_fraction(
    comps_heldout: Comparisons,
    q_model: np.ndarray,
    q_baseline: np.ndarray,
    splits: list[PanelSplit],
    item_family: np.ndarray,
    *,
    stability_margin: float = 0.02,
    n_boot: int = 500,
    seed: int = 0,
) -> dict:
    """Ceiling fraction with a family-cluster bootstrap. ``comps_heldout``
    must be the same held-out judgements for M, B and H."""
    c = comps_heldout.usable()
    fidx = FamilyIndex.from_items(c, np.asarray(item_family))

    def stats(w):
        M = decided_accuracy(q_model, c, w)
        B = decided_accuracy(q_baseline, c, w)
        H = float(np.median([_panel_accuracy(c, s, w) for s in splits]))
        return M, B, H

    rng = np.random.default_rng(seed)
    M, B, H = stats(np.ones(len(c)))
    draws = []
    for _ in range(n_boot):
        w = fidx.bootstrap_weights(rng)
        if w.sum() == 0:
            continue
        draws.append(stats(w))
    draws = np.asarray(draws)
    gap = draws[:, 2] - draws[:, 1]
    frac = (draws[:, 0] - draws[:, 1]) / np.where(np.abs(gap) > 1e-9, gap, np.nan)
    gap_lb = float(np.quantile(gap, 0.025))
    recoverable = gap_lb > 0 and (H - B) >= stability_margin
    est = (M - B) / (H - B) if recoverable else float("nan")
    return {
        "M": M, "B": B, "H": H,
        "H_minus_B": H - B, "H_minus_B_lower95": gap_lb,
        "recoverable": bool(recoverable),
        "ceiling_fraction": est,
        "ceiling_fraction_lower95": float(np.nanquantile(frac, 0.025)) if recoverable else float("nan"),
        "ceiling_fraction_upper95": float(np.nanquantile(frac, 0.975)) if recoverable else float("nan"),
        "accuracy_margin_lower95": float(np.quantile(draws[:, 0] - draws[:, 1], 0.025)),
        "split_half_rank_corr_median": float(np.median([s.rank_corr for s in splits])),
        "split_half_rank_corr_lower95": float(np.quantile([s.rank_corr for s in splits], 0.025)),
    }


def repeat_agreement(comps: Comparisons, item_family: np.ndarray | None = None) -> float:
    """Within-rater agreement on repeated identical pairs (order-insensitive),
    ties included as their own category."""
    key = {}
    agree = total = 0
    for i, j, r, y in zip(comps.i, comps.j, comps.rater, comps.outcome):
        if y == 3:
            continue
        a, b = (i, j) if i < j else (j, i)
        yy = y if i < j or y == 2 else 1 - y
        k = (a, b, r)
        if k in key:
            total += 1
            agree += key[k] == yy
        else:
            key[k] = yy
    return agree / total if total else float("nan")
