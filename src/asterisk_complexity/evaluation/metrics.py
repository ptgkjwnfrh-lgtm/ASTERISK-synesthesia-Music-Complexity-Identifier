"""Primary evaluation metrics (spec §10.2) and cluster inference (§10.1).

The independent resampling unit is the recording family. Pairwise metrics are
recomputed under a cluster bootstrap that resamples families with replacement
and keeps every judgement whose two items both belong to resampled families
(each judgement weighted by the product of its families' multiplicities), the
pairwise analogue of the cluster bootstrap (Field & Welsh, JRSS-B 69, 2007;
Cameron, Gelbach & Miller, Rev. Econ. Stat. 90(3), 2008).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp
from scipy.stats import kendalltau, spearmanr

from ..comparisons.davidson import Comparisons


def davidson_probs(q: np.ndarray, c: Comparisons, beta0: float = 0.0, log_nu: float = np.log(0.5)) -> np.ndarray:
    a = q[c.i] + beta0 * c.i_left
    b = q[c.j] + beta0 * (~c.i_left)
    t = log_nu + 0.5 * (a + b)
    L = logsumexp(np.stack([a, b, t]), axis=0)
    return np.exp(np.stack([a - L, b - L, t - L], axis=1))


def three_outcome_nll(P: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> float:
    w = np.ones(len(y)) if w is None else w
    return float(-np.sum(w * np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1))) / w.sum())


def brier(P: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> float:
    w = np.ones(len(y)) if w is None else w
    Y = np.zeros_like(P)
    Y[np.arange(len(y)), y] = 1
    return float(np.sum(w * np.sum((P - Y) ** 2, axis=1)) / w.sum())


def pairwise_accuracy(P: np.ndarray, y: np.ndarray, w: np.ndarray | None = None, scheme: str = "argmax3") -> float:
    """Preregistered tie scoring.

    ``argmax3``: the predicted outcome is the most probable of the three.
    ``half_credit``: on decided pairs, the higher-probability side scores 1;
    on ties, 0.5 credit always.
    """
    w = np.ones(len(y)) if w is None else w
    if scheme == "argmax3":
        correct = (np.argmax(P, axis=1) == y).astype(float)
    elif scheme == "half_credit":
        pick = np.where(P[:, 0] >= P[:, 1], 0, 1)
        correct = np.where(y == 2, 0.5, (pick == y).astype(float))
    else:
        raise ValueError(scheme)
    return float(np.sum(w * correct) / w.sum())


def decided_accuracy(q: np.ndarray, c: Comparisons, w: np.ndarray | None = None) -> float:
    """Sign agreement on decided pairs, ties scored half (half_credit scheme
    without a fitted tie model). Used for human-ceiling comparisons."""
    w = np.ones(len(c)) if w is None else w
    d = q[c.i] - q[c.j]
    pred = np.where(d > 0, 0, np.where(d < 0, 1, -1))
    corr = np.where(c.outcome == 2, 0.5, np.where(pred == -1, 0.5, (pred == c.outcome).astype(float)))
    return float(np.sum(w * corr) / w.sum())


def reliability_diagram(P: np.ndarray, y: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Per-outcome calibration bins (predicted probability vs observed rate)."""
    out = []
    for k, name in enumerate(("i_more", "j_more", "about_same")):
        p = P[:, k]
        hit = (y == k).astype(float)
        bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
        for b in range(n_bins):
            m = bins == b
            if m.any():
                out.append({"outcome": name, "bin": b, "mean_pred": float(p[m].mean()), "observed": float(hit[m].mean()),
                            "n": int(m.sum())})
    return out


def rank_correlations(a: np.ndarray, b: np.ndarray) -> dict:
    return {"spearman": float(spearmanr(a, b).statistic), "kendall": float(kendalltau(a, b).statistic)}


def selective_risk_curve(error: np.ndarray, confidence: np.ndarray, coverages=np.linspace(0.1, 1.0, 10)) -> list[dict]:
    """Error among the most-confident fraction of predictions. Error should
    decrease as abstention increases (spec §12.3)."""
    order = np.argsort(-confidence)
    e = np.asarray(error, float)[order]
    out = []
    for cov in coverages:
        k = max(1, int(round(cov * len(e))))
        out.append({"coverage": float(cov), "risk": float(e[:k].mean())})
    return out


def is_monotone_decreasing_with_abstention(curve: list[dict], tol: float = 0.01) -> bool:
    risks = [c["risk"] for c in sorted(curve, key=lambda d: d["coverage"])]
    return all(r2 >= r1 - tol for r1, r2 in zip(risks[:-1], risks[1:]))


# --------------------------------------------------------------------------
# Cluster bootstrap over recording families
# --------------------------------------------------------------------------


@dataclass
class FamilyIndex:
    fam_i: np.ndarray
    fam_j: np.ndarray
    families: np.ndarray

    @classmethod
    def from_items(cls, c: Comparisons, item_family: np.ndarray) -> "FamilyIndex":
        fi, fj = item_family[c.i], item_family[c.j]
        fams = np.unique(np.r_[fi, fj])
        lookup = {f: k for k, f in enumerate(fams)}
        return cls(np.array([lookup[f] for f in fi]), np.array([lookup[f] for f in fj]), fams)

    def bootstrap_weights(self, rng) -> np.ndarray:
        n = len(self.families)
        mult = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        return mult[self.fam_i] * mult[self.fam_j]


def cluster_bootstrap(stat_fn, fidx: FamilyIndex, n_boot: int = 1000, seed: int = 0, level: float = 0.95) -> dict:
    """``stat_fn(weights) -> float or tuple``; returns percentile CI."""
    rng = np.random.default_rng(seed)
    point = stat_fn(np.ones(len(fidx.fam_i)))
    vals = []
    for _ in range(n_boot):
        w = fidx.bootstrap_weights(rng)
        if w.sum() == 0:
            continue
        vals.append(stat_fn(w))
    vals = np.asarray(vals)
    lo, hi = np.quantile(vals, [(1 - level) / 2, 1 - (1 - level) / 2], axis=0)
    return {"estimate": point, "lower": lo, "upper": hi, "n_boot": len(vals), "draws": vals}
