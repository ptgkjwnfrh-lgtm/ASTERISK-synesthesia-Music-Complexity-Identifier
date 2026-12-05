"""Split-conformal intervals with Mondrian slices (spec §9.2).

For nominal coverage 1−α and n calibration nonconformity scores,

    k = ⌈(n + 1)(1 − α)⌉,   q̂ = k-th smallest score   (q̂ = ∞ if k > n)

gives finite-sample *marginal* coverage under exchangeability (Vovk,
Gammerman & Shafer, *Algorithmic Learning in a Random World*, 2005; Lei, G'Sell,
Rinaldo, Tibshirani & Wasserman, JASA 113, 2018). Coverage is not guaranteed
conditionally on genre or culture, and weakens under non-exchangeability
(Oliveira et al., JMLR 25, 2024), so:

* calibration units are recording families: one score per family, either a
  randomly sub-sampled member (default; the single-subsample construction of
  Dunn, Wasserman & Ramdas, "Distribution-free prediction sets for two-layer
  hierarchical models", JASA 2023) or the family maximum (more conservative);
* Mondrian (group-conditional) quantiles are computed for prespecified slices
  with enough calibration families; slices without enough evidence are
  *unsupported* rather than borrowing the marginal quantile;
* target uncertainty enters through posterior draws of the human latent θ:
  ``posterior_draw`` (default) scores each calibration item against one
  posterior draw θ_d, so the radius covers a target drawn from the human
  posterior; ``conservative`` uses the per-item (1 − α/2) quantile over draws
  of |q̂ − θ_d|. See docs/DECISIONS.md (D-07).

Intervals are built in latent space and both endpoints pass through the
fixed monotone reference map S_a.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .reference import ReferenceDistribution


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n or n == 0:
        return math.inf
    return float(s[k - 1])


def nonconformity(q_hat: np.ndarray, theta: np.ndarray | None = None, theta_draws: np.ndarray | None = None,
                  alpha_target: float = 0.10, mode: str = "posterior_draw", seed: int = 0) -> np.ndarray:
    """|q̂ − θ|; with posterior draws (D × n) either one random draw per item
    (``posterior_draw``) or the per-item (1 − α/2) quantile (``conservative``)."""
    if theta_draws is not None:
        if mode == "conservative":
            return np.quantile(np.abs(theta_draws - q_hat[None, :]), 1 - alpha_target / 2, axis=0)
        if mode != "posterior_draw":
            raise ValueError(mode)
        rng = np.random.default_rng(seed)
        pick = rng.integers(0, theta_draws.shape[0], theta_draws.shape[1])
        return np.abs(theta_draws[pick, np.arange(theta_draws.shape[1])] - q_hat)
    if theta is None:
        raise ValueError("need theta or theta_draws")
    return np.abs(q_hat - theta)


def family_reduce(scores: np.ndarray, families: np.ndarray, how: str = "subsample", seed: int = 0
                  ) -> tuple[np.ndarray, np.ndarray]:
    fam = np.asarray(families)
    uniq = np.unique(fam)
    rng = np.random.default_rng(seed)
    if how == "max":
        return np.array([scores[fam == f].max() for f in uniq]), uniq
    if how == "subsample":
        return np.array([rng.choice(scores[fam == f]) for f in uniq]), uniq
    raise ValueError(how)


@dataclass
class ConformalCalibrator:
    alpha: float
    marginal_q: float
    n_cal_families: int
    slice_q: dict[str, float] = field(default_factory=dict)
    slice_n: dict[str, int] = field(default_factory=dict)
    min_group: int = 30

    @classmethod
    def fit(cls, scores: np.ndarray, families: np.ndarray, alpha: float = 0.10, slices: np.ndarray | None = None,
            min_group: int = 30, family_reduction: str = "subsample", seed: int = 0) -> "ConformalCalibrator":
        fam_scores, fams = family_reduce(scores, families, family_reduction, seed)
        cal = cls(alpha, conformal_quantile(fam_scores, alpha), len(fam_scores), min_group=min_group)
        if slices is not None:
            slices = np.asarray(slices)
            # a family's slice is the slice of its first member (families do not span slices by policy)
            fam_slice = {f: slices[np.asarray(families) == f][0] for f in fams}
            for s in np.unique(slices):
                members = np.array([fam_slice[f] == s for f in fams])
                n = int(members.sum())
                cal.slice_n[str(s)] = n
                if n >= min_group:
                    cal.slice_q[str(s)] = conformal_quantile(fam_scores[members], alpha)
        return cal

    def radius(self, slice_label: str | None = None) -> tuple[float, str]:
        """Interval half-width in latent units and its basis."""
        if slice_label is None:
            return self.marginal_q, "marginal"
        if slice_label in self.slice_q:
            return self.slice_q[slice_label], "mondrian"
        return math.inf, "slice_uncalibrated"

    def interval(self, q_hat: float, ref: ReferenceDistribution, slice_label: str | None = None):
        r, basis = self.radius(slice_label)
        if not math.isfinite(r):
            return None, basis
        lo, hi = ref.score(np.array([q_hat - r, q_hat + r]))
        return (float(lo), float(hi)), basis

    def to_dict(self) -> dict:
        return {"alpha": self.alpha, "marginal_q": self.marginal_q, "n_cal_families": self.n_cal_families,
                "slice_q": self.slice_q, "slice_n": self.slice_n, "min_group": self.min_group}

    @classmethod
    def from_dict(cls, d: dict) -> "ConformalCalibrator":
        return cls(d["alpha"], d["marginal_q"], d["n_cal_families"], d.get("slice_q", {}), d.get("slice_n", {}),
                   d.get("min_group", 30))


def empirical_coverage(q_hat: np.ndarray, theta: np.ndarray, radius: float) -> float:
    return float(np.mean(np.abs(q_hat - theta) <= radius))
