"""Frozen weighted reference distribution and public score (spec §8).

    S(q) = 100 · [0.5 + Σ_k w_k {1(q_k < q) + 0.5·1(q_k = q)}] / (N + 1),  Σ w_k = N

The smoothed mid-distribution score never reaches exactly 0 or 100 and is a
fixed monotone map for a score version.

Weights target the declared catalogue population; extreme weights are capped
(weight trimming with redistribution, Potter 1990, Proc. ASA Survey Research
Methods Section) and Kish's (1965) effective sample size is published:

    N_eff = (Σ w)² / Σ w²
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np


def normalise_weights(w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, float)
    if np.any(w <= 0):
        raise ValueError("reference weights must be strictly positive")
    return w * len(w) / w.sum()


def cap_weights(w: np.ndarray, cap_multiple: float = 5.0, max_iter: int = 50) -> np.ndarray:
    """Trim weights at cap_multiple × mean and redistribute the excess
    proportionally over untrimmed weights, iterating until stable."""
    w = normalise_weights(w)
    cap = cap_multiple  # mean is 1 after normalisation
    for _ in range(max_iter):
        over = w > cap
        if not over.any():
            break
        excess = np.sum(w[over] - cap)
        w[over] = cap
        under = ~over
        w[under] += excess * w[under] / w[under].sum()
    return w


def effective_sample_size(w: np.ndarray) -> float:
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / np.sum(w**2))


@dataclass(frozen=True)
class ReferenceDistribution:
    """Frozen per-axis reference. ``q`` sorted ascending; ``cw`` cumulative weights."""

    axis: str
    version: str
    q: np.ndarray
    w: np.ndarray

    @classmethod
    def build(cls, axis: str, version: str, q: np.ndarray, w: np.ndarray | None = None,
              cap_multiple: float = 5.0) -> "ReferenceDistribution":
        q = np.asarray(q, float)
        if not np.all(np.isfinite(q)):
            raise ValueError("reference predictions must be finite")
        w = np.ones_like(q) if w is None else cap_weights(w, cap_multiple)
        w = normalise_weights(w)
        order = np.argsort(q, kind="stable")
        return cls(axis, version, q[order], w[order])

    @property
    def n(self) -> int:
        return len(self.q)

    @property
    def n_eff(self) -> float:
        return effective_sample_size(self.w)

    def score(self, q: float | np.ndarray) -> np.ndarray:
        q = np.atleast_1d(np.asarray(q, float))
        cw = np.r_[0.0, np.cumsum(self.w)]
        lo = np.searchsorted(self.q, q, side="left")
        hi = np.searchsorted(self.q, q, side="right")
        below = cw[lo]
        equal = cw[hi] - cw[lo]
        return 100.0 * (0.5 + below + 0.5 * equal) / (self.n + 1)

    def sha256(self) -> str:
        blob = json.dumps({"axis": self.axis, "version": self.version, "q": self.q.round(10).tolist(),
                           "w": self.w.round(10).tolist()}).encode()
        return hashlib.sha256(blob).hexdigest()

    def to_dict(self) -> dict:
        return {"axis": self.axis, "version": self.version, "q": self.q.tolist(), "w": self.w.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "ReferenceDistribution":
        return cls(d["axis"], d["version"], np.asarray(d["q"]), np.asarray(d["w"]))


def resampling_stability(ref: ReferenceDistribution, probes: np.ndarray, n_boot: int = 200, seed: int = 0) -> dict:
    """Bootstrap the reference corpus and measure how far probe scores move
    (spec §6.3: median shift ≤ 2 points, 95th percentile ≤ 5)."""
    rng = np.random.default_rng(seed)
    base = ref.score(probes)
    shifts = []
    for _ in range(n_boot):
        idx = rng.integers(0, ref.n, ref.n)
        boot = ReferenceDistribution(ref.axis, ref.version, *_sorted(ref.q[idx], ref.w[idx]))
        shifts.append(np.abs(boot.score(probes) - base))
    s = np.concatenate(shifts)
    return {"median_abs_shift": float(np.median(s)), "p95_abs_shift": float(np.percentile(s, 95)),
            "n_eff": ref.n_eff}


def _sorted(q, w):
    o = np.argsort(q, kind="stable")
    return q[o], normalise_weights(w[o])
