"""Multiplicity control, equivalence and sensitivity tests (spec §10.4, §11).

* Holm, S. (1979). "A simple sequentially rejective multiple test procedure."
  Scandinavian Journal of Statistics 6(2), 65–70. Family-wise error control
  over *one* confirmatory family covering every axis and slice in a joint
  release.
* Two one-sided tests (TOST) for equivalence: Schuirmann (1987), J.
  Pharmacokinetics and Biopharmaceutics 15(6); Lakens (2017), Social
  Psychological and Personality Science 8(4). Failure to detect a difference
  is *not* evidence of invariance.

Paired score changes are first averaged within recording family so that the
inference unit is the family (spec §10.1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


def holm(pvalues: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    still = True
    running = 0.0
    for k, (name, p) in enumerate(items):
        adj = min(1.0, max(running, (m - k) * p))
        running = adj
        reject = still and p <= alpha / (m - k)
        if not reject:
            still = False
        out[name] = {"p": p, "p_holm": adj, "reject": reject}
    return out


def _cluster_means(delta: np.ndarray, families: np.ndarray | None) -> np.ndarray:
    delta = np.asarray(delta, float)
    if families is None:
        return delta
    fam = np.asarray(families)
    return np.array([delta[fam == f].mean() for f in np.unique(fam)])


@dataclass
class EquivalenceResult:
    n_families: int
    mean: float
    ci90: tuple[float, float]
    p_tost: float
    equivalent: bool
    median_change: float
    p95_abs_change: float
    passes_all: bool


def tost_equivalence(delta: np.ndarray, margin: float, *, families: np.ndarray | None = None, alpha: float = 0.05,
                     median_max: float = 2.0, p95_max: float = 5.0) -> EquivalenceResult:
    """H0: E[Δ] ≤ −ε or E[Δ] ≥ +ε  vs  H1: −ε < E[Δ] < +ε."""
    d = _cluster_means(delta, families)
    n = len(d)
    m = float(np.mean(d))
    se = float(np.std(d, ddof=1) / np.sqrt(n)) if n > 1 else np.inf
    df = max(n - 1, 1)
    if se == 0:
        p = 0.0 if abs(m) < margin else 1.0
        ci = (m, m)
    else:
        p_lower = 1 - stats.t.cdf((m + margin) / se, df)   # H0: mean <= -margin
        p_upper = stats.t.cdf((m - margin) / se, df)       # H0: mean >= +margin
        p = float(max(p_lower, p_upper))
        tcrit = stats.t.ppf(1 - alpha, df)
        ci = (m - tcrit * se, m + tcrit * se)
    raw = np.asarray(delta, float)
    med = float(np.median(raw))
    p95 = float(np.percentile(np.abs(raw), 95))
    eq = p < alpha
    return EquivalenceResult(n, m, ci, p, eq, med, p95, eq and abs(med) <= median_max and p95 <= p95_max)


@dataclass
class SensitivityTestResult:
    n_families: int
    mean: float
    lower_one_sided: float
    p_one_sided: float
    fraction_in_direction: float
    median_movement: float
    passes: bool


def sensitivity_test(delta: np.ndarray, *, direction: int = +1, families: np.ndarray | None = None, alpha: float = 0.05,
                     min_fraction: float = 0.80, min_median: float = 8.0) -> SensitivityTestResult:
    """A manipulation designed to change the axis must move scores in the
    preregistered direction: one-sided CI above zero, ≥ 80% of pairs moving,
    median movement ≥ 8 points (spec §11.2)."""
    raw = direction * np.asarray(delta, float)
    d = _cluster_means(raw, families)
    n = len(d)
    m = float(np.mean(d))
    se = float(np.std(d, ddof=1) / np.sqrt(n)) if n > 1 else np.inf
    df = max(n - 1, 1)
    lower = m - stats.t.ppf(1 - alpha, df) * se if np.isfinite(se) else -np.inf
    p = float(1 - stats.t.cdf(m / se, df)) if se > 0 and np.isfinite(se) else (0.0 if m > 0 else 1.0)
    frac = float(np.mean(raw > 0))
    med = float(np.median(raw))
    return SensitivityTestResult(n, m, lower, p, frac, med, lower > 0 and frac >= min_fraction and med >= min_median)
