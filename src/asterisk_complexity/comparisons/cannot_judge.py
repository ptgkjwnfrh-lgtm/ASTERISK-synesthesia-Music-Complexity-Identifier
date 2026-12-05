"""Cannot-judge (response availability) model and MNAR sensitivity (spec §5.3).

Availability model:

    logit P(s=1) = κ₀ + κ₁ fam_i + κ₂ fam_j + κ₃ completion + κ₄ quality
                   + κ₅ axis_evidence + rater_effect

fitted as ridge-penalised logistic regression (rater effects shrunk toward 0,
i.e. a Gaussian random intercept at its MAP).

Sensitivity: skipped comparisons are multiply imputed (Rubin, 1987) from the
fitted Davidson probabilities after a δ-adjustment ("tipping-point" analysis,
Carpenter & Kenward, *Multiple Imputation and its Application*, 2013; Little &
Rubin, *Statistical Analysis with Missing Data*, 3rd ed., 2019). Two
substantively plausible MNAR mechanisms are tilted:

* ``closeness``  — raters skip when items are close in complexity, so missing
  outcomes are tie-enriched by a factor exp(δ);
* ``direction``  — raters skip when the more complex item is unfamiliar, so
  missing outcomes favour the higher-θ item by a log-odds shift δ.

If the refitted ranking moves materially for plausible δ, the cohort/slice is
unsupported (spec §5.3).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.stats import kendalltau

from .davidson import Comparisons, DavidsonFit, Outcome, fit_davidson


@dataclass
class AvailabilityFit:
    kappa: np.ndarray          # intercept + covariate coefficients
    rater_effect: np.ndarray
    names: tuple[str, ...]

    def prob_usable(self, X: np.ndarray, rater: np.ndarray) -> np.ndarray:
        eta = self.kappa[0] + X @ self.kappa[1:] + self.rater_effect[rater]
        return 1 / (1 + np.exp(-eta))


AVAILABILITY_COVARIATES = ("familiarity_i", "familiarity_j", "playback_completion", "technical_quality", "axis_evidence")


def fit_availability(X: np.ndarray, rater: np.ndarray, usable: np.ndarray, n_raters: int | None = None,
                     ridge: float = 1.0, rater_sd: float = 1.0) -> AvailabilityFit:
    X = np.asarray(X, float)
    y = np.asarray(usable, float)
    R = int(n_raters or rater.max() + 1)
    k = X.shape[1]

    def obj(p):
        kap, re = p[: k + 1], p[k + 1 :]
        eta = kap[0] + X @ kap[1:] + re[rater]
        nll = np.sum(np.logaddexp(0, eta) - y * eta)
        mu = 1 / (1 + np.exp(-eta))
        r = mu - y
        g = np.r_[r.sum(), X.T @ r, np.bincount(rater, r, R)]
        nll += 0.5 * ridge * np.sum(kap[1:] ** 2) + 0.5 * np.sum(re**2) / rater_sd**2
        g[1 : k + 1] += ridge * kap[1:]
        g[k + 1 :] += re / rater_sd**2
        return nll, g

    res = minimize(obj, np.zeros(k + 1 + R), jac=True, method="L-BFGS-B")
    return AvailabilityFit(res.x[: k + 1], res.x[k + 1 :], AVAILABILITY_COVARIATES[:k])


@dataclass
class SensitivityResult:
    mechanism: str
    delta: float
    kendall_tau_vs_complete_case: float
    max_rank_shift: int
    top_decile_jaccard: float
    material_change: bool


def mnar_sensitivity(
    comps: Comparisons,
    n_items: int,
    base_fit: DavidsonFit,
    *,
    deltas=(0.5, 1.0, 2.0),
    mechanisms=("closeness", "direction"),
    n_imputations: int = 5,
    tau_threshold: float = 0.90,
    seed: int = 0,
) -> tuple[list[SensitivityResult], bool]:
    """Returns per-scenario results and whether conclusions are robust."""
    rng = np.random.default_rng(seed)
    skipped = comps.outcome == Outcome.CANNOT_JUDGE
    if not skipped.any():
        return [], True
    base_rank = np.argsort(np.argsort(-base_fit.theta))
    top = set(np.argsort(-base_fit.theta)[: max(1, n_items // 10)])
    miss = comps.subset(skipped)
    P = base_fit.predict_proba(miss)
    sign = np.sign(base_fit.theta[miss.i] - base_fit.theta[miss.j])
    out: list[SensitivityResult] = []
    robust = True
    for mech in mechanisms:
        for d in deltas:
            Q = P.copy()
            if mech == "closeness":
                Q[:, 2] *= np.exp(d)
            else:
                Q[:, 0] *= np.exp(d * (sign > 0))
                Q[:, 1] *= np.exp(d * (sign < 0))
            Q /= Q.sum(axis=1, keepdims=True)
            thetas = []
            for _ in range(n_imputations):
                u = rng.random(len(Q))
                y = np.where(u < Q[:, 0], 0, np.where(u < Q[:, 0] + Q[:, 1], 1, 2))
                filled = Comparisons(
                    comps.i, comps.j, comps.rater, comps.outcome.copy(), comps.i_left, comps.z_i, comps.z_j,
                    comps.weight, comps.family_i, comps.family_j,
                )
                filled.outcome[skipped] = y
                thetas.append(fit_davidson(filled, n_items, len(base_fit.lam), laplace=False).theta)
            th = np.mean(thetas, axis=0)  # Rubin's rules point estimate
            rank = np.argsort(np.argsort(-th))
            tau = float(kendalltau(base_fit.theta, th).statistic)
            top2 = set(np.argsort(-th)[: max(1, n_items // 10)])
            jac = len(top & top2) / len(top | top2)
            material = tau < tau_threshold or jac < 0.6
            robust &= not material
            out.append(SensitivityResult(mech, d, tau, int(np.max(np.abs(rank - base_rank))), jac, material))
    return out, robust
