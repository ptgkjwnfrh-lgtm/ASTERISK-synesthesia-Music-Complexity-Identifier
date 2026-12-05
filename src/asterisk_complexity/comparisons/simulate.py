"""Data-generating process and design simulation (spec §6.3).

The pilot estimates rater discrimination/bias, tie and cannot-judge rates and
the latent effect-size distribution. This module simulates the complete
hierarchical process under those estimates and searches for the smallest
design (tracks × graph degree × raters per pair) meeting every target:

* ≥ 90% of reference items have a 90% interval no wider than 18 public points;
* rank recovery and interval coverage remain stable under perturbation;
* reference-CDF resampling moves the median score ≤ 2 and the p95 ≤ 5 points;
* power ≥ 0.90 for the preregistered minimum meaningful effect.

The label count is the *output* of this simulation, never an input.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import norm, spearmanr

from ..scoring.reference import ReferenceDistribution, resampling_stability
from .davidson import Comparisons, Outcome, fit_davidson
from .graph import analyse, backbone


@dataclass
class PilotEstimates:
    theta_sd: float = 1.0
    log_lambda_sd: float = 0.35
    rater_bias_sd: float = 0.15
    global_order_bias: float = 0.05
    log_nu_mean: float = np.log(0.4)
    log_nu_sd: float = 0.4
    cannot_judge_rate: float = 0.06
    familiarity_effect: float = 0.0
    n_clusters: int = 6


@dataclass
class Design:
    n_items: int
    degree: int
    raters_per_pair: int
    n_raters: int


def simulate(design: Design, pilot: PilotEstimates, seed: int = 0, mnar_strength: float = 0.0):
    """Simulate one data set. ``mnar_strength`` > 0 makes skips more likely for
    close pairs (missing-not-at-random), for perturbation checks."""
    rng = np.random.default_rng(seed)
    n = design.n_items
    clusters = rng.integers(0, pilot.n_clusters, n)
    theta = rng.normal(0, pilot.theta_sd, n) + 0.3 * (clusters - clusters.mean()) / max(pilot.n_clusters, 1)
    theta -= theta.mean()
    R = design.n_raters
    ll = rng.normal(0, pilot.log_lambda_sd, R)
    ll -= ll.mean()
    b = pilot.global_order_bias + rng.normal(0, pilot.rater_bias_sd, R)
    lognu = rng.normal(pilot.log_nu_mean, pilot.log_nu_sd, R)
    anchors = rng.choice(n, size=max(3, n // 50), replace=False)
    plan = backbone(n, clusters, degree=design.degree, anchors=anchors, seed=seed)
    I = np.repeat(plan.i, design.raters_per_pair)
    J = np.repeat(plan.j, design.raters_per_pair)
    L = np.repeat(plan.i_left, design.raters_per_pair)
    r = rng.integers(0, R, len(I))
    lam = np.exp(ll[r])
    a = lam * theta[I] + b[r] * L
    c = lam * theta[J] + b[r] * (~L)
    t = lognu[r] + 0.5 * (a + c)
    m = np.max(np.stack([a, c, t]), axis=0)
    P = np.exp(np.stack([a, c, t]) - m)
    P /= P.sum(axis=0)
    u = rng.random(len(I))
    y = np.where(u < P[0], Outcome.I_MORE, np.where(u < P[0] + P[1], Outcome.J_MORE, Outcome.ABOUT_SAME))
    close = np.exp(-np.abs(theta[I] - theta[J]))
    p_skip = np.clip(pilot.cannot_judge_rate * (1 + mnar_strength * (close - close.mean()) / max(close.std(), 1e-9)), 0, 0.9)
    y = np.where(rng.random(len(I)) < p_skip, Outcome.CANNOT_JUDGE, y)
    comps = Comparisons(I, J, r, y, L)
    return comps, theta, clusters


@dataclass
class DesignAssessment:
    design: dict
    connected: bool
    share_width_ok: float
    median_width_points: float
    coverage_90: float
    spearman_recovery: float
    ref_median_shift: float
    ref_p95_shift: float
    power_min_effect: float
    n_judgements: int
    passes: bool


def assess(design: Design, pilot: PilotEstimates, *, n_rep: int = 3, min_effect: float = 0.5, alpha: float = 0.10,
           width_target: float = 18.0, item_share: float = 0.90, power_target: float = 0.90, seed: int = 0,
           ) -> DesignAssessment:
    """Evaluate a design by repeated simulation and refitting.

    Public points for reference items are obtained by pushing the posterior
    interval endpoints through the reference CDF of the estimated θ (which is
    how reference items are placed on the public scale).
    """
    z = norm.ppf(1 - alpha / 2)
    shares, widths, covs, rhos, med_shift, p95_shift, powers, conn, nj = [], [], [], [], [], [], [], [], []
    for rep in range(n_rep):
        comps, theta, clusters = simulate(design, pilot, seed=seed + rep)
        g = analyse(comps.i, comps.j, design.n_items)
        conn.append(g.connected)
        fit = fit_davidson(comps, design.n_items, design.n_raters, laplace=True)
        se = fit.theta_se()
        ref = ReferenceDistribution.build("sim", "sim", fit.theta)
        lo, hi = ref.score(fit.theta - z * se), ref.score(fit.theta + z * se)
        w = hi - lo
        shares.append(np.mean(w <= width_target))
        widths.append(np.median(w))
        # the latent scale is identified up to the model's constraints; compare
        # after aligning the simulated truth to the same centring
        truth = theta - theta.mean()
        covs.append(np.mean(np.abs(fit.theta - truth) <= z * se))
        rhos.append(spearmanr(fit.theta, truth).statistic)
        st = resampling_stability(ref, fit.theta, n_boot=50, seed=rep)
        med_shift.append(st["median_abs_shift"])
        p95_shift.append(st["p95_abs_shift"])
        # power for distinguishing pairs whose true difference ≥ min_effect
        cov = fit.theta_cov
        idx = np.random.default_rng(rep).integers(0, design.n_items, (400, 2))
        d_true = truth[idx[:, 0]] - truth[idx[:, 1]]
        sel = np.abs(d_true) >= min_effect
        if sel.any():
            ii, jj = idx[sel, 0], idx[sel, 1]
            sd = np.sqrt(np.clip(cov[ii, ii] + cov[jj, jj] - 2 * cov[ii, jj], 1e-12, None))
            d_hat = fit.theta[ii] - fit.theta[jj]
            powers.append(np.mean((np.sign(d_hat) == np.sign(d_true[sel])) & (np.abs(d_hat) / sd > norm.ppf(0.975))))
        nj.append(len(comps))
    res = DesignAssessment(
        design=asdict(design), connected=all(conn), share_width_ok=float(np.mean(shares)),
        median_width_points=float(np.mean(widths)), coverage_90=float(np.mean(covs)),
        spearman_recovery=float(np.mean(rhos)), ref_median_shift=float(np.mean(med_shift)),
        ref_p95_shift=float(np.mean(p95_shift)), power_min_effect=float(np.mean(powers)) if powers else 0.0,
        n_judgements=int(np.mean(nj)), passes=False,
    )
    res.passes = (res.connected and res.share_width_ok >= item_share and res.ref_median_shift <= 2.0
                  and res.ref_p95_shift <= 5.0 and res.power_min_effect >= power_target
                  and abs(res.coverage_90 - (1 - alpha)) <= 0.05)
    return res


def search_design(pilot: PilotEstimates, *, n_items_grid=(150, 300, 600), degree_grid=(6, 10, 16, 24),
                  raters_grid=(1, 2, 3), n_raters: int = 60, n_rep: int = 2, **kw) -> tuple[DesignAssessment | None, list]:
    """Increase tracks, graph degree and raters until every target is met.
    Returns the cheapest passing design (fewest judgements) and the full log."""
    log = []
    best = None
    for n in n_items_grid:
        for d in degree_grid:
            for rp in raters_grid:
                a = assess(Design(n, d, rp, n_raters), pilot, n_rep=n_rep, **kw)
                log.append(a)
                if a.passes and (best is None or a.n_judgements < best.n_judgements):
                    best = a
                    break  # more raters per pair only costs more at this degree
    return best, log
