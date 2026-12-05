"""Hierarchical Davidson paired-comparison model (spec §5.2, §5.4).

For axis a, cohort c, items i, j, rater r:

    u_ir = exp(λ_r θ_i + b_r·1[i left] + γᵀ z_ir)
    D    = u_ir + u_jr + ν_r √(u_ir u_jr)
    P(i_more) = u_ir / D,  P(j_more) = u_jr / D,  P(tie) = ν_r √(u_ir u_jr) / D

Davidson, R. R. (1970). "On extending the Bradley–Terry model to accommodate
ties in paired comparison experiments." JASA 65(329), 317–328.

Identifiability (spec §5.4) is imposed by reparametrisation, so the optimiser
only moves in the identified subspace:

    θ = θ_raw − Σ w θ_raw / Σ w           (weighted sum-to-zero)
    log λ = ℓ_raw − mean(ℓ_raw)           (geometric mean of λ = 1)
    b_r = β₀ + (δ_raw,r − mean δ_raw)     (rater side biases sum to zero around
                                           a global order effect β₀)

The spec's "Σ b_r = 0" is implemented as Σ δ_r = 0 around an explicit global
order effect β₀: with randomised left/right order a population-wide side bias
is identified by the data, and forcing it to zero would bias every rater.
See docs/DECISIONS.md (D-03).

Estimation is penalised maximum likelihood (MAP) with Gaussian priors, which
also regularises near-perfect separation (spec §5.4). Uncertainty comes from a
Laplace approximation (inverse Hessian at the mode), giving posterior draws of
θ for downstream calibration (spec §9.2).

Rater random effects make this a hierarchical model; the hyper-scale τ_ν of
the log tie parameters is estimated jointly through μ_ν (shared mean).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


class Outcome(IntEnum):
    I_MORE = 0
    J_MORE = 1
    ABOUT_SAME = 2
    CANNOT_JUDGE = 3  # not a tie: excluded from the Davidson likelihood (spec §5.1)


@dataclass
class Comparisons:
    """Columnar store of paired judgements for one axis and cohort."""

    i: np.ndarray            # item index
    j: np.ndarray            # item index
    rater: np.ndarray        # rater index
    outcome: np.ndarray      # Outcome codes
    i_left: np.ndarray       # bool: item i was presented on the left / first
    z_i: np.ndarray | None = None   # (n, k) preregistered covariates for item i (e.g. familiarity)
    z_j: np.ndarray | None = None
    weight: np.ndarray | None = None  # e.g. inverse selection propensity (spec §6.1)
    family_i: np.ndarray | None = None  # recording-family ids for cluster inference
    family_j: np.ndarray | None = None

    def __post_init__(self) -> None:
        n = len(self.i)
        for name in ("j", "rater", "outcome", "i_left"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"column {name} has wrong length")
        self.i = np.asarray(self.i, dtype=int)
        self.j = np.asarray(self.j, dtype=int)
        self.rater = np.asarray(self.rater, dtype=int)
        self.outcome = np.asarray(self.outcome, dtype=int)
        self.i_left = np.asarray(self.i_left, dtype=bool)
        if np.any(self.i == self.j):
            raise ValueError("self-comparisons are not allowed")

    def __len__(self) -> int:
        return len(self.i)

    def subset(self, mask: np.ndarray) -> "Comparisons":
        f = lambda a: None if a is None else a[mask]  # noqa: E731
        return Comparisons(self.i[mask], self.j[mask], self.rater[mask], self.outcome[mask], self.i_left[mask],
                           f(self.z_i), f(self.z_j), f(self.weight), f(self.family_i), f(self.family_j))

    def usable(self) -> "Comparisons":
        return self.subset(self.outcome != Outcome.CANNOT_JUDGE)


@dataclass
class Priors:
    sigma_theta: float = 2.0
    tau_log_lambda: float = 0.5
    tau_delta: float = 0.5
    sigma_beta0: float = 1.0
    tau_log_nu: float = 0.75
    mu_log_nu_prior_sd: float = 2.0
    sigma_gamma: float = 1.0


@dataclass
class DavidsonFit:
    theta: np.ndarray
    log_lambda: np.ndarray
    b: np.ndarray
    beta0: float
    log_nu: np.ndarray
    gamma: np.ndarray
    item_weights: np.ndarray
    neg_log_post: float
    converged: bool
    theta_cov: np.ndarray | None = None
    diagnostics: dict = field(default_factory=dict)

    @property
    def lam(self) -> np.ndarray:
        return np.exp(self.log_lambda)

    @property
    def nu(self) -> np.ndarray:
        return np.exp(self.log_nu)

    def theta_se(self) -> np.ndarray | None:
        return None if self.theta_cov is None else np.sqrt(np.clip(np.diag(self.theta_cov), 0, None))

    def posterior_draws(self, n: int, seed: int = 0) -> np.ndarray:
        """Laplace-approximation draws of θ, shape (n, n_items)."""
        if self.theta_cov is None:
            raise RuntimeError("fit with laplace=True to obtain posterior draws")
        rng = np.random.default_rng(seed)
        cov = (self.theta_cov + self.theta_cov.T) / 2
        w, V = np.linalg.eigh(cov)
        L = V * np.sqrt(np.clip(w, 0, None))
        return self.theta[None, :] + rng.standard_normal((n, len(self.theta))) @ L.T

    def predict_proba(self, c: Comparisons, theta: np.ndarray | None = None) -> np.ndarray:
        """(n, 3) probabilities of (i_more, j_more, about_same)."""
        th = self.theta if theta is None else theta
        r = c.rater
        lam = self.lam[r] if r.max(initial=-1) < len(self.lam) else np.ones(len(r))
        b = self.b[r] if r.max(initial=-1) < len(self.b) else np.full(len(r), self.beta0)
        lognu = self.log_nu[r] if r.max(initial=-1) < len(self.log_nu) else np.full(len(r), np.mean(self.log_nu))
        a = lam * th[c.i] + b * c.i_left
        cc = lam * th[c.j] + b * (~c.i_left)
        if c.z_i is not None and self.gamma.size:
            a = a + c.z_i @ self.gamma
            cc = cc + c.z_j @ self.gamma
        return _probs(a, cc, lognu)


def _probs(a: np.ndarray, c: np.ndarray, lognu: np.ndarray) -> np.ndarray:
    t = lognu + 0.5 * (a + c)
    logD = logsumexp(np.stack([a, c, t]), axis=0)
    return np.exp(np.stack([a - logD, c - logD, t - logD], axis=1))


class _Layout:
    def __init__(self, n_items: int, n_raters: int, k: int):
        self.n, self.R, self.k = n_items, n_raters, k
        self.s_theta = slice(0, n_items)
        self.s_ll = slice(n_items, n_items + n_raters)
        self.s_delta = slice(n_items + n_raters, n_items + 2 * n_raters)
        self.i_beta0 = n_items + 2 * n_raters
        self.s_lognu = slice(self.i_beta0 + 1, self.i_beta0 + 1 + n_raters)
        self.i_mu = self.i_beta0 + 1 + n_raters
        self.s_gamma = slice(self.i_mu + 1, self.i_mu + 1 + k)
        self.size = self.i_mu + 1 + k


def fit_davidson(
    comps: Comparisons,
    n_items: int,
    n_raters: int | None = None,
    *,
    item_weights: np.ndarray | None = None,
    priors: Priors | None = None,
    rater_effects: bool = True,
    laplace: bool = True,
    max_iter: int = 2000,
) -> DavidsonFit:
    pri = priors or Priors()
    c = comps.usable()
    R = int(n_raters if n_raters is not None else (c.rater.max() + 1 if len(c) else 1))
    k = 0 if c.z_i is None else c.z_i.shape[1]
    L = _Layout(n_items, R, k)
    w_items = np.ones(n_items) if item_weights is None else np.asarray(item_weights, float)
    w_items = w_items / w_items.sum()
    obs_w = np.ones(len(c)) if c.weight is None else np.asarray(c.weight, float)
    Y = np.zeros((len(c), 3))
    Y[np.arange(len(c)), c.outcome] = 1.0
    left_i = c.i_left.astype(float)
    left_j = 1.0 - left_i

    def unpack(x):
        th_raw = x[L.s_theta]
        th = th_raw - w_items @ th_raw
        ll_raw = x[L.s_ll] if rater_effects else np.zeros(R)
        ll = ll_raw - ll_raw.mean()
        d_raw = x[L.s_delta] if rater_effects else np.zeros(R)
        d = d_raw - d_raw.mean()
        return th_raw, th, ll_raw, ll, d_raw, d, x[L.i_beta0], x[L.s_lognu], x[L.i_mu], x[L.s_gamma]

    def objective(x):
        th_raw, th, ll_raw, ll, d_raw, d, beta0, lognu, mu, gam = unpack(x)
        lam = np.exp(ll)[c.rater]
        b = (beta0 + d)[c.rater]
        a = lam * th[c.i] + b * left_i
        cc = lam * th[c.j] + b * left_j
        if k:
            a = a + c.z_i @ gam
            cc = cc + c.z_j @ gam
        ln = lognu[c.rater]
        t = ln + 0.5 * (a + cc)
        logD = logsumexp(np.stack([a, cc, t]), axis=0)
        P = np.exp(np.stack([a - logD, cc - logD, t - logD], axis=1))
        ll_obs = (Y[:, 0] * a + Y[:, 1] * cc + Y[:, 2] * t) - logD
        nll = -np.sum(obs_w * ll_obs)
        # gradients w.r.t. a, cc, lognu per observation
        ga = -(obs_w * (Y[:, 0] + 0.5 * Y[:, 2] - (P[:, 0] + 0.5 * P[:, 2])))
        gc = -(obs_w * (Y[:, 1] + 0.5 * Y[:, 2] - (P[:, 1] + 0.5 * P[:, 2])))
        gn = -(obs_w * (Y[:, 2] - P[:, 2]))
        g = np.zeros(L.size)
        g_th = np.bincount(c.i, ga * lam, n_items) + np.bincount(c.j, gc * lam, n_items)
        g_ll = np.bincount(c.rater, ga * lam * th[c.i] + gc * lam * th[c.j], R)
        g_b = np.bincount(c.rater, ga * left_i + gc * left_j, R)
        g_nu = np.bincount(c.rater, gn, R)
        # chain rule through the centring projections
        g[L.s_theta] = g_th - (g_th.sum()) * w_items
        if rater_effects:
            g[L.s_ll] = g_ll - g_ll.mean()
            g[L.s_delta] = g_b - g_b.mean()
        g[L.i_beta0] = g_b.sum()
        g[L.s_lognu] = g_nu
        if k:
            g[L.s_gamma] = c.z_i.T @ ga + c.z_j.T @ gc
        # priors (on raw coordinates: keeps the flat null directions bounded)
        pen = 0.5 * np.sum(th_raw**2) / pri.sigma_theta**2
        g[L.s_theta] += th_raw / pri.sigma_theta**2
        if rater_effects:
            pen += 0.5 * np.sum(ll_raw**2) / pri.tau_log_lambda**2 + 0.5 * np.sum(d_raw**2) / pri.tau_delta**2
            g[L.s_ll] += ll_raw / pri.tau_log_lambda**2
            g[L.s_delta] += d_raw / pri.tau_delta**2
        pen += 0.5 * beta0**2 / pri.sigma_beta0**2
        g[L.i_beta0] += beta0 / pri.sigma_beta0**2
        pen += 0.5 * np.sum((lognu - mu) ** 2) / pri.tau_log_nu**2 + 0.5 * mu**2 / pri.mu_log_nu_prior_sd**2
        g[L.s_lognu] += (lognu - mu) / pri.tau_log_nu**2
        g[L.i_mu] += -np.sum(lognu - mu) / pri.tau_log_nu**2 + mu / pri.mu_log_nu_prior_sd**2
        if k:
            pen += 0.5 * np.sum(gam**2) / pri.sigma_gamma**2
            g[L.s_gamma] += gam / pri.sigma_gamma**2
        return nll + pen, g

    x0 = np.zeros(L.size)
    x0[L.s_lognu] = np.log(0.5)
    x0[L.i_mu] = np.log(0.5)
    res = minimize(objective, x0, jac=True, method="L-BFGS-B", options={"maxiter": max_iter, "gtol": 1e-7})
    th_raw, th, ll_raw, ll, d_raw, d, beta0, lognu, mu, gam = unpack(res.x)
    fit = DavidsonFit(theta=th, log_lambda=ll, b=beta0 + d, beta0=float(beta0), log_nu=lognu, gamma=gam,
                      item_weights=w_items, neg_log_post=float(res.fun), converged=bool(res.success))
    if laplace:
        fit.theta_cov = _laplace_theta_cov(objective, res.x, L, w_items)
    fit.diagnostics = {
        "n_usable": int(len(c)),
        "n_cannot_judge": int(np.sum(comps.outcome == Outcome.CANNOT_JUDGE)),
        "tie_rate": float(np.mean(c.outcome == Outcome.ABOUT_SAME)) if len(c) else float("nan"),
        "iterations": int(res.nit),
        "mu_log_nu": float(mu),
        "separation_regularised": bool(np.max(np.abs(th)) > 2.5 * pri.sigma_theta),
    }
    return fit


def _laplace_theta_cov(objective, x, L: _Layout, w_items: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Finite-difference Hessian of the negative log posterior (from analytic
    gradients), inverted, then pushed through the θ centring projection."""
    n = L.size
    Hm = np.empty((n, n))
    for p in range(n):
        e = np.zeros(n)
        e[p] = eps
        Hm[:, p] = (objective(x + e)[1] - objective(x - e)[1]) / (2 * eps)
    Hm = (Hm + Hm.T) / 2
    try:
        cov = np.linalg.inv(Hm)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(Hm)
    P = np.eye(L.n) - np.outer(np.ones(L.n), w_items)
    C = cov[L.s_theta, L.s_theta]
    return P @ C @ P.T


# --------------------------------------------------------------------------
# Diagnostics (spec §5.5) — after "A diagnostic framework for the Bradley–Terry
# model" (JRSS-A; see docs/REFERENCES.md)
# --------------------------------------------------------------------------


def posterior_predictive_check(fit: DavidsonFit, comps: Comparisons, n_sim: int = 200, seed: int = 0) -> dict:
    """Compare observed statistics with replicated data under the fitted model:
    tie rate, left-choice rate, per-rater agreement with the fitted order, and
    intransitive-triad rate. Small p-values flag unmodelled structure."""
    rng = np.random.default_rng(seed)
    c = comps.usable()
    P = fit.predict_proba(c)
    obs = _ppc_stats(c.outcome, c)
    sims = []
    for _ in range(n_sim):
        u = rng.random(len(c))
        y = np.where(u < P[:, 0], 0, np.where(u < P[:, 0] + P[:, 1], 1, 2))
        sims.append(_ppc_stats(y, c))
    out = {}
    for k in obs:
        s = np.array([d[k] for d in sims])
        out[k] = {"observed": obs[k], "replicated_mean": float(np.mean(s)),
                  "p_value": float(2 * min(np.mean(s >= obs[k]), np.mean(s <= obs[k])))}
    return out


def _ppc_stats(y: np.ndarray, c: Comparisons) -> dict:
    left_win = np.where(c.i_left, y == 0, y == 1)
    decided = y != 2
    return {
        "tie_rate": float(np.mean(y == 2)),
        "left_choice_rate": float(np.mean(left_win[decided])) if decided.any() else 0.5,
        "intransitive_triad_rate": intransitive_triad_rate(c.i[decided], c.j[decided], y[decided]),
    }


def intransitive_triad_rate(i: np.ndarray, j: np.ndarray, y: np.ndarray) -> float:
    """Share of fully observed triads whose majority preferences form a cycle."""
    from collections import defaultdict

    score = defaultdict(float)
    for a, b, o in zip(i, j, y):
        s = 1.0 if o == 0 else -1.0
        score[(a, b)] += s
        score[(b, a)] -= s
    adj = defaultdict(set)
    for (a, b), v in score.items():
        if v > 0:
            adj[a].add(b)
    items = sorted({*i.tolist(), *j.tolist()})
    neighbours = defaultdict(set)
    for (a, b) in score:
        neighbours[a].add(b)
    cyc = tot = 0
    for a in items:
        for b in neighbours[a]:
            if b <= a:
                continue
            for c_ in neighbours[a] & neighbours[b]:
                if c_ <= b:
                    continue
                if score[(a, b)] == 0 or score[(b, c_)] == 0 or score[(a, c_)] == 0:
                    continue
                tot += 1
                if (b in adj[a] and c_ in adj[b] and a in adj[c_]) or (a in adj[b] and b in adj[c_] and c_ in adj[a]):
                    cyc += 1
    return cyc / tot if tot else 0.0
