"""Axis audio model q_a(x, m) = f_a(x, m) (spec §7.1).

A penalised generalised additive model (P-splines: cubic B-spline bases with
a second-order difference penalty, Eilers & Marx, Statistical Science 11(2),
1996) over valid features, plus a linear term on each feature's missingness
indicator. It is trained by minimising the weighted Davidson negative
log-likelihood of human pairwise outcomes with the item worth θ replaced by
the predicted q:

    P(i_more) ∝ exp(q_i + β₀·1[i left]),  P(tie) ∝ ν·√(exp(q_i) exp(q_j))

Monotone shape constraints are opt-in per feature, only where a
definitional relation is defensible (spec §7.1), and are enforced by
non-negative (or non-positive) coefficient increments.

Missing features are never zero-filled as *evidence*: they are imputed with
the training median *inside the model* only, and the missingness indicator
carries its own coefficient. Axis abstention is decided separately.

Prohibited predictors (artist, popularity, engagement, label, release
success, genre label) are rejected by name.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.special import logsumexp

from ..comparisons.davidson import Comparisons

PROHIBITED_PREDICTORS = ("artist", "popularity", "engagement", "label", "release", "genre", "streams", "chart")


def _check_names(names):
    for n in names:
        low = n.lower()
        if any(p in low for p in PROHIBITED_PREDICTORS):
            raise ValueError(f"prohibited predictor for core complexity: {n}")


def bspline_basis(x: np.ndarray, knots: np.ndarray, degree: int = 3) -> np.ndarray:
    t = np.r_[[knots[0]] * degree, knots, [knots[-1]] * degree]
    n_basis = len(t) - degree - 1
    xc = np.clip(x, knots[0], knots[-1] - 1e-9)
    B = np.empty((len(x), n_basis))
    for k in range(n_basis):
        c = np.zeros(n_basis)
        c[k] = 1
        B[:, k] = BSpline(t, c, degree, extrapolate=False)(xc)
    return np.nan_to_num(B)


@dataclass
class FeatureSpec:
    name: str
    knots: np.ndarray
    median: float
    scale_lo: float
    scale_hi: float
    monotone: int = 0  # +1 increasing, -1 decreasing, 0 free


@dataclass
class AxisModel:
    axis: str
    specs: list[FeatureSpec]
    coef: np.ndarray            # concatenated spline coefficients
    miss_coef: np.ndarray       # one per feature
    beta0: float                # order effect
    log_nu: float               # tie parameter
    affine: tuple[float, float] = (0.0, 1.0)  # latent recalibration a + b·q (fit on validation)
    meta: dict = field(default_factory=dict)

    # ---- design matrix --------------------------------------------------
    def _design(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cols, M = [], np.isnan(X).astype(float)
        for k, s in enumerate(self.specs):
            x = np.where(np.isnan(X[:, k]), s.median, X[:, k])
            x = (x - s.scale_lo) / max(s.scale_hi - s.scale_lo, 1e-12)
            B = bspline_basis(x, s.knots)
            cols.append(B)
        return np.concatenate(cols, axis=1), M

    def raw_q(self, X: np.ndarray) -> np.ndarray:
        B, M = self._design(np.asarray(X, float))
        return B @ self._effective_coef() + M @ self.miss_coef

    def predict(self, X: np.ndarray) -> np.ndarray:
        a, b = self.affine
        return a + b * self.raw_q(X)

    def _effective_coef(self) -> np.ndarray:
        return self.coef

    def _contrib_matrix(self, X: np.ndarray) -> np.ndarray:
        B, M = self._design(np.atleast_2d(np.asarray(X, float)))
        out, o = np.empty((B.shape[0], len(self.specs))), 0
        for k, s in enumerate(self.specs):
            nb = len(s.knots) + 2
            out[:, k] = B[:, o : o + nb] @ self.coef[o : o + nb] + M[:, k] * self.miss_coef[k]
            o += nb
        return out

    def feature_contributions(self, x: np.ndarray) -> dict[str, float]:
        """Per-feature additive contribution for one asset, centred on the
        training-corpus mean contribution so the sign says whether the
        feature raised or lowered this estimate relative to a typical track."""
        c = self._contrib_matrix(x)[0]
        mean = np.asarray(self.meta.get("contrib_mean", np.zeros(len(self.specs))))
        return {s.name: float(c[k] - mean[k]) for k, s in enumerate(self.specs)}

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()

    def to_dict(self) -> dict:
        return {
            "axis": self.axis,
            "specs": [{"name": s.name, "knots": s.knots.tolist(), "median": s.median, "scale_lo": s.scale_lo,
                       "scale_hi": s.scale_hi, "monotone": s.monotone} for s in self.specs],
            "coef": self.coef.tolist(), "miss_coef": self.miss_coef.tolist(), "beta0": self.beta0,
            "log_nu": self.log_nu, "affine": list(self.affine), "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "AxisModel":
        specs = [FeatureSpec(s["name"], np.asarray(s["knots"]), s["median"], s["scale_lo"], s["scale_hi"], s["monotone"])
                 for s in d["specs"]]
        return cls(d["axis"], specs, np.asarray(d["coef"]), np.asarray(d["miss_coef"]), d["beta0"], d["log_nu"],
                   tuple(d["affine"]), d.get("meta", {}))


def _diff_penalty(nb: int, order: int = 2) -> np.ndarray:
    D = np.diff(np.eye(nb), n=order, axis=0)
    return D.T @ D


def fit_axis_model(
    axis: str,
    X: np.ndarray,
    names: list[str],
    comps: Comparisons,
    *,
    n_knots: int = 6,
    smooth: float = 3.0,
    ridge: float = 0.3,
    monotone: dict[str, int] | None = None,
    max_iter: int = 1000,
) -> AxisModel:
    """Fit q on item features X (n_items × n_features, NaN = invalid) against
    the usable comparisons in ``comps`` (indices into X's rows)."""
    _check_names(names)
    X = np.asarray(X, float)
    monotone = monotone or {}
    specs = []
    for k, nm in enumerate(names):
        col = X[:, k]
        v = col[np.isfinite(col)]
        if v.size == 0:
            lo, hi, med = 0.0, 1.0, 0.0
        else:
            lo, hi = np.percentile(v, [1, 99])
            med = float(np.median(v))
            if hi <= lo:
                hi = lo + 1.0
        specs.append(FeatureSpec(nm, np.linspace(0, 1, n_knots), med, float(lo), float(hi), monotone.get(nm, 0)))
    model = AxisModel(axis, specs, np.array([]), np.zeros(len(names)), 0.0, np.log(0.5))
    B, M = model._design(X)
    nb = n_knots + 2
    P = np.zeros((B.shape[1], B.shape[1]))
    for k in range(len(names)):
        P[k * nb : (k + 1) * nb, k * nb : (k + 1) * nb] = smooth * _diff_penalty(nb) + ridge * np.eye(nb)

    c = comps.usable()
    w = np.ones(len(c)) if c.weight is None else np.asarray(c.weight, float)
    Y = np.zeros((len(c), 3))
    Y[np.arange(len(c)), c.outcome] = 1
    li = c.i_left.astype(float)
    lj = 1 - li
    n_coef = B.shape[1]
    n_m = len(names)

    # monotone features: coef = base + cumsum(increments), increments sign-constrained
    mono_idx = [k for k, s in enumerate(specs) if s.monotone]

    def to_coef(theta_c):
        coef = theta_c.copy()
        for k in mono_idx:
            seg = theta_c[k * nb : (k + 1) * nb]
            coef[k * nb : (k + 1) * nb] = np.r_[seg[0], seg[0] + np.cumsum(seg[1:])]
        return coef

    def jac_back(g_coef):
        g = g_coef.copy()
        for k in mono_idx:
            seg = g_coef[k * nb : (k + 1) * nb]
            rev = np.cumsum(seg[::-1])[::-1]  # d/d inc_m = sum_{l>=m} g_l
            g[k * nb : (k + 1) * nb] = np.r_[rev[0], rev[1:]]
        return g

    def obj(p):
        tc, mc, beta0, lognu = p[:n_coef], p[n_coef : n_coef + n_m], p[-2], p[-1]
        coef = to_coef(tc)
        q = B @ coef + M @ mc
        a = q[c.i] + beta0 * li
        cc = q[c.j] + beta0 * lj
        t = lognu + 0.5 * (a + cc)
        logD = logsumexp(np.stack([a, cc, t]), axis=0)
        Pr = np.exp(np.stack([a - logD, cc - logD, t - logD], axis=1))
        nll = -np.sum(w * ((Y[:, 0] * a + Y[:, 1] * cc + Y[:, 2] * t) - logD))
        ga = -w * (Y[:, 0] + 0.5 * Y[:, 2] - Pr[:, 0] - 0.5 * Pr[:, 2])
        gc = -w * (Y[:, 1] + 0.5 * Y[:, 2] - Pr[:, 1] - 0.5 * Pr[:, 2])
        gq = np.bincount(c.i, ga, len(q)) + np.bincount(c.j, gc, len(q))
        g_coef = B.T @ gq + P @ coef
        g_m = M.T @ gq + ridge * mc
        g_b = np.sum(ga * li + gc * lj)
        g_n = -np.sum(w * (Y[:, 2] - Pr[:, 2]))
        pen = 0.5 * coef @ P @ coef + 0.5 * ridge * mc @ mc
        return nll + pen, np.r_[jac_back(g_coef), g_m, g_b, g_n]

    bounds = [(None, None)] * (n_coef + n_m + 2)
    for k in mono_idx:
        sgn = specs[k].monotone
        for m in range(1, nb):
            bounds[k * nb + m] = (0, None) if sgn > 0 else (None, 0)
    p0 = np.zeros(n_coef + n_m + 2)
    p0[-1] = np.log(0.5)
    res = minimize(obj, p0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": max_iter})
    coef = to_coef(res.x[:n_coef])
    model.coef = coef
    model.miss_coef = res.x[n_coef : n_coef + n_m]
    model.beta0 = float(res.x[-2])
    model.log_nu = float(res.x[-1])
    # centre q on the training items so its location matches the θ constraint
    shift = float(np.mean(model.raw_q(X)))
    model.affine = (-shift, 1.0)
    contrib_mean = model._contrib_matrix(X).mean(axis=0).tolist()
    model.meta = {"converged": bool(res.success), "n_train_items": int(X.shape[0]), "n_train_comparisons": int(len(c)),
                  "smooth": smooth, "ridge": ridge, "n_knots": n_knots,
                  "contrib_mean": contrib_mean}
    return model


def recalibrate_affine(model: AxisModel, X_val: np.ndarray, theta_val: np.ndarray) -> AxisModel:
    """Least-squares map of raw q onto held-out latent θ (validation corpus
    only — never the calibration or challenge corpora)."""
    q = model.raw_q(X_val)
    A = np.c_[np.ones_like(q), q]
    (a, b), *_ = np.linalg.lstsq(A, theta_val, rcond=None)
    model.affine = (float(a), float(max(b, 1e-3)))
    return model


@dataclass
class SingleFeatureBaseline:
    """The strongest preregistered simple baseline: one feature, signed,
    chosen on the validation corpus (spec §10.3, §12.2)."""

    name: str
    index: int
    sign: float
    median: float

    def predict(self, X: np.ndarray) -> np.ndarray:
        x = X[:, self.index]
        return self.sign * np.where(np.isnan(x), self.median, x)


def best_single_feature(X: np.ndarray, names: list[str], comps: Comparisons) -> SingleFeatureBaseline:
    c = comps.usable()
    decided = c.outcome != 2
    best, best_acc = None, -1.0
    for k, nm in enumerate(names):
        col = X[:, k]
        if np.all(np.isnan(col)):
            continue
        med = float(np.nanmedian(col))
        x = np.where(np.isnan(col), med, col)
        d = x[c.i[decided]] - x[c.j[decided]]
        y = np.where(c.outcome[decided] == 0, 1.0, -1.0)
        acc = np.mean(np.sign(d) == y)
        sign = 1.0
        if acc < 0.5:
            acc, sign = 1 - acc, -1.0
        if acc > best_acc:
            best, best_acc = SingleFeatureBaseline(nm, k, sign, med), acc
    if best is None:
        raise ValueError("no usable baseline feature")
    return best
