"""Simulated listener panels for exercising the pipeline end to end.

**Simulation only.** The listeners here are a hierarchical Davidson process
over a latent that is, by construction, a nonlinear function of a subset of
features plus item-level noise that no feature explains. This lets the whole
train → calibrate → challenge → gate path run before any human labels exist,
and lets tests check that the statistics behave (coverage, ceilings,
abstention). It says nothing about whether real listeners agree with the
features; only the human pilot (spec §18, weeks 6–9) can.
"""

from __future__ import annotations

import zlib

import numpy as np

from ..axes import Axis
from ..comparisons.davidson import Comparisons, Outcome
from ..comparisons.graph import backbone
from ..features import AXIS_FEATURES
from ..model.splits import assign_corpora
from ..train import AxisData, TrainingCorpus


def make_corpus(n_items: int = 400, n_raters: int = 40, axes=(Axis.RHYTHM_METER,), *, degree: int = 12,
                raters_per_pair: int = 2, n_slices: int = 3, unexplained_sd: float = 0.35, missing_rate: float = 0.05,
                cannot_judge_rate: float = 0.05, seed: int = 0) -> tuple[TrainingCorpus, dict[Axis, np.ndarray]]:
    rng = np.random.default_rng(seed)
    # recording families of size 1–3 sharing most of their latent
    fam = []
    f = 0
    while len(fam) < n_items:
        size = int(rng.choice([1, 1, 2, 3]))
        fam += [f"fam{f:05d}"] * size
        f += 1
    families = np.array(fam[:n_items])
    slices = np.array([f"slice{int(h) % n_slices}" for h in rng.integers(0, 10**6, n_items)])
    # slices are constant within a family
    first = {}
    for k, fm in enumerate(families):
        slices[k] = first.setdefault(fm, slices[k])
    assignment = assign_corpora({f"item{k}": families[k] for k in range(n_items)}, salt=f"sim-{seed}")
    corpus = np.array([assignment[f"item{k}"].value for k in range(n_items)])
    truths = {}
    axes_data = {}
    lam = np.exp(rng.normal(0, 0.3, n_raters))
    lam /= np.exp(np.mean(np.log(lam)))
    bias = 0.05 + rng.normal(0, 0.1, n_raters)
    lognu = rng.normal(np.log(0.4), 0.3, n_raters)
    for axis in axes:
        names = list(AXIS_FEATURES[axis])
        p = len(names)
        fam_latent = {fm: rng.normal() for fm in np.unique(families)}
        Z = rng.normal(size=(n_items, p))
        for k, fm in enumerate(families):
            Z[k] = 0.7 * Z[k] + 0.3 * fam_latent[fm]
        unavailable = [k for k, nm in enumerate(names)
                       if "reference_surprisal" in nm or nm in ("instrument_family_activity", "texture_posterior")]
        w = rng.normal(0, 1, p) * (rng.random(p) < 0.6)
        w[unavailable] = 0.0  # the latent depends only on evidence the extractors can supply
        if not np.any(w):
            w[[k for k in range(p) if k not in unavailable][0]] = 1.0
        theta = (Z @ w) / max(np.linalg.norm(w), 1e-9) + 0.4 * np.tanh(Z @ w / max(np.linalg.norm(w), 1e-9))
        theta += rng.normal(0, unexplained_sd, n_items)
        theta = 1.2 * (theta - theta.mean()) / theta.std()
        X = Z * rng.uniform(0.5, 3, p) + rng.uniform(-1, 4, p)
        X[rng.random(X.shape) < missing_rate] = np.nan
        X[:, unavailable] = np.nan
        plan = backbone(n_items, slices, degree=degree, anchors=rng.choice(n_items, 8, replace=False),
                        seed=seed + zlib.crc32(axis.value.encode()) % 1000)
        I = np.repeat(plan.i, raters_per_pair)
        J = np.repeat(plan.j, raters_per_pair)
        L = np.repeat(plan.i_left, raters_per_pair)
        r = rng.integers(0, n_raters, len(I))
        a = lam[r] * theta[I] + bias[r] * L
        c = lam[r] * theta[J] + bias[r] * (~L)
        t = lognu[r] + 0.5 * (a + c)
        m = np.max(np.stack([a, c, t]), 0)
        P = np.exp(np.stack([a, c, t]) - m)
        P /= P.sum(0)
        u = rng.random(len(I))
        y = np.where(u < P[0], Outcome.I_MORE, np.where(u < P[0] + P[1], Outcome.J_MORE, Outcome.ABOUT_SAME))
        y = np.where(rng.random(len(I)) < cannot_judge_rate, Outcome.CANNOT_JUDGE, y)
        axes_data[axis] = AxisData(X, Comparisons(I, J, r, y, L), n_raters, names)
        truths[axis] = theta
    tc = TrainingCorpus([f"item{k}" for k in range(n_items)], families, corpus, axes_data, slices)
    return tc, truths
