"""Comparison-graph design and diagnostics (spec §5.4, §6.1).

Relative locations are identified only on a connected comparison graph. The
precision of Bradley–Terry-type estimates is governed by the graph Laplacian:
the minimax error depends on its spectrum (Shah et al., "Estimation from
pairwise comparisons: sharp minimax bounds with topology dependence", JMLR 17,
2016), and Var(θ̂_i − θ̂_j) scales with the effective resistance between i and j
(Hendrickx, Olshevsky & Saligrama, "Graph resistance and learning from
pairwise comparisons", ICML 2019). Both are reported so that graph degree can be
chosen by simulation (spec §6.3) rather than convenience.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def laplacian(i: np.ndarray, j: np.ndarray, n: int, w: np.ndarray | None = None) -> np.ndarray:
    w = np.ones(len(i)) if w is None else np.asarray(w, float)
    A = np.zeros((n, n))
    np.add.at(A, (i, j), w)
    np.add.at(A, (j, i), w)
    return np.diag(A.sum(axis=1)) - A


@dataclass
class GraphReport:
    n_items: int
    n_edges: int
    n_components: int
    component_sizes: list[int]
    algebraic_connectivity: float      # λ₂ of the Laplacian
    normalized_connectivity: float     # λ₂ / mean degree
    max_effective_resistance: float
    mean_effective_resistance: float
    min_degree: int
    isolated_items: list[int]
    cluster_bridges: dict = field(default_factory=dict)

    @property
    def connected(self) -> bool:
        return self.n_components == 1


def analyse(i: np.ndarray, j: np.ndarray, n: int, clusters: np.ndarray | None = None) -> GraphReport:
    i, j = np.asarray(i, int), np.asarray(j, int)
    A = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    ncomp, labels = connected_components(A, directed=False)
    sizes = np.bincount(labels).tolist()
    L = laplacian(i, j, n)
    deg = np.diag(L)
    ev = np.linalg.eigvalsh(L)
    lam2 = float(ev[1]) if n > 1 else 0.0
    if ncomp == 1:
        Lp = np.linalg.pinv(L)
        d = np.diag(Lp)
        R = d[:, None] + d[None, :] - 2 * Lp
        iu = np.triu_indices(n, 1)
        rmax, rmean = float(R[iu].max()), float(R[iu].mean())
    else:
        rmax = rmean = float("inf")
    bridges = {}
    if clusters is not None:
        clusters = np.asarray(clusters)
        for a, b in zip(clusters[i], clusters[j]):
            if a != b:
                key = tuple(sorted((str(a), str(b))))
                bridges[key] = bridges.get(key, 0) + 1
    return GraphReport(n, len(i), int(ncomp), sizes, lam2, lam2 / max(deg.mean(), 1e-12), rmax, rmean,
                       int(deg.min()) if n else 0, np.where(deg == 0)[0].tolist(), bridges)


# --------------------------------------------------------------------------
# Randomised backbone (spec §6.1)
# --------------------------------------------------------------------------


@dataclass
class PairPlan:
    i: np.ndarray
    j: np.ndarray
    kind: np.ndarray             # within / bridge / anchor / repeat / reversed / near_tie / clear
    i_left: np.ndarray
    selection_prob: np.ndarray   # probability with which each pair was drawn


def backbone(
    n_items: int,
    clusters: np.ndarray,
    *,
    degree: int = 6,
    bridge_share: float = 0.25,
    anchors: np.ndarray | None = None,
    anchor_pairs_per_item: int = 1,
    repeat_share: float = 0.05,
    reversed_share: float = 0.05,
    seed: int = 0,
) -> PairPlan:
    """Preregistered randomised connected design.

    Every item gets ``degree`` comparisons on average: a random spanning cycle
    inside each cluster guarantees within-cluster connectivity, random bridges
    link clusters, anchors connect every batch to a shared scale, and repeated
    and order-reversed pairs measure within-rater reliability and order bias.
    """
    rng = np.random.default_rng(seed)
    clusters = np.asarray(clusters)
    pairs: list[tuple[int, int, str]] = []
    labels = np.unique(clusters)
    for c in labels:
        members = rng.permutation(np.where(clusters == c)[0])
        if len(members) > 1:
            for a, b in zip(members, np.roll(members, -1)):
                if a != b:
                    pairs.append((int(a), int(b), "within"))
    # cross-cluster spanning chain + random bridges
    reps = [int(rng.choice(np.where(clusters == c)[0])) for c in labels]
    for a, b in zip(reps[:-1], reps[1:]):
        pairs.append((a, b, "bridge"))
    target_edges = degree * n_items // 2
    n_bridge = int(bridge_share * target_edges)
    tries = 0
    while sum(k == "bridge" for *_, k in pairs) < n_bridge and tries < 50 * n_bridge and len(labels) > 1:
        tries += 1
        a, b = rng.integers(0, n_items, 2)
        if clusters[a] != clusters[b]:
            pairs.append((int(a), int(b), "bridge"))
    while len(pairs) < target_edges:
        a, b = rng.integers(0, n_items, 2)
        if a != b and clusters[a] == clusters[b]:
            pairs.append((int(a), int(b), "within"))
    if anchors is not None and len(anchors):
        for it in range(n_items):
            for _ in range(anchor_pairs_per_item):
                an = int(rng.choice(anchors))
                if an != it:
                    pairs.append((it, an, "anchor"))
    base = list(pairs)
    for idx in rng.choice(len(base), int(repeat_share * len(base)), replace=False):
        a, b, _ = base[idx]
        pairs.append((a, b, "repeat"))
    rev_src = rng.choice(len(base), int(reversed_share * len(base)), replace=False)
    for idx in rev_src:
        a, b, _ = base[idx]
        pairs.append((b, a, "reversed"))
    i = np.array([p[0] for p in pairs])
    j = np.array([p[1] for p in pairs])
    kind = np.array([p[2] for p in pairs])
    left = rng.random(len(pairs)) < 0.5  # randomised presentation order
    # a reversed pair shows the original pair in the opposite screen order:
    # the original left item (a if left[idx]) is now on the right, so the
    # swapped "i" (= b) is on the left exactly when a was on the left before.
    n_rev = len(rev_src)
    if n_rev:
        left[len(pairs) - n_rev :] = left[rev_src]
    return PairPlan(i, j, kind, left, np.ones(len(pairs)))


# --------------------------------------------------------------------------
# Active sampling with positivity (spec §6.1)
# --------------------------------------------------------------------------


def active_select(theta: np.ndarray, theta_var: np.ndarray, candidates: np.ndarray, n_select: int, *,
                  temperature: float = 1.0, floor: float = 0.2, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Sample pairs with probability proportional to a softmax of expected
    information, mixed with a uniform floor so every candidate keeps a
    selection probability ≥ floor / |candidates| (positivity).

    Information proxy: p(1−p)·Var(θ_i − θ_j) — the expected reduction in
    uncertainty is largest for close, uncertain pairs. Uses only observed
    history (θ, Var) so selection is ignorable given the history.

    Returns selected candidate indices and their per-draw selection
    probabilities (to be stored for propensity-weighted sensitivity fits).
    """
    rng = np.random.default_rng(seed)
    a, b = candidates[:, 0], candidates[:, 1]
    p = 1 / (1 + np.exp(-(theta[a] - theta[b])))
    info = p * (1 - p) * (theta_var[a] + theta_var[b])
    z = info / max(info.std(), 1e-12) / temperature
    soft = np.exp(z - z.max())
    soft /= soft.sum()
    probs = (1 - floor) * soft + floor / len(candidates)
    chosen = rng.choice(len(candidates), size=min(n_select, len(candidates)), replace=False, p=probs)
    # inclusion probability for sampling without replacement ≈ 1-(1-p)^n (Poisson approx.)
    incl = 1 - (1 - probs[chosen]) ** n_select
    return chosen, incl
