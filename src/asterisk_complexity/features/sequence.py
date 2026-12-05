"""Sequence statistics shared by rhythm, harmony, melody and form.

Self-surprisal follows the information-dynamics approach of IDyOM
(Pearce, 2005; Pearce, 2018, Ann. N.Y. Acad. Sci. 1423): a model is trained
incrementally on the piece itself ("short-term model") and each event's
information content is -log2 P(event | context). The reference-surprisal
("long-term model") variant needs a corpus model trained on the frozen
reference corpus; without one the feature is reported unavailable rather than
approximated.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Hashable, Sequence

import numpy as np


def online_surprisal(seq: Sequence[Hashable], order: int = 2, alphabet: int | None = None) -> np.ndarray:
    """Information content of each event under an incrementally trained
    variable-order Markov model with escape-to-lower-order backoff
    (a simplified PPM-C blend, Cleary & Witten 1984; Moffat 1990)."""
    seq = list(seq)
    A = alphabet or max(2, len(set(seq)))
    counts: list[dict[tuple, Counter]] = [defaultdict(Counter) for _ in range(order + 1)]
    ic = np.empty(len(seq))
    for t, sym in enumerate(seq):
        p = None
        escape_mass = 1.0
        for k in range(min(order, t), -1, -1):
            ctx = tuple(seq[t - k : t])
            c = counts[k].get(ctx)
            if not c:
                continue
            total = sum(c.values())
            distinct = len(c)
            # PPM method C: escape probability = distinct / (total + distinct)
            if sym in c:
                p = escape_mass * c[sym] / (total + distinct)
                break
            escape_mass *= distinct / (total + distinct)
        if p is None:
            p = escape_mass / A
        ic[t] = -np.log2(max(p, 1e-12))
        for k in range(0, min(order, t) + 1):
            counts[k][tuple(seq[t - k : t])][sym] += 1
    return ic


def ngram_repeat_rate(seq: Sequence[Hashable], n: int = 3) -> float:
    """Share of n-grams that already occurred earlier in the sequence."""
    seq = list(seq)
    if len(seq) < n + 1:
        return float("nan")
    seen: set[tuple] = set()
    rep = 0
    total = 0
    for i in range(len(seq) - n + 1):
        g = tuple(seq[i : i + n])
        total += 1
        if g in seen:
            rep += 1
        seen.add(g)
    return rep / total


def transition_entropy(states: Sequence[Hashable]) -> float:
    """Conditional entropy H(S_t | S_{t-1}) in bits."""
    states = list(states)
    if len(states) < 3:
        return float("nan")
    pair = Counter(zip(states[:-1], states[1:]))
    prev = Counter(states[:-1])
    n = sum(pair.values())
    h = 0.0
    for (a, _b), c in pair.items():
        h -= (c / n) * np.log2(c / prev[a])
    return float(h)


def state_entropy(states: Sequence[Hashable]) -> float:
    c = np.array(list(Counter(states).values()), dtype=float)
    if c.size == 0:
        return float("nan")
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def foote_novelty(ssm: np.ndarray, kernel_half: int) -> np.ndarray:
    """Checkerboard-kernel novelty on a self-similarity matrix
    (Foote, ICME 2000), Gaussian-tapered."""
    L = kernel_half
    n = ssm.shape[0]
    if n < 2 * L + 1:
        return np.zeros(n)
    g = np.exp(-0.5 * (np.linspace(-2, 2, 2 * L) ** 2))
    taper = np.outer(g, g)
    sign = np.outer(np.r_[-np.ones(L), np.ones(L)], np.r_[-np.ones(L), np.ones(L)])
    K = taper * sign
    pad = np.pad(ssm, L, mode="constant")
    nov = np.zeros(n)
    for i in range(n):
        nov[i] = np.sum(pad[i : i + 2 * L, i : i + 2 * L] * K)
    nov = np.maximum(nov, 0)
    m = nov.max()
    return nov / m if m > 0 else nov


def peak_pick(x: np.ndarray, min_gap: int, rel_height: float = 0.2) -> np.ndarray:
    from scipy.signal import find_peaks

    if x.size == 0:
        return np.array([], dtype=int)
    peaks, _ = find_peaks(x, distance=max(1, min_gap), height=rel_height * (x.max() if x.max() > 0 else 1))
    return peaks
