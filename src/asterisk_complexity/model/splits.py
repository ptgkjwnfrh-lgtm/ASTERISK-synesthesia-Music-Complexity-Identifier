"""Recording-family grouping and four-way corpus split (spec §7.2).

Assets are grouped by union-find over every leakage relation (versions,
encodings, perceptual duplicates, artist, production family, dataset
duplicates, close covers). Whole groups are then assigned deterministically
(by a keyed hash of the group id) to exactly one of:

1. development/training   2. model-selection validation
3. interval calibration    4. locked release challenge
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from enum import Enum
from typing import Iterable


class Relation(str, Enum):
    ORIGINAL_OF = "original_of"
    REMASTER = "remaster"
    EDIT = "edit"
    REMIX = "remix"
    INSTRUMENTAL = "instrumental"
    KARAOKE = "karaoke"
    LIVE = "live"
    STEM = "stem"
    ALTERNATE_ENCODING = "alternate_encoding"
    PERCEPTUAL_DUPLICATE = "perceptual_duplicate"
    SAME_ARTIST = "same_artist"
    PRODUCTION_FAMILY = "production_family"
    DATASET_DUPLICATE = "dataset_duplicate"
    CLOSE_COVER = "close_cover"


class Corpus(str, Enum):
    TRAIN = "train"
    VALIDATION = "validation"
    CALIBRATION = "calibration"
    CHALLENGE = "challenge"


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def recording_families(assets: Iterable[str], relations: Iterable[tuple[str, str, Relation]]) -> dict[str, str]:
    uf = UnionFind()
    for a in assets:
        uf.find(a)
    for a, b, _rel in relations:
        uf.union(a, b)
    return {a: uf.find(a) for a in uf.parent}


DEFAULT_PROPORTIONS = {Corpus.TRAIN: 0.55, Corpus.VALIDATION: 0.15, Corpus.CALIBRATION: 0.15, Corpus.CHALLENGE: 0.15}


def assign_corpora(families: dict[str, str], *, salt: str, proportions=None) -> dict[str, Corpus]:
    """Deterministic, family-level assignment. The salt is fixed at
    preregistration; changing it is a new split (and a new evaluation)."""
    props = proportions or DEFAULT_PROPORTIONS
    edges, acc = [], 0.0
    for c, p in props.items():
        acc += p
        edges.append((acc, c))
    out: dict[str, Corpus] = {}
    for asset, fam in families.items():
        h = int(hashlib.sha256(f"{salt}:{fam}".encode()).hexdigest()[:12], 16) / 16**12
        out[asset] = next(c for e, c in edges if h < e or e == edges[-1][0])
    return out


def assert_no_leakage(families: dict[str, str], corpora: dict[str, Corpus]) -> None:
    seen: dict[str, Corpus] = {}
    for a, fam in families.items():
        c = corpora[a]
        if seen.setdefault(fam, c) != c:
            raise AssertionError(f"family {fam} spans {seen[fam].value} and {c.value}")


def family_sizes(families: dict[str, str]) -> dict[str, int]:
    d: dict[str, int] = defaultdict(int)
    for f in families.values():
        d[f] += 1
    return dict(d)
