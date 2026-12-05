"""Locked, versioned policy. Thresholds are read from JSON whose SHA-256 is
recorded with every result, so a changed threshold is a visible version change
(spec §8.3)."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

DEFAULT_POLICY = "complexity-policy-1.0.json"


@dataclass(frozen=True)
class Policy:
    raw: dict[str, Any]
    sha256: str

    def __getattr__(self, key: str) -> Any:
        try:
            return self.raw[key]
        except KeyError as e:
            raise AttributeError(key) from e

    @property
    def version(self) -> str:
        return self.raw["policy_version"]

    def with_overrides(self, **sections: dict[str, Any]) -> "Policy":
        """Return a policy with section overrides; the hash changes accordingly."""
        raw = copy.deepcopy(self.raw)
        for k, v in sections.items():
            if isinstance(v, dict) and isinstance(raw.get(k), dict):
                raw[k].update(v)
            else:
                raw[k] = v
        blob = json.dumps(raw, sort_keys=True).encode()
        return Policy(raw, hashlib.sha256(blob).hexdigest())


def load_policy(path: str | Path | None = None) -> Policy:
    if path is None:
        blob = resources.files(__package__).joinpath(DEFAULT_POLICY).read_bytes()
    else:
        blob = Path(path).read_bytes()
    raw = json.loads(blob)
    return Policy(raw, hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest())
