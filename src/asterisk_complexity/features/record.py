"""Feature record contract (spec §4.1).

Every production feature returns

    (value, unit, validity, evidence_tier, uncertainty, reason_codes,
     extractor_version, source_scope, window, coverage)

Bare floats are rejected at the feature-store boundary, and an invalid feature
never carries a numeric value: missing evidence is never converted to zero
(spec §3.2).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Iterable, Mapping


class EvidenceTier(str, Enum):
    MEASURED = "measured"        # direct signal measurement with a defined unit
    ESTIMATED = "estimated"      # output of a detector/estimator (beats, f0, keys)
    PROXY = "proxy"              # a heuristic stand-in for a perceptual quantity
    UNAVAILABLE = "unavailable"  # no evidence; value must be None


class SourceScope(str, Enum):
    FULL_MIX = "full_mix"
    HARMONIC_COMPONENT = "harmonic_component"
    PERCUSSIVE_COMPONENT = "percussive_component"
    STEREO_IMAGE = "stereo_image"
    STEM = "stem"


@dataclass(frozen=True)
class Window:
    start_s: float
    end_s: float

    def to_dict(self) -> dict[str, float]:
        return {"start_s": round(self.start_s, 3), "end_s": round(self.end_s, 3)}


@dataclass(frozen=True)
class Uncertainty:
    """Standard error of the feature value and how it was obtained."""

    se: float | None
    method: str  # e.g. "block_bootstrap", "analytic", "not_estimable"


@dataclass(frozen=True)
class FeatureRecord:
    name: str
    value: float | None
    unit: str
    validity: bool
    evidence_tier: EvidenceTier
    uncertainty: Uncertainty
    reason_codes: tuple[str, ...]
    extractor_version: str
    source_scope: SourceScope
    window: Window
    coverage: float  # fraction of the window that contributed evidence, 0..1

    def __post_init__(self) -> None:
        if self.validity:
            if self.value is None or not math.isfinite(float(self.value)):
                raise FeatureContractError(f"{self.name}: valid feature needs a finite value")
            if self.evidence_tier is EvidenceTier.UNAVAILABLE:
                raise FeatureContractError(f"{self.name}: valid feature cannot be 'unavailable'")
        else:
            if self.value is not None:
                raise FeatureContractError(
                    f"{self.name}: invalid feature must carry value=None (never a fabricated 0)"
                )
            if not self.reason_codes:
                raise FeatureContractError(f"{self.name}: invalid feature needs a reason code")
        if not 0.0 <= self.coverage <= 1.0:
            raise FeatureContractError(f"{self.name}: coverage must lie in [0, 1]")
        if not self.unit:
            raise FeatureContractError(f"{self.name}: unit is required")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["evidence_tier"] = self.evidence_tier.value
        d["source_scope"] = self.source_scope.value
        d["window"] = self.window.to_dict()
        d["reason_codes"] = list(self.reason_codes)
        return d


class FeatureContractError(ValueError):
    pass


def valid(
    name: str,
    value: float,
    unit: str,
    *,
    tier: EvidenceTier,
    version: str,
    window: Window,
    scope: SourceScope = SourceScope.FULL_MIX,
    se: float | None = None,
    se_method: str | None = None,
    coverage: float = 1.0,
    reasons: Iterable[str] = (),
) -> FeatureRecord:
    value = float(value)
    if not math.isfinite(value):
        return invalid(name, unit, ("non_finite_value",), version=version, window=window, scope=scope)
    unc = Uncertainty(
        None if se is None or not math.isfinite(se) else float(se),
        se_method or ("not_estimable" if se is None else "analytic"),
    )
    return FeatureRecord(
        name, value, unit, True, tier, unc, tuple(reasons), version, scope, window,
        float(min(1.0, max(0.0, coverage))),
    )


def invalid(
    name: str,
    unit: str,
    reasons: Iterable[str],
    *,
    version: str,
    window: Window,
    scope: SourceScope = SourceScope.FULL_MIX,
    coverage: float = 0.0,
) -> FeatureRecord:
    return FeatureRecord(
        name, None, unit, False, EvidenceTier.UNAVAILABLE, Uncertainty(None, "not_estimable"),
        tuple(reasons) or ("unspecified",), version, scope, window,
        float(min(1.0, max(0.0, coverage))),
    )


@dataclass
class FeatureSet:
    """The feature-store boundary: only FeatureRecord objects get in."""

    records: dict[str, FeatureRecord] = field(default_factory=dict)

    def add(self, rec: Any) -> None:
        if not isinstance(rec, FeatureRecord):
            raise FeatureContractError(
                f"feature store rejects {type(rec).__name__}; bare values are not features"
            )
        if rec.name in self.records:
            raise FeatureContractError(f"duplicate feature {rec.name}")
        self.records[rec.name] = rec

    def extend(self, recs: Iterable[Any]) -> None:
        for r in recs:
            self.add(r)

    def __getitem__(self, name: str) -> FeatureRecord:
        return self.records[name]

    def __contains__(self, name: str) -> bool:
        return name in self.records

    def get_value(self, name: str) -> float | None:
        r = self.records.get(name)
        return r.value if r is not None and r.validity else None

    def valid_fraction(self, names: Iterable[str]) -> float:
        names = list(names)
        if not names:
            return 0.0
        return sum(1 for n in names if n in self.records and self.records[n].validity) / len(names)

    def to_dict(self) -> dict[str, Any]:
        return {k: v.to_dict() for k, v in sorted(self.records.items())}

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> "FeatureSet":
        fs = cls()
        for name, d in m.items():
            fs.add(
                FeatureRecord(
                    name=d["name"],
                    value=d["value"],
                    unit=d["unit"],
                    validity=d["validity"],
                    evidence_tier=EvidenceTier(d["evidence_tier"]),
                    uncertainty=Uncertainty(**d["uncertainty"]),
                    reason_codes=tuple(d["reason_codes"]),
                    extractor_version=d["extractor_version"],
                    source_scope=SourceScope(d["source_scope"]),
                    window=Window(**d["window"]),
                    coverage=d["coverage"],
                )
            )
        return fs
