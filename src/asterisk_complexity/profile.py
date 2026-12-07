"""End-to-end Music Complexity Profile (spec §17 API contract).

    admit → extract evidence → per-axis support → q̂ → OOD → conformal interval
          → abstention → public score → literal evidence → sensory language

Without a trained, rights-cleared model bundle every axis returns
``dependency_unavailable``: the system never invents a score.
"""

from __future__ import annotations

import json
import math
import platform
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import MODEL_VERSION, __version__
from .admission import AdmissionDecision, AssetKind, FingerprintIndex, RightsRegistry, admit
from .audio import Audio
from .axes import Axis
from .explain import literal_evidence
from .features import AXIS_FEATURES, EXTRACTOR_VERSIONS, FeatureSet, extract_all
from .language.generator import describe
from .language.lexicon import DENSITY_SOURCES, Evidence
from .model.ranker import AxisModel
from .policy import Policy, load_policy
from .scoring.abstention import AxisStatus, OODDetector, SupportDecision, axis_support, decide
from .scoring.conformal import ConformalCalibrator
from .scoring.reference import ReferenceDistribution


@dataclass
class AxisBundle:
    model: AxisModel
    reference: ReferenceDistribution
    calibrator: ConformalCalibrator
    ood: OODDetector
    mnar_robust: bool = True
    supported_slices: list[str] | None = None  # None = marginal calibration only
    gate_passed: bool = False                  # set only from a locked challenge evaluation


@dataclass
class ModelBundle:
    model_version: str
    reference_version: str
    axes: dict[Axis, AxisBundle]
    feature_reference: dict[str, list[float]] = field(default_factory=dict)  # sorted values per feature
    provenance: dict = field(default_factory=dict)
    research_only: bool = True  # True until every release gate passes on real human data

    def to_dict(self) -> dict:
        meta = {"model_version": self.model_version, "reference_version": self.reference_version,
                "feature_reference": self.feature_reference, "provenance": self.provenance,
                "research_only": self.research_only, "axes": {}}
        for ax, b in self.axes.items():
            meta["axes"][ax.value] = {
                "model": b.model.to_dict(), "reference": b.reference.to_dict(), "calibrator": b.calibrator.to_dict(),
                "ood": b.ood.to_dict(), "mnar_robust": b.mnar_robust, "supported_slices": b.supported_slices,
                "gate_passed": b.gate_passed,
            }
        return meta

    @classmethod
    def from_dict(cls, meta: dict) -> "ModelBundle":
        axes = {}
        for k, d in meta["axes"].items():
            axes[Axis(k)] = AxisBundle(AxisModel.from_dict(d["model"]), ReferenceDistribution.from_dict(d["reference"]),
                                       ConformalCalibrator.from_dict(d["calibrator"]), OODDetector.from_dict(d["ood"]),
                                       d["mnar_robust"], d["supported_slices"], d.get("gate_passed", False))
        return cls(meta["model_version"], meta["reference_version"], axes, meta.get("feature_reference", {}),
                   meta.get("provenance", {}), meta.get("research_only", True))

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        (p / "bundle.json").write_text(json.dumps(self.to_dict()))

    @classmethod
    def load(cls, path: str | Path) -> "ModelBundle":
        return cls.from_dict(json.loads((Path(path) / "bundle.json").read_text()))


def feature_vector(fs: FeatureSet, axis: Axis, names: list[str] | None = None,
                   extra: dict[str, float | None] | None = None) -> np.ndarray:
    """Model inputs in the model's own order. A model trained with extra
    evidence (e.g. stem features) names it; ``extra`` supplies it when it was
    measured (``stems.analyse``). Evidence not measured is NaN, which the
    model treats as missing (never as zero)."""
    names = names or list(AXIS_FEATURES[axis])
    extra = extra or {}

    def value(n: str):
        v = fs.get_value(n)
        return extra.get(n) if v is None else v

    return np.array([np.nan if value(n) is None else value(n) for n in names], float)


def _percentile(sorted_vals: list[float], v: float) -> float:
    a = np.asarray(sorted_vals)
    if a.size == 0:
        return float("nan")
    lo = np.searchsorted(a, v, "left")
    hi = np.searchsorted(a, v, "right")
    return float(100 * (0.5 + lo + 0.5 * (hi - lo)) / (a.size + 1))


def _null_axis(status: AxisStatus, support: str, reasons: list[str]) -> dict:
    return {"score": None, "interval_90": None, "status": status.value, "support": support, "literal_evidence": [],
            "reason_codes": reasons}


def analyze(
    audio: Audio,
    asset_id: str,
    *,
    kind: AssetKind,
    rights: RightsRegistry,
    bundle: ModelBundle | None = None,
    policy: Policy | None = None,
    index: FingerprintIndex | None = None,
    declared_family: str | None = None,
    full_track: bool = True,
    slice_label: str | None = None,
    include_features: bool = False,
    research_estimates: bool = False,
    stem_features: dict[str, float | None] | None = None,
) -> dict:
    policy = policy or load_policy()
    decision: AdmissionDecision = admit(audio, asset_id, kind=kind, rights=rights, policy=policy, index=index,
                                        declared_family=declared_family)
    versions = {
        "package": __version__, "decoder": audio.decoder, "analysis_sr": audio.sr,
        "extractors": {a.value: v for a, v in EXTRACTOR_VERSIONS.items()},
        "policy_sha256": policy.sha256, "python": platform.python_version(),
    }
    base = {
        "asset_id": asset_id,
        "scope": kind.value,
        "model_version": bundle.model_version if bundle else MODEL_VERSION,
        "reference_version": bundle.reference_version if bundle else None,
        "policy_version": policy.version,
        "overall_score": None,
        "versions": versions,
        "admission": decision.to_dict(),
        "research_only": bundle.research_only if bundle else True,
    }
    if not decision.admitted:
        base.update(status="rejected", profile={a.value: _null_axis(AxisStatus.OUT_OF_SCOPE, "asset_not_admitted",
                                                                   decision.reasons) for a in Axis},
                    sensory_language=None)
        return base

    fs = extract_all(audio, full_track=full_track)
    profile: dict[str, dict] = {}
    percentiles: dict[str, float] = {}
    for axis in Axis:
        sup: SupportDecision = axis_support(axis, fs, policy, full_track=full_track, is_stereo=audio.is_stereo)
        ab = bundle.axes.get(axis) if bundle else None
        if ab is None:
            status, reasons = decide(support=sup, ood_score=None, ood_threshold=None, interval=None,
                                     interval_basis="no_model", mnar_robust=True, policy=policy, dependency_ok=False)
            profile[axis.value] = _null_axis(status, sup.support if not sup.supported else "model_unavailable",
                                             reasons + ([] if sup.supported else sup.reasons))
            continue
        x = feature_vector(fs, axis, [sp.name for sp in ab.model.specs], stem_features)
        q = float(ab.model.predict(x[None, :])[0])
        ood = float(ab.ood.score(x[None, :])[0])
        sl = slice_label if ab.supported_slices is not None else None
        interval, basis = ab.calibrator.interval(q, ab.reference, sl)
        if sl is not None and sl not in (ab.supported_slices or []):
            interval, basis = None, "slice_not_supported"
        status, reasons = decide(support=sup, ood_score=ood, ood_threshold=ab.ood.threshold, interval=interval,
                                 interval_basis=basis, mnar_robust=ab.mnar_robust, policy=policy)
        estimate = None
        if research_estimates and sup.supported:
            # Shown only in the rating studio, never as a profile score: the
            # point estimate and range before the abstention rule is applied.
            lo_hi = ab.calibrator.interval(q, ab.reference, None)[0]
            estimate = {"score": float(ab.reference.score(q)[0]),
                        "interval_90": None if lo_hi is None else [float(lo_hi[0]), float(lo_hi[1])],
                        "ood_score": ood, "ood_threshold": float(ab.ood.threshold)}
        if not status.scored:
            profile[axis.value] = _null_axis(status, sup.support, reasons)
            if estimate is not None:
                profile[axis.value]["research_estimate"] = estimate
            continue
        score = float(ab.reference.score(q)[0])
        valid_names = {n for n in AXIS_FEATURES[axis] if fs.get_value(n) is not None} | {
            n for n, v in (stem_features or {}).items() if v is not None}
        profile[axis.value] = {
            "score": int(round(score)),
            "interval_90": [int(math.floor(interval[0])), int(math.ceil(interval[1]))],
            "status": status.value,
            "support": "validated" if ab.gate_passed else "research_only",
            "literal_evidence": literal_evidence(ab.model.feature_contributions(x), valid_names),
            "reason_codes": reasons,
            "interval_basis": basis,
        }
        if estimate is not None:
            profile[axis.value]["research_estimate"] = estimate
        percentiles[axis.value] = score

    n_abstained = sum(1 for v in profile.values() if v["score"] is None)
    if n_abstained > policy.max_abstained_axes:
        status = "profile_not_supported"
        for v in profile.values():
            if v["score"] is not None:
                v.update(score=None, interval_90=None, literal_evidence=[],
                         reason_codes=v["reason_codes"] + ["profile_not_supported"])
        percentiles = {}
    elif n_abstained == 0:
        status = "complete"
    else:
        status = "complete_with_abstentions"

    sensory = None
    if percentiles:
        ev = dict(percentiles)
        for comp, feat in DENSITY_SOURCES.items():
            v = fs.get_value(feat)
            ref = (bundle.feature_reference if bundle else {}).get(feat)
            if v is not None and ref:
                ev[comp] = _percentile(ref, v)
        sensory = describe(Evidence(ev)).to_api()
    base.update(status=status, profile=profile, sensory_language=sensory)
    base["stems_used"] = bool(stem_features)
    if include_features:
        base["features"] = fs.to_dict()
        if stem_features:
            base["stem_features"] = dict(stem_features)
    return base
