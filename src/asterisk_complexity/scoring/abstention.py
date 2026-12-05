"""Axis support, out-of-distribution scoring and the abstention rule
(spec §3.2, §9.3).

Return no axis score when any is true:
- required evidence invalid;
- axis-specific OOD score exceeds its locked threshold;
- 90% public interval width exceeds 30 points;
- conformal slice coverage failed / slice uncalibrated;
- MNAR sensitivity could reverse conclusions for the slice;
- input violates asset/axis scope;
- a required model or rights dependency is unavailable.

Intervals 19–30 points wide are shown only as ``lower_confidence``.

OOD: Mahalanobis distance of the (imputed, standardised) valid feature vector
under a Ledoit–Wolf shrinkage covariance (Ledoit & Wolf, J. Multivariate
Analysis 88(2), 2004) estimated on the training corpus; the threshold is the
locked 99th percentile on the validation corpus.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from ..axes import Axis
from ..features import AXIS_FEATURES
from ..features.record import FeatureSet


class AxisStatus(str, Enum):
    COMPLETE = "complete"
    LOWER_CONFIDENCE = "lower_confidence"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    OUT_OF_DISTRIBUTION = "out_of_distribution"
    INTERVAL_TOO_WIDE = "interval_too_wide"
    SLICE_UNCALIBRATED = "slice_uncalibrated"
    MNAR_SENSITIVE = "mnar_sensitive"
    OUT_OF_SCOPE = "out_of_scope"
    DEPENDENCY_UNAVAILABLE = "dependency_unavailable"

    @property
    def scored(self) -> bool:
        return self in (AxisStatus.COMPLETE, AxisStatus.LOWER_CONFIDENCE)


@dataclass
class SupportDecision:
    supported: bool
    support: str                 # e.g. "validated", "tuning_unsupported"
    reasons: list[str] = field(default_factory=list)


def axis_support(axis: Axis, fs: FeatureSet, policy, *, full_track: bool = True, is_stereo: bool = True) -> SupportDecision:
    cfg = policy.axis_support[axis.value]
    reasons: list[str] = []
    if cfg.get("full_track_only") and not full_track:
        return SupportDecision(False, "requires_full_track", ["not_full_track"])
    for req in cfg["required"]:
        r = fs.records.get(req)
        if r is None or not r.validity:
            reasons.append(f"required_invalid:{req}")
            if r is not None:
                reasons.extend(r.reason_codes)
    vf = fs.valid_fraction(AXIS_FEATURES[axis])
    if vf < cfg["min_valid_fraction"]:
        reasons.append(f"valid_fraction_{vf:.2f}_below_{cfg['min_valid_fraction']}")
    if axis is Axis.HARMONY_TONALITY:
        pf = fs.get_value("pitched_energy_fraction")
        if pf is None or pf < cfg["min_pitched_fraction"]:
            reasons.append("insufficient_pitched_content")
        td = fs.get_value("tuning_deviation_cents")
        if td is None or td > cfg["max_tuning_deviation_cents"]:
            reasons.append("tuning_unsupported")
    if axis is Axis.MELODY_VOICE_LEADING:
        cov = fs.get_value("stable_pitch_coverage")
        if cov is None or cov < cfg["min_stable_pitch_coverage"]:
            reasons.append("unstable_salient_pitch")
    if reasons:
        label = next((r for r in reasons if r in ("tuning_unsupported", "insufficient_pitched_content",
                                                    "unstable_salient_pitch")), "insufficient_evidence")
        return SupportDecision(False, label, reasons)
    return SupportDecision(True, "validated", [])


@dataclass
class OODDetector:
    mean: np.ndarray
    precision: np.ndarray
    threshold: float
    medians: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, X_train: np.ndarray, X_val: np.ndarray, quantile: float = 0.99) -> "OODDetector":
        from sklearn.covariance import LedoitWolf

        all_nan = np.all(np.isnan(X_train), axis=0)
        med = np.zeros(X_train.shape[1])
        if (~all_nan).any():
            med[~all_nan] = np.nanmedian(X_train[:, ~all_nan], axis=0)
        Xi = np.where(np.isnan(X_train), med, X_train)
        sc = np.nanstd(Xi, axis=0)
        sc = np.where(sc > 0, sc, 1.0)
        Z = (Xi - med) / sc
        lw = LedoitWolf().fit(Z)
        det = cls(lw.location_, np.linalg.pinv(lw.covariance_), np.inf, med, sc)
        det.threshold = float(np.quantile(det.score(X_val), quantile))
        return det

    def score(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, float))
        Z = (np.where(np.isnan(X), self.medians, X) - self.medians) / self.scale
        D = Z - self.mean
        return np.sqrt(np.einsum("ij,jk,ik->i", D, self.precision, D))

    def to_dict(self) -> dict:
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, d: dict) -> "OODDetector":
        return cls(np.asarray(d["mean"]), np.asarray(d["precision"]), d["threshold"], np.asarray(d["medians"]),
                   np.asarray(d["scale"]))


def decide(*, support: SupportDecision, ood_score: float | None, ood_threshold: float | None,
           interval: tuple[float, float] | None, interval_basis: str, mnar_robust: bool, policy,
           dependency_ok: bool = True) -> tuple[AxisStatus, list[str]]:
    """Apply the abstention rule in a fixed order; the first failing gate wins."""
    if not dependency_ok:
        return AxisStatus.DEPENDENCY_UNAVAILABLE, ["model_or_rights_dependency_unavailable"]
    if not support.supported:
        st = AxisStatus.OUT_OF_SCOPE if support.support == "requires_full_track" else AxisStatus.INSUFFICIENT_EVIDENCE
        return st, support.reasons
    if ood_score is not None and ood_threshold is not None and ood_score > ood_threshold:
        return AxisStatus.OUT_OF_DISTRIBUTION, [f"ood_{ood_score:.2f}_gt_{ood_threshold:.2f}"]
    if not mnar_robust:
        return AxisStatus.MNAR_SENSITIVE, ["missing_not_at_random_sensitivity_failed"]
    if interval is None:
        return AxisStatus.SLICE_UNCALIBRATED, [interval_basis]
    width = interval[1] - interval[0]
    p = policy.interval
    if width > p["lower_confidence_max_width"]:
        return AxisStatus.INTERVAL_TOO_WIDE, [f"width_{width:.1f}_gt_{p['lower_confidence_max_width']}"]
    if width > p["normal_max_width"]:
        return AxisStatus.LOWER_CONFIDENCE, [f"width_{width:.1f}"]
    return AxisStatus.COMPLETE, []
