"""Quantitative release gates (spec §12) and kill conditions (spec §19).

Gates consume already-computed evidence (family-level bounds, coverage
reports, equivalence results) and return an auditable pass/fail list. No gate
is evaluated on data that influenced the model; the caller is responsible for
passing challenge-corpus evidence only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class GateResult:
    gate: str
    passed: bool
    observed: Any
    threshold: Any
    note: str = ""


@dataclass
class GateReport:
    axis: str
    results: list[GateResult] = field(default_factory=list)

    def add(self, gate: str, passed: bool, observed, threshold, note: str = "") -> None:
        self.results.append(GateResult(gate, bool(passed), observed, threshold, note))

    @property
    def passed(self) -> bool:
        return bool(self.results) and all(r.passed for r in self.results)

    def failures(self) -> list[GateResult]:
        return [r for r in self.results if not r.passed]

    def to_dict(self) -> dict:
        return {"axis": self.axis, "passed": self.passed,
                "results": [r.__dict__ for r in self.results]}


def evaluate_axis(axis: str, ev: dict, policy) -> GateReport:
    """``ev`` keys (all optional; a missing key is a failed gate, never a pass):

    construct:  split_half_rank_lb, repeat_agreement_lb, slice_split_half_lb{slice: lb}, ppc_ok, discriminant_ok
    ranking:    accuracy_margin_lb, ceiling_fraction_lb, slice_ceiling_fraction_lb{slice: lb}, recoverable,
                logloss_improves, brier_improves, preregistered_exclusions_only
    calibration: coverage, slice_coverage{slice: cov}, normal_width_share, selective_error_reduction,
                 selective_monotone
    ood:        unsupported_rejection_rate, silent_complete_on_unsupported (count)
    """
    g = policy.gates
    rep = GateReport(axis)

    def need(key, cmp, thr, gate, note=""):
        v = ev.get(key)
        rep.add(gate, v is not None and cmp(v, thr), v, thr, note if v is not None else "missing_evidence")

    ge = lambda a, b: a >= b  # noqa: E731
    c = g["construct"]
    need("split_half_rank_lb", ge, c["split_half_rank_lb"], "construct.split_half_rank")
    need("repeat_agreement_lb", ge, c["repeat_agreement_lb"], "construct.repeat_agreement")
    for s, v in (ev.get("slice_split_half_lb") or {}).items():
        rep.add(f"construct.slice_split_half[{s}]", v >= c["slice_split_half_lb"], v, c["slice_split_half_lb"])
    need("ppc_ok", lambda a, b: a is True, True, "construct.posterior_predictive")
    need("discriminant_ok", lambda a, b: a is True, True, "construct.distinct_from_quality_familiarity_proxies")

    r = g["ranking"]
    need("accuracy_margin_lb", ge, r["accuracy_margin_over_baseline_lb"], "ranking.accuracy_over_baseline")
    need("recoverable", lambda a, b: a is True, True, "ranking.H_minus_B_reliably_positive")
    need("ceiling_fraction_lb", ge, r["ceiling_fraction_lb"], "ranking.ceiling_fraction")
    for s, v in (ev.get("slice_ceiling_fraction_lb") or {}).items():
        rep.add(f"ranking.slice_ceiling_fraction[{s}]", v >= r["slice_ceiling_fraction_lb"], v,
                r["slice_ceiling_fraction_lb"])
    need("logloss_improves", lambda a, b: a is True, True, "ranking.logloss_beats_baseline")
    need("brier_improves", lambda a, b: a is True, True, "ranking.brier_beats_baseline")
    need("preregistered_exclusions_only", lambda a, b: a is True, True, "ranking.no_post_hoc_exclusions")

    k = g["calibration"]
    need("coverage", lambda a, b: b[0] <= a <= b[1], (k["coverage_low"], k["coverage_high"]), "calibration.coverage_90")
    nominal = 1 - policy.interval["alpha"]
    for s, v in (ev.get("slice_coverage") or {}).items():
        rep.add(f"calibration.slice_coverage[{s}]", v >= nominal - k["max_slice_undercoverage"], v,
                nominal - k["max_slice_undercoverage"])
    need("normal_width_share", ge, k["normal_width_share"], "calibration.normal_width_share")
    need("selective_error_reduction", ge, k["selective_error_reduction"], "calibration.selective_error_reduction")
    need("selective_monotone", lambda a, b: a is True, True, "calibration.error_monotone_in_abstention")

    o = g["ood"]
    need("unsupported_rejection_rate", ge, o["unsupported_rejection_rate"], "ood.unsupported_rejection")
    need("silent_complete_on_unsupported", lambda a, b: a == 0, 0, "ood.never_silently_complete")
    return rep


KILL_CONDITIONS = (
    "pairwise graphs disconnected or unstable",
    "rater heterogeneity invalidates a one-dimensional axis",
    "cannot-judge selection materially changes ranks",
    "audio models do not beat simple proxies",
    "randomised held-out performance weaker than actively sampled performance",
    "conformal coverage fails or supported slices are under-calibrated",
    "equivalence tests fail for codec, gain, metadata, tempo, or transpose invariances",
    "noise, loudness, BPM, genre, or source count remains a shortcut",
    "reference weighting produces inadequate effective sample size or unstable percentiles",
    "required model/data/audio rights are unavailable",
    "product requirements demand one universal score or use for artist ranking, compensation, or eligibility",
)


def joint_release_decision(axis_reports: list[GateReport], *, min_axes_for_alpha: int = 5,
                           required_for_launch: int = 7) -> dict:
    passed = [r.axis for r in axis_reports if r.passed]
    return {
        "axes_passed": passed,
        "alpha_continue": len(passed) >= min_axes_for_alpha,
        "seven_axis_launch": len(passed) >= required_for_launch,
        "overall_score": None,  # spec §13: no overall score in v1
    }
