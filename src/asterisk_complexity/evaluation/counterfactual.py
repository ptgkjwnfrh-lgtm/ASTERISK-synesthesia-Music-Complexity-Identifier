"""Counterfactual proof obligations (spec §11).

Runs invariance transforms and designed sensitivity manipulations, computes
paired score changes Δ_{i,a,T} = S_a(T(x_i)) − S_a(x_i) per axis, and applies
TOST equivalence (invariance) or one-sided sensitivity tests, with Holm
correction across the whole confirmatory family.

``score_fn`` maps (audio array (channels, samples), sr) to {axis: score or
None}. A None on either side is recorded as an abstention change, never as a
zero change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .hypothesis import holm, sensitivity_test, tost_equivalence

ScoreFn = Callable[[np.ndarray, int], dict[str, float | None]]


@dataclass
class CounterfactualRun:
    transform: str
    kind: str                      # "invariance" or "sensitivity"
    deltas: dict[str, list[float]] = field(default_factory=dict)
    families: list[str] = field(default_factory=list)
    abstention_flips: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def run_invariance(sources: list[tuple[str, np.ndarray, int]], transforms: dict[str, Callable], score_fn: ScoreFn
                   ) -> list[CounterfactualRun]:
    out = []
    base = {fid: score_fn(x, sr) for fid, x, sr in sources}
    for name, T in transforms.items():
        run = CounterfactualRun(name, "invariance")
        for fid, x, sr in sources:
            try:
                s1 = score_fn(T(x, sr), sr)
            except Exception as e:  # e.g. codec unavailable: report, never pass silently
                run.errors.append(f"{fid}:{type(e).__name__}:{e}")
                continue
            run.families.append(fid)
            for ax, v0 in base[fid].items():
                v1 = s1.get(ax)
                if v0 is None or v1 is None:
                    if (v0 is None) != (v1 is None):
                        run.abstention_flips[ax] = run.abstention_flips.get(ax, 0) + 1
                    continue
                run.deltas.setdefault(ax, []).append(float(v1 - v0))
        out.append(run)
    return out


def run_sensitivity(pairs: list[tuple[str, np.ndarray, np.ndarray, int]], name: str, target_axis: str,
                    score_fn: ScoreFn) -> CounterfactualRun:
    """``pairs``: (family_id, original audio, manipulated audio, sr)."""
    run = CounterfactualRun(f"{name}->{target_axis}", "sensitivity")
    for fid, x0, x1, sr in pairs:
        s0, s1 = score_fn(x0, sr), score_fn(x1, sr)
        run.families.append(fid)
        for ax in s0:
            if s0[ax] is None or s1.get(ax) is None:
                if (s0[ax] is None) != (s1.get(ax) is None):
                    run.abstention_flips[ax] = run.abstention_flips.get(ax, 0) + 1
                continue
            run.deltas.setdefault(ax, []).append(float(s1[ax] - s0[ax]))
    return run


def evaluate_runs(runs: list[CounterfactualRun], policy, *, directions: dict[str, int] | None = None,
                  non_target_equivalence: bool = True) -> dict:
    """Builds one confirmatory family over every (run, axis) hypothesis and
    applies Holm. Sensitivity runs test the target axis for movement and the
    remaining axes for equivalence."""
    eq = policy.equivalence
    sens = policy.sensitivity
    pvals, details = {}, {}
    for run in runs:
        target = run.transform.split("->")[1] if run.kind == "sensitivity" else None
        for ax, d in run.deltas.items():
            d = np.asarray(d)
            if len(d) < 3:
                details[f"{run.transform}|{ax}"] = {"skipped": "fewer_than_3_families"}
                continue
            key = f"{run.transform}|{ax}"
            if run.kind == "sensitivity" and ax == target:
                r = sensitivity_test(d, direction=(directions or {}).get(run.transform, +1),
                                     min_fraction=sens["min_fraction_in_direction"],
                                     min_median=sens["min_median_movement"])
                pvals[key] = r.p_one_sided
                details[key] = {"test": "sensitivity", **r.__dict__}
            elif run.kind == "invariance" or non_target_equivalence:
                r = tost_equivalence(d, eq["mean_change_margin"], median_max=eq["median_change_max"],
                                     p95_max=eq["p95_abs_change_max"])
                pvals[key] = r.p_tost
                details[key] = {"test": "tost", **r.__dict__}
        for ax, n in run.abstention_flips.items():
            details.setdefault(f"{run.transform}|{ax}", {})["abstention_flips"] = n
    adj = holm(pvals, policy.family_wise_alpha)
    for k, v in adj.items():
        details[k].update(p_holm=v["p_holm"], reject_h0=v["reject"])
        t = details[k]
        if t["test"] == "tost":
            t["passes"] = bool(v["reject"] and t["median_change"] <= eq["median_change_max"]
                               and t["p95_abs_change"] <= eq["p95_abs_change_max"])
        else:
            t["passes"] = bool(v["reject"] and t["fraction_in_direction"] >= sens["min_fraction_in_direction"]
                               and t["median_movement"] >= sens["min_median_movement"])
    errors = {r.transform: r.errors for r in runs if r.errors}
    return {"hypotheses": details, "n_hypotheses": len(pvals), "not_run": errors,
            "all_pass": bool(pvals) and all(d.get("passes", False) for d in details.values() if "test" in d)
            and not errors}


def feature_level_deltas(sources: list[tuple[str, np.ndarray, int]], transforms: dict[str, Callable],
                         feature_fn: Callable[[np.ndarray, int], dict[str, float | None]]) -> dict:
    """Engineering pre-check before any model exists: relative change of every
    feature under each invariance transform (median |Δ|/scale across sources)."""
    out = {}
    base = {fid: feature_fn(x, sr) for fid, x, sr in sources}
    for name, T in transforms.items():
        rel: dict[str, list[float]] = {}
        for fid, x, sr in sources:
            try:
                f1 = feature_fn(T(x, sr), sr)
            except Exception as e:
                out.setdefault("_errors", {}).setdefault(name, []).append(str(e))
                break
            for k, v0 in base[fid].items():
                v1 = f1.get(k)
                if v0 is None or v1 is None:
                    rel.setdefault(k, []).append(np.nan if (v0 is None) == (v1 is None) else np.inf)
                else:
                    rel.setdefault(k, []).append(abs(v1 - v0) / max(abs(v0), 1e-6))
        out[name] = {k: float(np.nanmedian(v)) if np.any(np.isfinite(v)) else float("nan") for k, v in rel.items()}
    return out
