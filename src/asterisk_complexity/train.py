"""Training, calibration and locked evaluation for one release (spec §7–12).

Data discipline (spec §7.2):

* the axis model sees **only** train–train judgements;
* the simple baseline and the latent affine recalibration use **validation**
  items only;
* conformal radii use **calibration** items only, with human targets from a
  latent fit that excludes every challenge judgement;
* release metrics and gates use the **challenge** corpus only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

from .axes import Axis
from .comparisons.cannot_judge import mnar_sensitivity
from .comparisons.davidson import Comparisons, fit_davidson, posterior_predictive_check
from .comparisons.graph import analyse
from .evaluation.ceiling import ceiling_fraction, panel_splits, repeat_agreement
from .evaluation.gates import evaluate_axis
from .evaluation.metrics import (brier, davidson_probs, is_monotone_decreasing_with_abstention, pairwise_accuracy,
                                 rank_correlations, selective_risk_curve, three_outcome_nll)
from .features import AXIS_FEATURES
from .model.ranker import best_single_feature, fit_axis_model, recalibrate_affine
from .model.splits import Corpus
from .policy import Policy, load_policy
from .profile import AxisBundle, ModelBundle
from .scoring.abstention import OODDetector
from .scoring.conformal import ConformalCalibrator, nonconformity
from .scoring.reference import ReferenceDistribution, effective_sample_size, resampling_stability


@dataclass
class AxisData:
    X: np.ndarray               # (n_items, n_features) NaN = invalid
    comps: Comparisons          # indices into items
    n_raters: int
    feature_names: list[str] | None = None


@dataclass
class TrainingCorpus:
    item_ids: list[str]
    families: np.ndarray        # recording-family id per item
    corpus: np.ndarray          # Corpus value per item
    axes: dict[Axis, AxisData]
    slices: np.ndarray | None = None          # prespecified musical-condition slice per item
    reference_weights: np.ndarray | None = None
    reference_mask: np.ndarray | None = None  # items forming the frozen reference corpus

    @property
    def n(self) -> int:
        return len(self.item_ids)


def _within(c: Comparisons, mask: np.ndarray) -> np.ndarray:
    return mask[c.i] & mask[c.j]


def _reindex(c: Comparisons, mask: np.ndarray) -> tuple[Comparisons, np.ndarray]:
    keep = _within(c, mask)
    idx = np.where(mask)[0]
    remap = -np.ones(len(mask), int)
    remap[idx] = np.arange(len(idx))
    s = c.subset(keep)
    s.i, s.j = remap[s.i], remap[s.j]
    return s, idx


@dataclass
class AxisReport:
    axis: str
    graph: dict = field(default_factory=dict)
    human: dict = field(default_factory=dict)
    challenge: dict = field(default_factory=dict)
    calibration: dict = field(default_factory=dict)
    reference: dict = field(default_factory=dict)
    mnar: dict = field(default_factory=dict)
    gates: dict = field(default_factory=dict)


def train_axis(axis: Axis, tc: TrainingCorpus, policy: Policy, *, seed: int = 0, n_boot: int = 300,
               ceiling_splits: int = 10) -> tuple[AxisBundle, AxisReport]:
    ad = tc.axes[axis]
    names = ad.feature_names or list(AXIS_FEATURES[axis])
    X, comps, R = ad.X, ad.comps, ad.n_raters
    corpus = np.asarray(tc.corpus)
    m_train, m_val = corpus == Corpus.TRAIN.value, corpus == Corpus.VALIDATION.value
    m_cal, m_chal = corpus == Corpus.CALIBRATION.value, corpus == Corpus.CHALLENGE.value
    rep = AxisReport(axis.value)
    g = analyse(comps.i, comps.j, tc.n, clusters=tc.slices)
    rep.graph = {"connected": g.connected, "components": g.n_components, "lambda2": g.algebraic_connectivity,
                 "max_effective_resistance": g.max_effective_resistance}

    # human latent targets
    no_chal = ~(m_chal[comps.i] | m_chal[comps.j])
    fit_eval = fit_davidson(comps.subset(no_chal), tc.n, R, laplace=True)
    fit_all = fit_davidson(comps, tc.n, R, laplace=False)
    ppc = posterior_predictive_check(fit_eval, comps.subset(no_chal), n_sim=100, seed=seed)
    rep.human = {"diagnostics": fit_eval.diagnostics, "ppc": ppc,
                 "repeat_agreement": repeat_agreement(comps)}

    # model on train-train judgements only
    c_tr, idx_tr = _reindex(comps, m_train)
    model = fit_axis_model(axis.value, X[idx_tr], names, c_tr)
    recalibrate_affine(model, X[m_val], fit_eval.theta[m_val])
    c_val, idx_val = _reindex(comps, m_val)
    baseline = best_single_feature(X[idx_val], names, c_val)
    ood = OODDetector.fit(X[m_train], X[m_val])

    # frozen reference distribution
    ref_mask = tc.reference_mask if tc.reference_mask is not None else (m_train | m_val)
    w = None if tc.reference_weights is None else tc.reference_weights[ref_mask]
    ref = ReferenceDistribution.build(axis.value, "ref", model.predict(X[ref_mask]), w,
                                      cap_multiple=policy.reference["weight_cap_multiple_of_mean"])
    stab = resampling_stability(ref, model.predict(X[m_cal | m_chal]), n_boot=100, seed=seed)
    rep.reference = {"n": ref.n, "n_eff": ref.n_eff, **{k: v for k, v in stab.items() if k != "n_eff"},
                     "n_eff_ok": ref.n_eff >= policy.reference["min_effective_sample_size"],
                     "stable": stab["median_abs_shift"] <= policy.reference["resample_median_shift_max"]
                     and stab["p95_abs_shift"] <= policy.reference["resample_p95_shift_max"]}

    # conformal calibration on calibration items (posterior draws of θ)
    alpha = policy.interval["alpha"]
    draws = fit_eval.posterior_draws(200, seed=seed)[:, m_cal]
    q_cal = model.predict(X[m_cal])
    scores = nonconformity(q_cal, theta_draws=draws, alpha_target=alpha, seed=seed)
    cal = ConformalCalibrator.fit(scores, tc.families[m_cal], alpha,
                                  slices=None if tc.slices is None else tc.slices[m_cal],
                                  min_group=policy.interval["mondrian_min_group_size"], seed=seed)
    rep.calibration = cal.to_dict()

    # MNAR sensitivity (on judgements available before the challenge)
    sens, robust = mnar_sensitivity(comps.subset(no_chal), tc.n, fit_eval, n_imputations=2, seed=seed)
    rep.mnar = {"robust": robust, "scenarios": [s.__dict__ for s in sens]}

    # ---------------- locked challenge evaluation ----------------
    c_ch = comps.subset(_within(comps, m_chal)).usable()
    q_all = model.predict(X)
    qb_all = baseline.predict(X)
    P_m = davidson_probs(q_all, c_ch, model.beta0, model.log_nu)
    # baseline gets its own tie/order parameters scaled on validation
    scale_b = _fit_scale(qb_all, c_val, idx_val)
    P_b = davidson_probs(scale_b * qb_all, c_ch, 0.0, np.log(0.5))
    y = c_ch.outcome
    radius = cal.marginal_q
    lo, hi = ref.score(q_all - radius), ref.score(q_all + radius)
    width = hi - lo
    theta_ch = fit_all.theta
    cover = np.abs(q_all[m_chal] - theta_ch[m_chal]) <= radius
    slice_cov = {}
    if tc.slices is not None:
        for s in np.unique(tc.slices[m_chal]):
            mm = m_chal & (tc.slices == s)
            r_s, _ = cal.radius(str(s))
            if np.isfinite(r_s):
                slice_cov[str(s)] = float(np.mean(np.abs(q_all[mm] - theta_ch[mm]) <= r_s))
    err = (np.argmax(P_m, axis=1) != y).astype(float)
    conf = -np.maximum(width[c_ch.i], width[c_ch.j]) - 0.1 * np.maximum(ood.score(X)[c_ch.i], ood.score(X)[c_ch.j])
    curve = selective_risk_curve(err, conf)
    full_risk = curve[-1]["risk"]
    accepted = conf >= np.quantile(conf, 0.5)
    sel_red = 1 - (err[accepted].mean() / full_risk) if full_risk > 0 else 0.0

    splits = panel_splits(c_ch, tc.n, R, n_splits=ceiling_splits, seed=seed) if len(c_ch) > 50 else []
    ceil = ceiling_fraction(c_ch, q_all, qb_all, splits, tc.families, n_boot=n_boot, seed=seed) if splits else {}
    rep.challenge = {
        "n_items": int(m_chal.sum()), "n_judgements": int(len(c_ch)),
        "nll_model": three_outcome_nll(P_m, y), "nll_baseline": three_outcome_nll(P_b, y),
        "brier_model": brier(P_m, y), "brier_baseline": brier(P_b, y),
        "accuracy_model": pairwise_accuracy(P_m, y), "accuracy_baseline": pairwise_accuracy(P_b, y),
        "baseline_feature": baseline.name,
        "rank_vs_human": rank_correlations(q_all[m_chal], theta_ch[m_chal]),
        "coverage_90": float(np.mean(cover)), "slice_coverage": slice_cov,
        "normal_width_share": float(np.mean(width[m_chal] <= policy.interval["normal_max_width"])),
        "median_width_points": float(np.median(width[m_chal])),
        "selective_risk": curve, "selective_error_reduction": float(sel_red),
        "ceiling": {k: v for k, v in ceil.items()},
    }
    ev = {
        "split_half_rank_lb": ceil.get("split_half_rank_corr_lower95"),
        "repeat_agreement_lb": rep.human["repeat_agreement"] if np.isfinite(rep.human["repeat_agreement"]) else None,
        "ppc_ok": all(v["p_value"] > 0.01 for v in ppc.values()),
        "discriminant_ok": None,  # requires the discriminant-validity study (quality/familiarity/proxies)
        "accuracy_margin_lb": ceil.get("accuracy_margin_lower95"),
        "recoverable": ceil.get("recoverable"),
        "ceiling_fraction_lb": ceil.get("ceiling_fraction_lower95") if ceil.get("recoverable") else None,
        "logloss_improves": rep.challenge["nll_model"] < rep.challenge["nll_baseline"],
        "brier_improves": rep.challenge["brier_model"] < rep.challenge["brier_baseline"],
        "preregistered_exclusions_only": True,
        "coverage": rep.challenge["coverage_90"], "slice_coverage": slice_cov,
        "normal_width_share": rep.challenge["normal_width_share"],
        "selective_error_reduction": rep.challenge["selective_error_reduction"],
        "selective_monotone": is_monotone_decreasing_with_abstention(curve),
        "unsupported_rejection_rate": None,  # requires the unsupported-asset challenge set
        "silent_complete_on_unsupported": None,
    }
    gate = evaluate_axis(axis.value, ev, policy)
    rep.gates = gate.to_dict()
    supported_slices = sorted(cal.slice_q) if tc.slices is not None and cal.slice_q else None
    bundle = AxisBundle(model, ref, cal, ood, mnar_robust=robust, supported_slices=supported_slices,
                        gate_passed=gate.passed)
    return bundle, rep


def _fit_scale(q: np.ndarray, c_val: Comparisons, idx_val: np.ndarray) -> float:
    """Scale a baseline feature to the latent scale by 1-D likelihood search on
    validation judgements, so its log loss is a fair comparison."""
    qv = q[idx_val]
    sd = np.std(qv) or 1.0
    best, best_nll = 1.0, np.inf
    cu = c_val.usable()
    for s in np.geomspace(0.05, 20, 60) / sd:
        nll = three_outcome_nll(davidson_probs(s * qv, cu, 0.0, np.log(0.5)), cu.outcome)
        if nll < best_nll:
            best, best_nll = s, nll
    return float(best)


def train_release(tc: TrainingCorpus, policy: Policy | None = None, *, model_version: str = "complexity-4.0.0",
                  reference_version: str = "global-1.0", seed: int = 0, **kw) -> tuple[ModelBundle, dict]:
    policy = policy or load_policy()
    axes, reports = {}, {}
    for axis in tc.axes:
        b, r = train_axis(axis, tc, policy, seed=seed, **kw)
        axes[axis] = b
        reports[axis.value] = r.__dict__
    # feature reference for density percentiles in the language layer
    feat_ref: dict[str, list[float]] = {}
    ref_mask = tc.reference_mask if tc.reference_mask is not None else np.isin(tc.corpus, [Corpus.TRAIN.value, Corpus.VALIDATION.value])
    for axis, ad in tc.axes.items():
        names = ad.feature_names or list(AXIS_FEATURES[axis])
        for k, nm in enumerate(names):
            v = ad.X[ref_mask, k]
            feat_ref[nm] = sorted(v[np.isfinite(v)].tolist())
    all_pass = all(r["gates"]["passed"] for r in reports.values())
    bundle = ModelBundle(model_version, reference_version, axes, feat_ref,
                         provenance={"seed": seed, "policy_sha256": policy.sha256, "n_items": tc.n},
                         research_only=not (all_pass and len(axes) == 7))
    from .evaluation.gates import GateReport, joint_release_decision

    decision = joint_release_decision([_gr(r) for r in reports.values()])
    return bundle, {"axes": reports, "release": decision}


def _gr(r: dict):
    from .evaluation.gates import GateReport, GateResult

    g = GateReport(r["gates"]["axis"])
    g.results = [GateResult(**x) for x in r["gates"]["results"]]
    return g
