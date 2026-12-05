import math

import numpy as np
import pytest
from scipy.stats import spearmanr

from asterisk_complexity.comparisons.davidson import Comparisons, Outcome, fit_davidson
from asterisk_complexity.comparisons.graph import analyse, backbone
from asterisk_complexity.comparisons.simulate import Design, PilotEstimates, simulate
from asterisk_complexity.evaluation.hypothesis import holm, sensitivity_test, tost_equivalence
from asterisk_complexity.evaluation.metrics import pairwise_accuracy, selective_risk_curve
from asterisk_complexity.model.splits import Corpus, Relation, assert_no_leakage, assign_corpora, recording_families
from asterisk_complexity.scoring.conformal import ConformalCalibrator, conformal_quantile
from asterisk_complexity.scoring.reference import (ReferenceDistribution, cap_weights, effective_sample_size,
                                                   normalise_weights)


# ---------------------------------------------------------------- Davidson
@pytest.fixture(scope="module")
def sim():
    d = Design(80, 12, 2, 20)
    comps, theta, _ = simulate(d, PilotEstimates(), seed=3)
    fit = fit_davidson(comps, 80, 20)
    return comps, theta, fit


def test_davidson_recovers_ranking(sim):
    _, theta, fit = sim
    assert fit.converged
    assert spearmanr(fit.theta, theta).statistic > 0.8


def test_identifiability_constraints_hold_exactly(sim):
    _, _, fit = sim
    assert abs(np.sum(fit.item_weights * fit.theta)) < 1e-9
    assert abs(np.exp(np.mean(fit.log_lambda)) - 1) < 1e-9
    assert abs(np.sum(fit.b - fit.beta0)) < 1e-9


def test_cannot_judge_is_not_a_tie(sim):
    comps, _, fit = sim
    assert fit.diagnostics["n_usable"] == int(np.sum(comps.outcome != Outcome.CANNOT_JUDGE))


def test_laplace_intervals_roughly_calibrated(sim):
    _, theta, fit = sim
    se = fit.theta_se()
    cover = np.mean(np.abs(fit.theta - (theta - theta.mean())) <= 1.645 * se)
    assert 0.75 <= cover <= 1.0


def test_probabilities_sum_to_one(sim):
    comps, _, fit = sim
    P = fit.predict_proba(comps.usable())
    assert np.allclose(P.sum(axis=1), 1)


def test_self_comparison_rejected():
    with pytest.raises(ValueError):
        Comparisons(np.array([0]), np.array([0]), np.array([0]), np.array([0]), np.array([True]))


# ---------------------------------------------------------------- graph
def test_backbone_is_connected_with_bridges():
    clusters = np.repeat(np.arange(4), 25)
    plan = backbone(100, clusters, degree=6, anchors=np.array([0, 50]), seed=1)
    rep = analyse(plan.i, plan.j, 100, clusters)
    assert rep.connected and rep.algebraic_connectivity > 0
    assert rep.cluster_bridges
    assert {"repeat", "reversed", "anchor", "bridge", "within"} <= set(plan.kind)


def test_disconnected_graph_detected():
    rep = analyse(np.array([0, 2]), np.array([1, 3]), 4)
    assert not rep.connected and rep.n_components == 2 and math.isinf(rep.max_effective_resistance)


# ---------------------------------------------------------------- reference score
def test_reference_score_bounds_and_midpoints():
    ref = ReferenceDistribution.build("a", "v", np.arange(99.0))
    s = ref.score(np.array([-1e9, 1e9, 49.0]))
    assert 0 < s[0] < 1 and 99 < s[1] < 100
    assert s[2] == pytest.approx(50.0)


def test_reference_score_weight_scale_invariant():
    q = np.random.default_rng(0).normal(size=200)
    w = np.random.default_rng(1).uniform(0.5, 2, 200)
    a = ReferenceDistribution.build("a", "v", q, w).score(np.array([0.1, 1.0]))
    b = ReferenceDistribution.build("a", "v", q, 37 * w).score(np.array([0.1, 1.0]))
    assert np.allclose(a, b)


def test_weight_cap_and_kish_neff():
    w = cap_weights(np.r_[np.ones(99), 1000.0], cap_multiple=5)
    assert w.max() <= 5 + 1e-9 and np.isclose(w.sum(), 100)
    assert effective_sample_size(normalise_weights(np.ones(50))) == pytest.approx(50)


# ---------------------------------------------------------------- conformal
def test_conformal_order_statistic():
    s = np.arange(1, 20, dtype=float)  # n = 19 → k = ceil(20*0.9) = 18
    assert conformal_quantile(s, 0.10) == 18.0
    assert math.isinf(conformal_quantile(np.arange(5.0), 0.10))  # k = 6 > n


def test_conformal_marginal_coverage_simulation():
    rng = np.random.default_rng(0)
    covers = []
    for rep in range(200):
        cal = np.abs(rng.normal(size=99))
        q = conformal_quantile(cal, 0.1)
        covers.append(abs(rng.normal()) <= q)
    assert 0.85 <= np.mean(covers) <= 0.95


def test_mondrian_slices_without_evidence_are_uncalibrated():
    rng = np.random.default_rng(0)
    scores = np.abs(rng.normal(size=100))
    fams = np.arange(100)
    slices = np.array(["big"] * 90 + ["small"] * 10)
    cal = ConformalCalibrator.fit(scores, fams, 0.1, slices=slices, min_group=30)
    assert "big" in cal.slice_q and "small" not in cal.slice_q
    r, basis = cal.radius("small")
    assert math.isinf(r) and basis == "slice_uncalibrated"


# ---------------------------------------------------------------- hypothesis tests
def test_holm_step_down():
    out = holm({"a": 0.001, "b": 0.02, "c": 0.04}, 0.05)
    assert all(out[k]["reject"] for k in "abc")  # .001≤.05/3, .02≤.05/2, .04≤.05
    assert out["a"]["p_holm"] == pytest.approx(0.003)
    assert out["b"]["p_holm"] == pytest.approx(0.04)
    assert out["c"]["p_holm"] == pytest.approx(0.04)


def test_holm_stops_after_first_failure():
    out = holm({"a": 0.04, "b": 0.045}, 0.05)
    assert not out["a"]["reject"] and not out["b"]["reject"]


def test_tost_equivalence_and_non_equivalence():
    rng = np.random.default_rng(0)
    small = rng.normal(0.2, 1.0, 200)
    assert tost_equivalence(small, 3.0).equivalent
    # absence of evidence is not equivalence: tiny noisy sample fails
    assert not tost_equivalence(rng.normal(0, 8, 5), 3.0).equivalent
    assert not tost_equivalence(rng.normal(6, 1, 200), 3.0).equivalent


def test_sensitivity_test():
    rng = np.random.default_rng(0)
    assert sensitivity_test(rng.normal(12, 3, 60)).passes
    assert not sensitivity_test(rng.normal(2, 3, 60)).passes


def test_selective_risk_curve_monotone_when_confidence_informative():
    rng = np.random.default_rng(0)
    conf = rng.uniform(size=1000)
    err = (rng.uniform(size=1000) > conf).astype(float)
    curve = selective_risk_curve(err, conf)
    assert curve[0]["risk"] < curve[-1]["risk"]


def test_pairwise_accuracy_schemes():
    P = np.array([[0.6, 0.3, 0.1], [0.2, 0.3, 0.5]])
    y = np.array([0, 2])
    assert pairwise_accuracy(P, y, scheme="argmax3") == 1.0
    assert pairwise_accuracy(P, y, scheme="half_credit") == 0.75


# ---------------------------------------------------------------- splits
def test_recording_family_split_has_no_leakage():
    assets = [f"a{i}" for i in range(200)]
    rel = [(f"a{i}", f"a{i+1}", Relation.REMASTER) for i in range(0, 200, 4)]
    rel += [("a7", "a150", Relation.SAME_ARTIST)]
    fam = recording_families(assets, rel)
    assert fam["a7"] == fam["a150"]
    corp = assign_corpora(fam, salt="test")
    assert_no_leakage(fam, corp)
    assert set(corp.values()) == set(Corpus)
