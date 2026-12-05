import math

import numpy as np
import pytest

from asterisk_complexity.axes import Axis
from asterisk_complexity.evaluation.counterfactual import CounterfactualRun, evaluate_runs
from asterisk_complexity.features import AXIS_FEATURES
from asterisk_complexity.language.generator import describe, verify_polish
from asterisk_complexity.language.lexicon import DISABLED_TERMS, RULES, Evidence
from asterisk_complexity.lab.simulated_panel import make_corpus
from asterisk_complexity.model.ranker import fit_axis_model
from asterisk_complexity.policy import load_policy
from asterisk_complexity.profile import ModelBundle
from asterisk_complexity.scoring.abstention import AxisStatus, SupportDecision, decide
from asterisk_complexity.train import train_release


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tc, truth = make_corpus(360, 40, axes=(Axis.RHYTHM_METER,), degree=14, raters_per_pair=2, seed=5,
                            unexplained_sd=0.15)
    bundle, report = train_release(tc, n_boot=50, ceiling_splits=4)
    path = tmp_path_factory.mktemp("bundle")
    bundle.save(path)
    return tc, truth, bundle, report, path


def test_training_produces_full_report(trained):
    _, _, bundle, report, _ = trained
    r = report["axes"]["rhythm_meter"]
    for key in ("graph", "human", "challenge", "calibration", "reference", "mnar", "gates"):
        assert key in r
    assert r["graph"]["connected"]
    assert report["release"]["overall_score"] is None


def test_model_tracks_simulated_latent(trained):
    tc, truth, bundle, report, _ = trained
    assert report["axes"]["rhythm_meter"]["challenge"]["rank_vs_human"]["spearman"] > 0.6


def test_simulated_bundle_is_never_production(trained):
    _, _, bundle, _, _ = trained
    assert bundle.research_only


def test_bundle_round_trip(trained):
    tc, _, bundle, _, path = trained
    loaded = ModelBundle.load(path)
    X = tc.axes[Axis.RHYTHM_METER].X[:5]
    assert np.allclose(loaded.axes[Axis.RHYTHM_METER].model.predict(X), bundle.axes[Axis.RHYTHM_METER].model.predict(X))


def test_prohibited_predictor_rejected():
    tc, _ = make_corpus(60, 10, axes=(Axis.RHYTHM_METER,), degree=6, seed=1)
    ad = tc.axes[Axis.RHYTHM_METER]
    with pytest.raises(ValueError):
        fit_axis_model("r", ad.X, ["artist_popularity"] + ad.feature_names[1:], ad.comps)


def test_monotone_constraint_respected():
    tc, _ = make_corpus(120, 20, axes=(Axis.RHYTHM_METER,), degree=8, seed=2)
    ad = tc.axes[Axis.RHYTHM_METER]
    name = ad.feature_names[0]
    m = fit_axis_model("r", ad.X, ad.feature_names, ad.comps, monotone={name: +1})
    grid = np.tile(np.nanmedian(ad.X, axis=0), (50, 1))
    grid = np.where(np.isnan(grid), 0.0, grid)
    lo, hi = np.nanpercentile(ad.X[:, 0], [1, 99])
    grid[:, 0] = np.linspace(lo, hi, 50)
    q = m.raw_q(grid)
    assert np.all(np.diff(q) >= -1e-9)


# ---------------------------------------------------------------- abstention rule
def test_abstention_order_and_widths():
    pol = load_policy()
    ok = SupportDecision(True, "validated")
    st, _ = decide(support=ok, ood_score=1.0, ood_threshold=2.0, interval=(40, 55), interval_basis="marginal",
                   mnar_robust=True, policy=pol)
    assert st is AxisStatus.COMPLETE
    st, _ = decide(support=ok, ood_score=1.0, ood_threshold=2.0, interval=(40, 65), interval_basis="marginal",
                   mnar_robust=True, policy=pol)
    assert st is AxisStatus.LOWER_CONFIDENCE
    st, _ = decide(support=ok, ood_score=1.0, ood_threshold=2.0, interval=(20, 65), interval_basis="marginal",
                   mnar_robust=True, policy=pol)
    assert st is AxisStatus.INTERVAL_TOO_WIDE
    st, _ = decide(support=ok, ood_score=3.0, ood_threshold=2.0, interval=(40, 55), interval_basis="marginal",
                   mnar_robust=True, policy=pol)
    assert st is AxisStatus.OUT_OF_DISTRIBUTION
    st, _ = decide(support=ok, ood_score=1.0, ood_threshold=2.0, interval=(40, 55), interval_basis="marginal",
                   mnar_robust=False, policy=pol)
    assert st is AxisStatus.MNAR_SENSITIVE
    st, _ = decide(support=SupportDecision(False, "tuning_unsupported", ["tuning_unsupported"]), ood_score=None,
                   ood_threshold=None, interval=None, interval_basis="", mnar_robust=True, policy=pol)
    assert st is AxisStatus.INSUFFICIENT_EVIDENCE and not st.scored


# ---------------------------------------------------------------- language
def test_language_matches_spec_example():
    ev = Evidence({"texture_arrangement": 92, "melody_voice_leading": 85, "timbre_sound_design": 88,
                   "dynamics_expression": 80})
    d = describe(ev)
    assert d.summary == "Several lines braid together as the sound changes color and breathes around them."
    assert {"braided", "multicolored", "breathing"} == {t.tag for t in d.tags}
    assert d.literal_summary and all(t.evidence for t in d.tags)


def test_language_blocks_without_evidence():
    d = describe(Evidence({}))
    assert d.tags == [] and d.summary is None
    assert any(b.blockers for b in d.blocked)


def test_disabled_terms_never_in_lexicon_and_polish_guard():
    assert not {r.tag for r in RULES} & DISABLED_TERMS
    d = describe(Evidence({"texture_arrangement": 92, "melody_voice_leading": 85}))
    assert verify_polish(d, d.summary) == []
    assert verify_polish(d, "A beautiful guitar chorus in 7/8.")


# ---------------------------------------------------------------- counterfactual evaluation
def test_counterfactual_family_uses_holm_and_flags_failures():
    rng = np.random.default_rng(0)
    inv = CounterfactualRun("gain", "invariance", {"rhythm_meter": list(rng.normal(0.1, 0.8, 40))})
    bad = CounterfactualRun("codec", "invariance", {"rhythm_meter": list(rng.normal(7.0, 1.0, 40))})
    sens = CounterfactualRun("no_syncopation->rhythm_meter", "sensitivity",
                             {"rhythm_meter": list(rng.normal(-14, 3, 40)), "timbre_sound_design": list(rng.normal(0, 0.5, 40))})
    res = evaluate_runs([inv, bad, sens], load_policy(), directions={"no_syncopation->rhythm_meter": -1})
    h = res["hypotheses"]
    assert h["gain|rhythm_meter"]["passes"]
    assert not h["codec|rhythm_meter"]["passes"]
    assert h["no_syncopation->rhythm_meter|rhythm_meter"]["passes"]
    assert h["no_syncopation->rhythm_meter|timbre_sound_design"]["passes"]
    assert not res["all_pass"]
