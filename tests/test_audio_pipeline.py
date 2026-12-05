import numpy as np
import pytest

from asterisk_complexity.admission import AssetKind, FingerprintIndex, KnownAsset, RightsRecord, RightsRegistry, admit
from asterisk_complexity.audio import fingerprint, fingerprint_ber, from_array
from asterisk_complexity.axes import Axis
from asterisk_complexity.features import AXIS_FEATURES, extract_all
from asterisk_complexity.features.record import (EvidenceTier, FeatureContractError, FeatureRecord, FeatureSet,
                                                 SourceScope, Uncertainty, Window, invalid)
from asterisk_complexity.lab import symbolic as S
from asterisk_complexity.policy import load_policy
from asterisk_complexity.profile import analyze
from asterisk_complexity.scoring.abstention import axis_support


@pytest.fixture(scope="module")
def piece():
    return S.generate(7, rhythm=0.8, harmony=0.7, melody=0.7, texture=0.7, timbre=0.6, form=0.8, dynamics=0.7, bars=28)


@pytest.fixture(scope="module")
def audio(piece):
    return from_array(S.render(piece, seed=1), S.SR)


@pytest.fixture(scope="module")
def features(audio):
    return extract_all(audio)


def rights_for(asset_id):
    r = RightsRegistry()
    r.grant(RightsRecord(asset_id, True, True))
    return r


# ---------------------------------------------------------------- contract
def test_bare_float_rejected_at_boundary():
    fs = FeatureSet()
    with pytest.raises(FeatureContractError):
        fs.add(0.5)


def test_invalid_feature_never_carries_a_value():
    with pytest.raises(FeatureContractError):
        FeatureRecord("x", 0.0, "u", False, EvidenceTier.UNAVAILABLE, Uncertainty(None, "n"), ("r",), "v",
                      SourceScope.FULL_MIX, Window(0, 1), 0.0)
    rec = invalid("x", "u", ("no_pulse",), version="v", window=Window(0, 1))
    assert rec.value is None and not rec.validity


def test_every_axis_feature_is_extracted_with_full_contract(features):
    for axis, names in AXIS_FEATURES.items():
        for n in names:
            assert n in features, n
            r = features[n]
            assert r.unit and r.extractor_version and r.reason_codes is not None
            assert (r.value is None) == (not r.validity)


def test_unavailable_models_are_reported_not_fabricated(features):
    for n in ("rhythm_reference_surprisal", "melodic_reference_surprisal", "instrument_family_activity",
              "texture_posterior"):
        assert not features[n].validity


def test_mono_input_disables_spatial_features(piece):
    mono = from_array(S.render(piece, seed=1, stereo=False), S.SR)
    fs = extract_all(mono, axes=[Axis.TIMBRE_SOUND_DESIGN])
    assert not fs["spatial_motion"].validity and "mono_input" in fs["spatial_motion"].reason_codes


def test_clip_disables_form(audio):
    fs = extract_all(audio, full_track=False, axes=[Axis.FORM_REPETITION])
    assert all(not r.validity for r in fs.records.values())


def test_feature_extraction_is_deterministic(audio, features):
    again = extract_all(audio)
    for k, r in features.records.items():
        assert r.value == again[k].value, k


def test_noise_does_not_receive_harmony_or_melody(features):
    rng = np.random.default_rng(0)
    noise = from_array(0.1 * rng.standard_normal((2, S.SR * 50)), S.SR)
    fs = extract_all(noise, axes=[Axis.HARMONY_TONALITY, Axis.MELODY_VOICE_LEADING])
    pol = load_policy()
    assert not axis_support(Axis.MELODY_VOICE_LEADING, fs, pol).supported
    assert not axis_support(Axis.HARMONY_TONALITY, fs, pol).supported


# ---------------------------------------------------------------- directional sanity
def test_syncopation_removal_lowers_syncopation(piece):
    a0 = extract_all(from_array(S.render(piece, seed=1), S.SR), axes=[Axis.RHYTHM_METER])
    a1 = extract_all(from_array(S.render(S.remove_syncopation(piece), seed=1), S.SR), axes=[Axis.RHYTHM_METER])
    assert a1.get_value("syncopation_lhl") < a0.get_value("syncopation_lhl")


def test_repeating_one_section_lowers_form_diversity(piece):
    a0 = extract_all(from_array(S.render(piece, seed=1), S.SR), axes=[Axis.FORM_REPETITION])
    a1 = extract_all(from_array(S.render(S.repeat_first_section(piece), seed=1), S.SR), axes=[Axis.FORM_REPETITION])
    assert a1.get_value("novel_material_share") <= a0.get_value("novel_material_share")
    assert a1.get_value("exact_recurrence") >= a0.get_value("exact_recurrence")


# ---------------------------------------------------------------- admission
def test_admission_requires_rights(audio):
    d = admit(audio, "x", kind=AssetKind.FULL_MASTER, rights=RightsRegistry(), policy=load_policy())
    assert not d.admitted and "no_recorded_full_audio_rights" in d.reasons


def test_admission_rejects_out_of_scope_kinds(audio):
    d = admit(audio, "x", kind=AssetKind.STEM, rights=rights_for("x"), policy=load_policy())
    assert "asset_kind_out_of_scope:stem" in d.reasons


def test_admission_rejects_short_and_silent():
    sil = from_array(np.zeros((2, S.SR * 20)), S.SR)
    d = admit(sil, "s", kind=AssetKind.FULL_MASTER, rights=rights_for("s"), policy=load_policy())
    assert {"too_short", "music_fraction_below_policy"} <= set(d.reasons)


def test_unrecognized_alternate_encoding_rejected(audio):
    fp = fingerprint(audio.mono, audio.sr)
    idx = FingerprintIndex()
    idx.add(KnownAsset("orig", "different-hash", fp, "famA"))
    louder = from_array(audio.stereo * 0.5, audio.sr)
    d = admit(louder, "dup", kind=AssetKind.FULL_MASTER, rights=rights_for("dup"), policy=load_policy(), index=idx)
    assert d.duplicate_of == "orig" and "unrecognized_alternate_encoding" in d.reasons
    ok = admit(louder, "dup", kind=AssetKind.FULL_MASTER, rights=rights_for("dup"), policy=load_policy(), index=idx,
               declared_family="famA")
    assert "unrecognized_alternate_encoding" not in ok.reasons


def test_fingerprint_distinguishes_different_music(audio):
    other = from_array(S.render(S.generate(99, bars=28), seed=2), S.SR)
    assert fingerprint_ber(fingerprint(audio.mono, audio.sr), fingerprint(other.mono, other.sr)) > 0.35


# ---------------------------------------------------------------- profile
def test_profile_without_model_abstains_everywhere(audio):
    out = analyze(audio, "p1", kind=AssetKind.FULL_MASTER, rights=rights_for("p1"))
    assert out["overall_score"] is None
    assert all(v["score"] is None for v in out["profile"].values())
    assert all(v["status"] in ("dependency_unavailable", "insufficient_evidence", "out_of_scope")
               for v in out["profile"].values())


def test_profile_rejects_unadmitted_asset(audio):
    out = analyze(audio, "p2", kind=AssetKind.FULL_MASTER, rights=RightsRegistry())
    assert out["status"] == "rejected"
