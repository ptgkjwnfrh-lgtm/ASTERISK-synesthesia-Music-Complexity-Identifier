import numpy as np

from asterisk_complexity.audio import from_array
from asterisk_complexity.axes import Axis
from asterisk_complexity.features import AXIS_FEATURES
from asterisk_complexity.stems import (STEM_VERSION, TEXTURE_STEM_FEATURES, activity_features, add_stem_features,
                                       analyse, check_stems, choose_stem_axes, stem_feature_names)
from asterisk_complexity.studio import Track, build_corpus

SR = 22050


def _parts(seconds=40.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(SR * seconds)) / SR
    drums = ((np.sin(2 * np.pi * 2 * t) > 0.97) * rng.normal(0, 0.5, t.size)).astype(np.float32)
    chords = sum(0.1 * np.sin(2 * np.pi * f * t) for f in (220, 277.2, 329.6)).astype(np.float32)
    bass = (0.2 * np.sin(2 * np.pi * 55 * t)).astype(np.float32)
    return {"drums": np.stack([drums, drums]), "bass": np.stack([bass, bass]), "other": np.stack([chords, chords]),
            "vocals": np.zeros((2, t.size), np.float32)}


class FakeSeparator:
    name = "fake"

    def __init__(self, parts):
        self.parts = parts

    def separate(self, audio):
        return self.parts


def test_names_only_for_axes_with_a_matching_stem():
    assert stem_feature_names(Axis.RHYTHM_METER)[0] == "stem_drums." + AXIS_FEATURES[Axis.RHYTHM_METER][0]
    assert stem_feature_names(Axis.HARMONY_TONALITY)[0].startswith("stem_bass+other.")
    assert stem_feature_names(Axis.TEXTURE_ARRANGEMENT) == TEXTURE_STEM_FEATURES
    for a in (Axis.TIMBRE_SOUND_DESIGN, Axis.FORM_REPETITION, Axis.DYNAMICS_EXPRESSION):
        assert stem_feature_names(a) == ()


def test_checks_flag_empty_stems_and_stems_that_do_not_add_up():
    p = _parts()
    mix = sum(p.values())
    checks, passed = check_stems(mix, p)
    assert passed == ["drums", "bass", "other"] and checks["stems"]["vocals"]["reasons"] == ["stem_empty"]
    checks, passed = check_stems(mix * 3, p)  # stems miss two thirds of the mix
    assert passed == [] and checks["residual_db"] > -15


def test_failed_stems_give_missing_features_never_guesses():
    p = _parts()
    audio = from_array(sum(p.values()), SR)
    r = analyse(audio, FakeSeparator(p))
    assert r.version == STEM_VERSION and "vocals" not in r.passed
    assert all(r.features[n] is None for n in stem_feature_names(Axis.MELODY_VOICE_LEADING))
    assert sum(r.features[n] is not None for n in stem_feature_names(Axis.RHYTHM_METER)) > 0
    assert r.features[TEXTURE_STEM_FEATURES[0]] is not None


def test_activity_features_count_parts_playing():
    n = SR * 20
    on = np.ones((1, n), np.float32) * 0.1
    half = on.copy()
    half[:, : n // 2] = 0
    f = activity_features({"drums": on, "bass": on, "other": half}, SR)
    assert 2.4 < f[TEXTURE_STEM_FEATURES[0]] < 2.6  # 3 parts half the time, 2 the other half
    assert f[TEXTURE_STEM_FEATURES[1]] > 0


def _corpus(n=120, stem_signal=True, seed=0):
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=n)
    names = AXIS_FEATURES[Axis.RHYTHM_METER]
    tracks, stems = [], {}
    for k in range(n):
        tid = f"t{k}"
        tracks.append(Track(tid, tid, {nm: float(rng.normal()) for nm in names}))
        sig = latent[k] if stem_signal else rng.normal()
        stems[tid] = {stem_feature_names(Axis.RHYTHM_METER)[0]: float(sig)}
    judged = []
    for _ in range(6000):
        a, b = rng.choice(n, 2, replace=False)
        p = 1 / (1 + np.exp(-2 * (latent[a] - latent[b])))
        judged.append({"rater": f"r{rng.integers(4)}", "axis": "rhythm_meter", "a": f"t{a}", "b": f"t{b}",
                       "outcome": "a_more" if rng.random() < p else "b_more"})
    return build_corpus(tracks, judged), stems


def test_stems_kept_only_when_they_help_on_validation():
    sc, stems = _corpus(stem_signal=True)
    choice = choose_stem_axes(sc, stems)
    assert choice["rhythm_meter"]["use"] is True and choice["rhythm_meter"]["stem_nll"] < choice["rhythm_meter"]["base_nll"]
    sc2, noise = _corpus(stem_signal=False, seed=1)
    assert choose_stem_axes(sc2, noise)["rhythm_meter"]["use"] is False
    assert choose_stem_axes(sc, {})["rhythm_meter"]["reason"] == "not_enough_stems"
    add_stem_features(sc, stems, ["rhythm_meter"])
    ad = sc.axes[Axis.RHYTHM_METER]
    assert ad.X.shape[1] == len(AXIS_FEATURES[Axis.RHYTHM_METER]) + len(stem_feature_names(Axis.RHYTHM_METER))
    assert ad.feature_names[-1].startswith("stem_drums.")


def test_scoring_treats_unmeasured_stem_features_as_missing():
    from asterisk_complexity.features import extract_all
    from asterisk_complexity.profile import feature_vector

    fs = extract_all(from_array(sum(_parts(seconds=20).values()), SR), axes=[Axis.RHYTHM_METER])
    names = list(AXIS_FEATURES[Axis.RHYTHM_METER]) + list(stem_feature_names(Axis.RHYTHM_METER))
    x = feature_vector(fs, Axis.RHYTHM_METER, names)
    assert x.shape == (len(names),) and np.isnan(x[len(AXIS_FEATURES[Axis.RHYTHM_METER]):]).all()
