"""Controlled sensory lexicon (spec §14).

Every tag is grounded in verified evidence: a rule over *scored* axis
percentiles and density-vector components. A tag stores its evidence,
blockers, confidence, literal paraphrase, locale and lexicon version.
The language layer never feeds back into scoring (spec §4).

Colour and texture words are cross-modal *metaphors*, not synesthetic claims
(spec §15). Associations between musical features and color/texture words
are informed by cross-modal-correspondence research — e.g. brighter timbre and
higher pitch with lighter colors, and emotion-mediated music–color mappings
(Palmer et al., PNAS 110(22), 2013; Ward et al., Psychology of Music, 2024;
Shen et al., Frontiers in Psychology, 2024) — but are offered as description,
never as perception.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

LEXICON_VERSION = "lexicon-1.0"

DISABLED_TERMS = frozenset({"sweet", "bitter", "beautiful", "primitive", "exotic", "aggressive", "sophisticated"})

# Density vector components (spec §14)
DENSITY_COMPONENTS = ("event_density", "stream_density", "stream_independence", "harmonic_density",
                      "spectral_density", "novelty_density", "mix_saturation", "structural_density")

DENSITY_SOURCES = {
    "event_density": "onset_density_per_s",
    "stream_density": "active_stream_count",
    "stream_independence": "stream_activation_independence",
    "harmonic_density": "harmonic_change_rate",
    "spectral_density": "spectral_centroid_spread",
    "novelty_density": "timbral_novelty_rate",
    "mix_saturation": "register_overlap",
    "structural_density": "effective_segment_families",
}


@dataclass(frozen=True)
class Evidence:
    """Percentiles in [0, 100] for scored axes (key = axis value) and density
    components (key = component name). Absent keys are unavailable."""

    values: dict[str, float]

    def get(self, k: str) -> float | None:
        return self.values.get(k)


@dataclass(frozen=True)
class TagRule:
    tag: str
    family: str                 # texture / color / space / motion / flavor
    needs: tuple[str, ...]      # evidence keys that must be available
    predicate: Callable[[Evidence], bool]
    strength: Callable[[Evidence], float]  # 0..1 margin above threshold → confidence
    literal: str
    clause: str                 # approved full metaphorical clause (used as the main clause)
    vp: str = ""                # approved verb phrase with "the sound" as subject (used after "as")
    default_enabled: bool = True
    vp_plural: str = ""         # variant used when the main clause has a plural subject


def _hi(k, t=70):
    return lambda e: e.get(k) is not None and e.get(k) >= t


def _lo(k, t=30):
    return lambda e: e.get(k) is not None and e.get(k) <= t


def _margin(k, t, hi=True):
    return lambda e: max(0.0, min(1.0, ((e.get(k) - t) if hi else (t - e.get(k))) / 30.0))


def _all(*ps):
    return lambda e: all(p(e) for p in ps)


def _mean(*fs):
    return lambda e: sum(f(e) for f in fs) / len(fs)


RULES: tuple[TagRule, ...] = (
    TagRule("braided", "texture", ("texture_arrangement", "melody_voice_leading"),
            _all(_hi("texture_arrangement"), _hi("melody_voice_leading", 60)),
            _mean(_margin("texture_arrangement", 70), _margin("melody_voice_leading", 60)),
            "Several independent layers interlock.", "several lines braid together", vp="braids several lines together"),
    TagRule("woven", "texture", ("texture_arrangement", "stream_independence"),
            _all(_hi("texture_arrangement", 60), _hi("stream_independence", 60)),
            _mean(_margin("texture_arrangement", 60), _margin("stream_independence", 60)),
            "Distinct parts move independently but stay coordinated.", "the parts are woven close", vp="weaves its parts close"),
    TagRule("monolithic", "texture", ("texture_arrangement",),
            _lo("texture_arrangement", 25), _margin("texture_arrangement", 25, hi=False),
            "Most of the sound moves as a single block with few independent layers.", "the sound moves as one block", vp="moves as one block"),
    TagRule("airy", "texture", ("mix_saturation", "event_density"),
            _all(_lo("mix_saturation"), _lo("event_density", 40)),
            _mean(_margin("mix_saturation", 30, hi=False), _margin("event_density", 40, hi=False)),
            "Few registers are filled at once and events are sparse.", "there is air between the sounds", vp="leaves air between its events"),
    TagRule("saturated", "texture", ("mix_saturation", "spectral_density"),
            _all(_hi("mix_saturation", 75), _hi("spectral_density", 60)),
            _mean(_margin("mix_saturation", 75), _margin("spectral_density", 60)),
            "Most registers are occupied at the same time.", "the space is saturated", vp="saturates the space"),
    TagRule("granular", "texture", ("event_density", "timbre_sound_design"),
            _all(_hi("event_density", 75), _hi("timbre_sound_design", 50)),
            _mean(_margin("event_density", 75), _margin("timbre_sound_design", 50)),
            "Many short, distinct sound events follow each other quickly.", "the surface breaks into fine grains", vp="breaks into fine grains"),
    TagRule("multicolored", "color", ("timbre_sound_design",),
            _hi("timbre_sound_design", 70), _margin("timbre_sound_design", 70),
            "Sound colors vary widely across the track.", "the sound changes color", vp="changes color"),
    TagRule("iridescent", "color", ("timbre_sound_design", "novelty_density"),
            _all(_hi("timbre_sound_design", 65), _hi("novelty_density", 65)),
            _mean(_margin("timbre_sound_design", 65), _margin("novelty_density", 65)),
            "Timbre shifts often and in small steps.", "its colors shimmer and shift", vp="shimmers and shifts color"),
    TagRule("monochrome", "color", ("timbre_sound_design",),
            _lo("timbre_sound_design", 25), _margin("timbre_sound_design", 25, hi=False),
            "Sound color stays largely the same.", "it keeps to one color", vp="keeps to one color"),
    TagRule("wide", "space", ("timbre_sound_design",),
            _hi("timbre_sound_design", 60), _margin("timbre_sound_design", 60),
            "Sounds occupy and move through a wide space.", "it spreads wide", vp="spreads wide", default_enabled=False),
    TagRule("crowded", "space", ("stream_density", "mix_saturation"),
            _all(_hi("stream_density", 75), _hi("mix_saturation", 70)),
            _mean(_margin("stream_density", 75), _margin("mix_saturation", 70)),
            "Many simultaneous layers share the same registers.", "the room feels crowded", vp="crowds the room"),
    TagRule("breathing", "motion", ("dynamics_expression",),
            _hi("dynamics_expression", 60), _margin("dynamics_expression", 60),
            "Intensity rises and falls noticeably across the track.", "the sound breathes", vp="breathes", vp_plural="breathes around them"),
    TagRule("pulsing", "motion", ("rhythm_meter",),
            _all(_lo("rhythm_meter", 40)), _margin("rhythm_meter", 40, hi=False),
            "A steady, predictable pulse dominates.", "a steady pulse carries it", vp="rides a steady pulse"),
    TagRule("restless", "motion", ("rhythm_meter",),
            _hi("rhythm_meter", 75), _margin("rhythm_meter", 75),
            "Timing is varied, layered, or hard to predict.", "the rhythm never settles", vp="never settles"),
    TagRule("circling", "motion", ("form_repetition",),
            _lo("form_repetition", 30), _margin("form_repetition", 30, hi=False),
            "Material returns often with little change.", "it keeps circling back", vp="keeps circling back"),
    TagRule("accumulating", "motion", ("form_repetition", "texture_arrangement"),
            _all(_hi("form_repetition", 60), _hi("texture_arrangement", 55)),
            _mean(_margin("form_repetition", 60), _margin("texture_arrangement", 55)),
            "New material and layers keep being added over the course of the track.", "it keeps accumulating", vp="keeps accumulating"),
    TagRule("suspended", "motion", ("harmony_tonality", "rhythm_meter"),
            _all(_hi("harmony_tonality", 70), _lo("rhythm_meter", 35)),
            _mean(_margin("harmony_tonality", 70), _margin("rhythm_meter", 35, hi=False)),
            "Harmony is ambiguous while the pulse stays simple.", "it hangs in suspension", vp="hangs in suspension"),
    TagRule("smoky", "flavor", ("timbre_sound_design", "harmony_tonality"),
            _all(_hi("harmony_tonality", 60), _lo("timbre_sound_design", 50)),
            _mean(_margin("harmony_tonality", 60), _margin("timbre_sound_design", 50, hi=False)),
            "Rich harmony in a narrow, consistent sound palette.", "it has a smoky depth", vp="takes on a smoky depth", default_enabled=False),
    TagRule("spiced", "flavor", ("rhythm_meter", "harmony_tonality"),
            _all(_hi("rhythm_meter", 70), _hi("harmony_tonality", 60)),
            _mean(_margin("rhythm_meter", 70), _margin("harmony_tonality", 60)),
            "Unpredictable rhythm combines with mobile harmony.", "it is spiced with surprises", vp="is spiced with surprises", default_enabled=False),
)

for _r in RULES:
    assert _r.tag not in DISABLED_TERMS, _r.tag
