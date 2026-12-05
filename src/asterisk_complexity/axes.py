"""The seven estimands (spec §2).

Each axis is a *rubric-defined latent property* judged by a declared reference
population. Nothing in this module is a feature: features are evidence for an
axis, never a substitute for it (spec §2, last paragraph).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Axis(str, Enum):
    RHYTHM_METER = "rhythm_meter"
    HARMONY_TONALITY = "harmony_tonality"
    MELODY_VOICE_LEADING = "melody_voice_leading"
    TEXTURE_ARRANGEMENT = "texture_arrangement"
    TIMBRE_SOUND_DESIGN = "timbre_sound_design"
    FORM_REPETITION = "form_repetition"
    DYNAMICS_EXPRESSION = "dynamics_expression"


@dataclass(frozen=True)
class Rubric:
    axis: Axis
    question: str
    rater_prompt: str
    not_this: tuple[str, ...]
    requires_full_track: bool = False


_COMMON_NOT_THIS = (
    "how good, original, or skilful the music is",
    "how hard it would be to perform",
    "how much you like it or how familiar it is",
)

RUBRICS: dict[Axis, Rubric] = {
    Axis.RHYTHM_METER: Rubric(
        Axis.RHYTHM_METER,
        "Which recording has more varied, layered, syncopated, ambiguous, or "
        "difficult-to-predict temporal organization?",
        "Listen to the timing of events. Which one's rhythm and meter is harder "
        "to predict, more layered, or more varied?",
        _COMMON_NOT_THIS + ("how fast the tempo is", "how many notes there are"),
    ),
    Axis.HARMONY_TONALITY: Rubric(
        Axis.HARMONY_TONALITY,
        "Which has more varied, mobile, ambiguous, nonfunctional, or "
        "difficult-to-predict pitch organization?",
        "Listen to the chords and keys. Which one's harmony moves in less "
        "predictable, more varied, or more ambiguous ways?",
        _COMMON_NOT_THIS + ("how many chords are named on a lead sheet",),
    ),
    Axis.MELODY_VOICE_LEADING: Rubric(
        Axis.MELODY_VOICE_LEADING,
        "Which has more varied, wide-ranging, ornamented, multi-voiced, or "
        "difficult-to-predict salient pitch motion?",
        "Follow the most noticeable melodic lines. Which one's lines are less "
        "predictable, more varied, more ornamented, or more independent?",
        _COMMON_NOT_THIS + ("how high or low the singer is",),
    ),
    Axis.TEXTURE_ARRANGEMENT: Rubric(
        Axis.TEXTURE_ARRANGEMENT,
        "Which has more independent simultaneous streams, differentiated roles, "
        "entries/exits, counterpoint, and orchestration change?",
        "Listen to how the parts fit together. Which one has more independent "
        "layers with distinct roles that enter, leave, and trade places?",
        _COMMON_NOT_THIS + ("how loud or full the mix is", "how many instruments are credited"),
    ),
    Axis.TIMBRE_SOUND_DESIGN: Rubric(
        Axis.TIMBRE_SOUND_DESIGN,
        "Which has more diverse, evolving, modulated, spatially active, or "
        "difficult-to-predict sound states?",
        "Listen to the sound colours. Which one's sounds are more varied, change "
        "more over time, or move more in space?",
        _COMMON_NOT_THIS + ("which one is better produced or mixed",),
    ),
    Axis.FORM_REPETITION: Rubric(
        Axis.FORM_REPETITION,
        "Which has more distinct, transformed, hierarchically organized, and "
        "developmentally varied material across the full recording?",
        "Listen to the whole recording. Which one's large-scale structure "
        "brings back, transforms, and develops more distinct material?",
        _COMMON_NOT_THIS + ("which one is longer", "how many sections it has"),
        requires_full_track=True,
    ),
    Axis.DYNAMICS_EXPRESSION: Rubric(
        Axis.DYNAMICS_EXPRESSION,
        "Which has more varied intensity, articulation, accent, phrase contour, "
        "and section-level expressive movement?",
        "Listen to how intensity and articulation change. Which one moves "
        "through more varied levels, accents, and phrasing?",
        _COMMON_NOT_THIS + ("which one is louder overall",),
    ),
}

# Spec §2.1 — constructs the system must never claim to estimate.
EXCLUDED_CONSTRUCTS: tuple[str, ...] = (
    "artistic quality",
    "sophistication, intelligence, originality, or talent",
    "performance difficulty",
    "lyrical complexity",
    "production quality",
    "literal instrument, player, DAW-track, chord, or section counts",
    "cultural importance",
    "emotional depth",
)

# Spec §2: single-variable stand-ins that are prohibited as direct substitutes.
PROHIBITED_DIRECT_SUBSTITUTES: frozenset[str] = frozenset(
    {
        "tempo_bpm",
        "chord_count",
        "instrument_count",
        "integrated_loudness",
        "section_count",
        "spectral_entropy",
    }
)

# Spec §3.2: if more than this many axes abstain the profile is not supported.
MAX_ABSTAINED_AXES = 2
