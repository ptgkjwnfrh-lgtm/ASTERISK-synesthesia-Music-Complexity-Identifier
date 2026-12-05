"""Musical-evidence layer (spec §4, layer 2) and the axis → feature registry."""

from __future__ import annotations

from ..axes import Axis
from ..audio import Audio
from . import dynamics, form, harmony, melody, rhythm, texture, timbre
from .context import AnalysisContext
from .record import FeatureRecord, FeatureSet

EXTRACTORS = {
    Axis.RHYTHM_METER: rhythm.extract,
    Axis.HARMONY_TONALITY: harmony.extract,
    Axis.MELODY_VOICE_LEADING: melody.extract,
    Axis.TEXTURE_ARRANGEMENT: texture.extract,
    Axis.TIMBRE_SOUND_DESIGN: timbre.extract,
    Axis.FORM_REPETITION: form.extract,
    Axis.DYNAMICS_EXPRESSION: dynamics.extract,
}

EXTRACTOR_VERSIONS = {
    Axis.RHYTHM_METER: rhythm.V,
    Axis.HARMONY_TONALITY: harmony.V,
    Axis.MELODY_VOICE_LEADING: melody.V,
    Axis.TEXTURE_ARRANGEMENT: texture.V,
    Axis.TIMBRE_SOUND_DESIGN: timbre.V,
    Axis.FORM_REPETITION: form.V,
    Axis.DYNAMICS_EXPRESSION: dynamics.V,
}

# Model inputs per axis. Gate/admission-only evidence (e.g. tuning deviation,
# pitched-energy fraction, stable-pitch coverage) is excluded so that support
# decisions do not leak into the complexity estimate.
AXIS_FEATURES: dict[Axis, tuple[str, ...]] = {
    Axis.RHYTHM_METER: ("onset_density_per_s", "onset_density_per_beat", "ioi_entropy", "ioi_ratio_entropy",
                        "rhythm_self_surprisal", "rhythm_reference_surprisal", "syncopation_lhl", "pulse_ambiguity",
                        "tempo_variability", "microtiming_deviation", "layer_independence", "bar_pattern_variation"),
    Axis.HARMONY_TONALITY: ("pitch_class_entropy", "harmonic_change_rate", "chord_state_entropy",
                            "chord_transition_entropy", "tonal_ambiguity", "key_change_rate", "voice_leading_cost",
                            "roughness", "pitch_set_recurrence"),
    Axis.MELODY_VOICE_LEADING: ("melodic_event_density", "pitch_range_robust", "interval_entropy", "contour_entropy",
                                "melodic_self_surprisal", "melodic_reference_surprisal", "motif_recurrence",
                                "motif_transformation", "phrase_irregularity", "ornamentation_rate",
                                "voice_independence"),
    Axis.TEXTURE_ARRANGEMENT: ("register_entropy", "register_overlap", "stream_activation_independence",
                               "active_stream_count", "entries_exits_rate", "foreground_handoff_rate",
                               "texture_section_contrast", "instrument_family_activity", "texture_posterior"),
    Axis.TIMBRE_SOUND_DESIGN: ("mfcc_diversity", "spectral_centroid_spread", "spectral_flatness_mean", "timbral_flux",
                               "transient_diversity", "harmonic_noise_variation", "modulation_depth",
                               "timbral_novelty_rate", "timbral_recurrence", "spatial_motion"),
    Axis.FORM_REPETITION: ("boundary_salience", "representation_consensus", "effective_segment_families",
                           "family_transition_entropy", "exact_recurrence", "transformed_recurrence",
                           "hierarchy_depth", "long_return_share", "development_index", "novel_material_share"),
    Axis.DYNAMICS_EXPRESSION: ("momentary_loudness_iqr", "short_term_loudness_iqr", "loudness_range_ebu",
                               "macro_contour_turns", "section_loudness_contrast", "crest_variation",
                               "accent_variation", "articulation_fill", "density_adjusted_intensity_spread",
                               "rendered_musical_gap"),
}


def extract_all(audio: Audio, *, full_track: bool = True, axes=None) -> FeatureSet:
    ctx = AnalysisContext(audio)
    fs = FeatureSet()
    for axis, fn in EXTRACTORS.items():
        if axes is not None and axis not in axes:
            continue
        recs = fn(ctx, full_track=full_track) if axis is Axis.FORM_REPETITION else fn(ctx)
        fs.extend(recs)
    return fs


__all__ = ["AXIS_FEATURES", "EXTRACTORS", "EXTRACTOR_VERSIONS", "AnalysisContext", "FeatureRecord", "FeatureSet",
           "extract_all"]
