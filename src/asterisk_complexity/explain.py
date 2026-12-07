"""Literal evidence phrases (spec §4, layer 4; §17 ``literal_evidence``).

Each phrase is a plain description of what a feature measured, selected by
the sign of that feature's contribution to the axis estimate. Phrases never
name instruments, chords, meters or sections that were not measured, and
never judge quality.
"""

from __future__ import annotations

PHRASES: dict[str, tuple[str, str]] = {
    # feature: (phrase when it raises the estimate, phrase when it lowers it)
    "onset_density_per_s": ("events are dense in time", "events are sparse in time"),
    "onset_density_per_beat": ("many events fall within each beat", "few events fall within each beat"),
    "ioi_entropy": ("note-to-note timing takes many different values", "note-to-note timing repeats a few values"),
    "ioi_ratio_entropy": ("successive durations change unpredictably", "successive durations follow a regular ratio"),
    "rhythm_self_surprisal": ("timing patterns are hard to predict from earlier in the track", "timing patterns are predictable from earlier in the track"),
    "syncopation_lhl": ("many accents fall off the beat", "accents mostly fall on the beat"),
    "pulse_ambiguity": ("more than one periodicity competes", "one clear pulse dominates"),
    "tempo_variability": ("the beat speeds up and slows down", "the beat stays steady"),
    "microtiming_deviation": ("onsets sit away from the metric grid", "onsets sit tightly on the metric grid"),
    "layer_independence": ("rhythmic layers move independently", "rhythmic layers move together"),
    "bar_pattern_variation": ("bar patterns change frequently", "bar patterns repeat closely"),
    "pitch_class_entropy": ("many pitch classes are used", "few pitch classes are used"),
    "harmonic_change_rate": ("harmony changes often", "harmony changes rarely"),
    "chord_state_entropy": ("many different harmonic states occur", "few harmonic states occur"),
    "chord_transition_entropy": ("harmonic moves are hard to predict", "harmonic moves follow a few routes"),
    "tonal_ambiguity": ("the tonal centre is ambiguous", "the tonal centre is clear"),
    "key_change_rate": ("the tonal centre moves", "the tonal centre stays put"),
    "voice_leading_cost": ("harmonic motion covers large pitch distances", "harmonic motion moves by small steps"),
    "roughness": ("simultaneous pitches are often rough against each other", "simultaneous pitches blend smoothly"),
    "pitch_set_recurrence": ("pitch sets recur often", "pitch sets rarely recur"),
    "melodic_event_density": ("the main line moves quickly", "the main line moves slowly"),
    "pitch_range_robust": ("the main line covers a wide range", "the main line stays in a narrow range"),
    "interval_entropy": ("melodic intervals are varied", "melodic intervals are few and repeated"),
    "contour_entropy": ("melodic contour changes direction unpredictably", "melodic contour is regular"),
    "melodic_self_surprisal": ("melodic steps are hard to predict", "melodic steps are predictable"),
    "motif_recurrence": ("melodic figures repeat exactly", "melodic figures rarely repeat exactly"),
    "motif_transformation": ("melodic figures return in altered forms", "melodic figures rarely return altered"),
    "phrase_irregularity": ("phrase lengths vary", "phrase lengths are regular"),
    "ornamentation_rate": ("short ornamental notes are frequent", "ornamental notes are rare"),
    "voice_independence": ("more than one pitched line is often audible", "a single pitched line dominates"),
    "register_entropy": ("sound is spread across many registers", "sound concentrates in few registers"),
    "register_overlap": ("several registers sound at once", "few registers sound at once"),
    "stream_activation_independence": ("layers enter and move independently", "layers move together"),
    "active_stream_count": ("many distinct spectral layers are active", "few distinct spectral layers are active"),
    "entries_exits_rate": ("layers enter and leave often", "layers rarely enter or leave"),
    "foreground_handoff_rate": ("the most prominent layer changes often", "one layer stays in front"),
    "texture_section_contrast": ("the layer mix differs between passages", "the layer mix stays constant"),
    "mfcc_diversity": ("sound colors are diverse", "sound colors are uniform"),
    "spectral_centroid_spread": ("brightness varies widely", "brightness stays similar"),
    "spectral_flatness_mean": ("noise-like sounds are prominent", "tonal sounds are prominent"),
    "timbral_flux": ("sound color changes from moment to moment", "sound color is steady"),
    "transient_diversity": ("attacks have many different characters", "attacks sound alike"),
    "harmonic_noise_variation": ("the balance of tone and noise shifts", "the balance of tone and noise is stable"),
    "modulation_depth": ("sounds are strongly modulated", "sounds are steady"),
    "timbral_novelty_rate": ("new sound states appear often", "new sound states appear rarely"),
    "timbral_recurrence": ("sound states recur", "sound states rarely recur"),
    "spatial_motion": ("sounds move in the stereo field", "the stereo image is static"),
    "boundary_salience": ("section changes are pronounced", "section changes are subtle"),
    "representation_consensus": ("harmony, timbre and loudness change together at boundaries", "boundary cues disagree"),
    "effective_segment_families": ("many distinct kinds of material occur", "few kinds of material occur"),
    "family_transition_entropy": ("the order of sections is hard to predict", "sections follow a regular order"),
    "exact_recurrence": ("passages return unchanged", "passages rarely return unchanged"),
    "transformed_recurrence": ("passages return in varied forms", "passages rarely return varied"),
    "hierarchy_depth": ("sections contain clear subdivisions", "sections have little internal subdivision"),
    "long_return_share": ("material comes back after long gaps", "material does not return after long gaps"),
    "development_index": ("returning material is developed", "returning material is restated"),
    "novel_material_share": ("much material is heard only once", "little material is heard only once"),
    "momentary_loudness_iqr": ("loudness varies moment to moment", "loudness is steady moment to moment"),
    "short_term_loudness_iqr": ("loudness varies over several seconds", "loudness is steady over several seconds"),
    "loudness_range_ebu": ("the overall loudness range is wide", "the overall loudness range is narrow"),
    "macro_contour_turns": ("intensity rises and falls repeatedly", "intensity follows one long arc or stays flat"),
    "section_loudness_contrast": ("passages differ in loudness", "passages have similar loudness"),
    "crest_variation": ("peakiness of the signal varies", "peakiness of the signal is constant"),
    "accent_variation": ("accent strength varies", "accents are even"),
    "articulation_fill": ("notes are mostly connected", "notes are mostly detached"),
    "density_adjusted_intensity_spread": ("intensity varies beyond what note density explains", "intensity follows note density"),
    "rendered_musical_gap": ("loudness and brightness move independently", "loudness and brightness move together"),
}


STEM_LABELS = {"drums": "in the drums", "vocals": "in the vocals", "bass+other": "in the bass and chords"}
STEM_PHRASES: dict[str, tuple[str, str]] = {
    "stem_activity.active_count_mean": ("many separate parts play at once", "few separate parts play at once"),
    "stem_activity.entries_exits_rate": ("parts come in and drop out often", "parts stay in or out for long stretches"),
    "stem_activity.independence": ("the separate parts come and go on their own", "the separate parts come and go together"),
}


def phrase(name: str) -> tuple[str, str] | None:
    """Plain words for a feature; a stem feature (``stem_drums.x``) reads as
    the full-mix phrase for ``x`` plus the part it was measured on."""
    if name in PHRASES:
        return PHRASES[name]
    if name in STEM_PHRASES:
        return STEM_PHRASES[name]
    if name.startswith("stem_") and "." in name:
        stem, base = name[5:].split(".", 1)
        if base in PHRASES and stem in STEM_LABELS:
            hi, lo = PHRASES[base]
            return f"{hi} {STEM_LABELS[stem]}", f"{lo} {STEM_LABELS[stem]}"
    return None


def literal_evidence(contributions: dict[str, float], valid: set[str], k: int = 3) -> list[str]:
    ranked = sorted(((abs(v), n, v) for n, v in contributions.items() if n in valid and phrase(n)), reverse=True)
    return [phrase(name)[0 if v > 0 else 1] for _, name, v in ranked[:k]]
