# ASTERISK synesthesia: Music Complexity Identifier

## Final mathematical product specification and build plan

**Status:** Final design specification
**Version:** 4.0
**Primary use:** Music discovery, personalization, filtering, and explanation inside the ASTERISK Music DNA vector
**Decision:** Build seven independent, uncertainty-calibrated complexity axes. Do not ship a universal overall complexity score in version 1.

> This is the governing document. Implementation choices for points the
> specification leaves open are recorded in `docs/DECISIONS.md`; the code
> cites the section numbers below.

## 1. Final conclusion

There is no listener-free, culture-free scalar called "the complexity of a song." A mathematically defensible system must define exactly what population judgment it estimates, what audio domain it supports, how the scale is identified, and when it refuses to score.

ASTERISK can build a system that works under explicit, testable assumptions:

1. Each complexity axis has a precise comparison rubric.
2. The listener/reference population is declared.
3. The pairwise comparison graph is connected and sufficiently informative.
4. Rater, familiarity, tie, order, and abstention effects are modeled.
5. Audio models are evaluated on recording-family-separated data.
6. Score intervals are calibrated on untouched calibration data.
7. Invariance is proven with equivalence tests, not by failing to find a difference.
8. Unsupported inputs and under-covered musical conditions return no score.

The final product is:

> A seven-axis Music Complexity Profile estimating rubric-defined perceived complexity for a named reference population, calibrated against a frozen reference corpus, with prediction intervals, evidence explanations, and explicit abstention.

This is mathematically testable. It is not mathematically infallible. If the assumptions fail, the mathematically correct behavior is to withhold the affected score.

## 2. The seven estimands

For each authorized full-track recording, ASTERISK estimates seven separate latent properties:

| Axis | Formal judgment target |
|---|---|
| Rhythm and meter | Which recording has more varied, layered, syncopated, ambiguous, or difficult-to-predict temporal organization? |
| Harmony and tonal organization | Which has more varied, mobile, ambiguous, nonfunctional, or difficult-to-predict pitch organization? |
| Melody and voice-leading | Which has more varied, wide-ranging, ornamented, multi-voiced, or difficult-to-predict salient pitch motion? |
| Texture and arrangement | Which has more independent simultaneous streams, differentiated roles, entries/exits, counterpoint, and orchestration change? |
| Timbre and sound design | Which has more diverse, evolving, modulated, spatially active, or difficult-to-predict sound states? |
| Form and repetition | Which has more distinct, transformed, hierarchically organized, and developmentally varied material across the full recording? |
| Dynamics and expression | Which has more varied intensity, articulation, accent, phrase contour, and section-level expressive movement? |

These are seven estimands, not seven arbitrary feature totals. Tempo, chord count, instrument count, loudness, section count, spectral entropy, or any single detector output is prohibited as a direct substitute.

### 2.1 Excluded constructs

The system does not estimate:

- artistic quality;
- sophistication, intelligence, originality, or talent;
- performance difficulty;
- lyrical complexity;
- production quality;
- literal instrument, player, DAW-track, chord, or section counts from a stereo master;
- cultural importance;
- emotional depth.

## 3. Supported input domain

### 3.1 Asset admission

Version 1 accepts an asset only when:

- ASTERISK holds a recorded right to process the full audio and retain the permitted derived evidence;
- the asset is a complete single recording between 45 seconds and 12 minutes;
- music occupies at least 80% of eligible duration;
- it is a full master rather than a stem, podcast, DJ mix, medley, or album-side continuous mix;
- decoding and technical-quality checks pass;
- cryptographic hash, perceptual fingerprint, and asset relationships are stored;
- the file is not an unrecognized alternate encoding of an existing asset.

These are initial product policies, not definitions of music. They may expand only after new slices pass the locked evaluation.

### 3.2 Axis admission

Each axis makes its own support decision. Missing evidence is never converted to zero.

Examples:

- no supported pulse means grid-based syncopation features are excluded, not fabricated;
- insufficient pitched content makes harmony unavailable, not simple;
- unknown tuning disables functional-tonal features;
- unstable salient-pitch extraction can abstain melody while retaining timbre;
- clips and incomplete tracks cannot receive form scores;
- mono audio cannot receive spatial-motion features;
- corrupted or noise-dominated audio may be rejected entirely.

If more than two axes abstain, public status is `profile_not_supported`.

## 4. Evidence architecture

The system separates four layers:

1. **Technical observation:** decoding, duration, channels, clipping, codec, silence, noise, loudness, corruption.
2. **Musical evidence:** onsets, pitch distributions, pulse hypotheses, harmonic states, stream activity, timbre trajectories, recurrence, dynamics.
3. **Axis estimation:** seven independent latent rank predictions.
4. **Language:** literal explanations, sensory metaphors, and literary rephrasings grounded only in verified evidence.

The language layer never feeds back into scoring.

### 4.1 Feature record

Every production feature must return:

```text
(value, unit, validity, evidence_tier, uncertainty, reason_codes,
 extractor_version, source_scope, window, coverage)
```

Bare floats are rejected at the feature-store boundary.

### 4.2 Minimum feature families

| Axis | Required complementary evidence |
|---|---|
| Rhythm | per-second and pulse-normalized density; IOI/ratio entropy; reference and self-surprisal; multi-grid syncopation; pulse ambiguity; tempo/meter change; microtiming; layer independence; bar variation |
| Harmony | tuning fit; pitch-class distribution; harmonic-change rate; state/transition entropy; tonal ambiguity/motion; modulation; voice-leading cost; roughness/harmonicity; pitch-set recurrence |
| Melody | stable pitch coverage; event density; robust range; interval/contour entropy; reference/self-surprisal; motif recurrence/transformation; phrase irregularity; ornamentation; voice independence |
| Texture | texture posterior; perceptual-stream posterior; independence; entries/exits; role changes; register occupancy/overlap; soft instrument-family activity; section contrast; foreground handoffs |
| Timbre | embedding diversity; spectral distribution; timbral flux; transient diversity; harmonic/noise variation; modulation; effect-tail change; spatial motion; timbral recurrence/novelty |
| Form | multi-cue boundary salience; representation consensus; exact/transformed recurrence; effective segment families; transition entropy; hierarchy; long returns; development; novel-material share |
| Dynamics | momentary/short-term spread; EBU-style range where valid; macro contour; section contrast; crest behavior; accent variation; articulation; density-adjusted intensity; rendered-versus-musical intensity gap |

The complete implementation contracts remain governed by the versioned ASTERISK feature registry.

## 5. Human comparison model

### 5.1 Observations

For axis `a`, cohort `c`, assets `i` and `j`, and rater `r`, collect:

```text
yᵢⱼᵣ ∈ {i_more, j_more, about_same, cannot_judge}
```

`cannot_judge` is not a tie. A tie says the listener perceives similar complexity. `cannot_judge` says the task produced insufficient evidence for that listener.

### 5.2 Hierarchical Davidson model

Let `θᵢ,a,c` be the latent complexity of asset `i` for axis `a` in cohort `c`.

For each comparison, define positive item worths:

```text
uᵢᵣ = exp(λᵣ θᵢ,a,c + bᵣ·I(i shown left) + γᵀzᵢᵣ)
uⱼᵣ = exp(λᵣ θⱼ,a,c + bᵣ·I(j shown left) + γᵀzⱼᵣ)
```

where:

- `λᵣ > 0` is rater discrimination/reliability;
- `bᵣ` is rater-specific side/order bias;
- `z` contains preregistered familiarity and presentation covariates, not artist popularity or demographic stereotypes;
- `νᵣ ≥ 0` controls tie tendency.

The Davidson probabilities are:

```text
D = uᵢᵣ + uⱼᵣ + νᵣ√(uᵢᵣuⱼᵣ)

P(i_more)    = uᵢᵣ / D
P(j_more)    = uⱼᵣ / D
P(about_same)= νᵣ√(uᵢᵣuⱼᵣ) / D
```

The Davidson model extends Bradley–Terry comparisons to ties. Pairwise models require diagnostics because independence, exchangeability, and a single latent scale can fail in practice. [Diagnostic framework for the Bradley–Terry model, JRSS-A](https://rss.onlinelibrary.wiley.com/doi/full/10.1111/rssa.12959) [Davidson paired-comparison model record](https://ecommons.cornell.edu/entities/publication/0310dfb1-2649-4695-851c-4d6523e531f7)

### 5.3 Cannot-judge model

Define `sᵢⱼᵣ=1` when the rater supplies a usable comparison and `0` for `cannot_judge`.

Model:

```text
logit P(sᵢⱼᵣ=1) = κ₀ + κ₁ familiarityᵢᵣ + κ₂ familiarityⱼᵣ
                    + κ₃ playback_completion + κ₄ technical_quality
                    + κ₅ axis_evidence + rater_effect
```

If response availability depends strongly on unobserved perceived complexity even after these terms, labels are missing-not-at-random. ASTERISK must run sensitivity analyses under plausible selection effects. If rank conclusions materially change, that cohort/slice is unsupported.

### 5.4 Identifiability constraints

Latent ranks are only identifiable up to a location and, with rater discrimination, a scale transformation. Impose:

```text
Σᵢ wᵢ θᵢ,a,c = 0
geometric_mean(λᵣ) = 1
Σᵣ bᵣ = 0
```

Additional requirements:

- the item comparison graph is connected within every public cohort/axis;
- every annotation batch connects to shared anchors;
- every rater sees randomized left/right order;
- graph bridges link musical-condition clusters;
- disconnected subgraphs are never placed on one scale;
- near-perfect separation is handled with regularization/priors and reported;
- graph degree and spectral connectivity are selected by pilot simulation, not convenience.

Without a connected comparison graph, relative locations are not identified. [Paired-comparison model guidance](https://reflector.vtti.ad.vt.edu/cran/web/packages/rasch/vignettes/paired-comparisons.html)

### 5.5 Heterogeneity and dimensionality

Fit and compare:

- declared cohort-specific models;
- rater random-effects models;
- latent-class or mixture models where preregistered;
- multidimensional challengers.

Reject a single-axis interpretation when:

- residual intransitivity exceeds simulated model expectations;
- stable rater clusters reverse large portions of the ranking;
- posterior predictive checks fail;
- one-dimensional fit is materially worse than a reproducible multidimensional model;
- the rubric is interpreted as quality, busyness, difficulty, or familiarity.

The remedy is to split or redefine the axis, not average incompatible judgments.

## 6. Comparison experiment design

### 6.1 Random backbone before active sampling

Begin with a preregistered randomized connected graph containing:

- within-condition comparisons;
- cross-condition bridge comparisons;
- anchor pairs;
- repeated pairs;
- reversed-order pairs;
- near-ties;
- clear differences;
- full-track form comparisons in a dedicated task.

Active sampling begins only after this backbone exists. Every adaptively selected pair stores its conditional selection probability and the observed history on which selection was based. Adaptive selection is ignorable only when the next pair is chosen from information already observed—not from its unobserved response. Training reports both the ordinary fit and a propensity-weighted sensitivity fit when pair inclusion depends strongly on observed track or rater covariates. Positivity is mandatory: no supported region may have zero or near-zero probability of selection. Final public evaluation uses a separately randomized held-out comparison set, so active-learning selection cannot inflate results.

### 6.2 Rater design

Recruit separately:

- intended general listeners;
- trained musicians/producers;
- style-familiar panels for deliberately supported repertoires;
- research-screened music-color synesthetes only for the separate sensory research track.

Collect stimulus-specific familiarity. Years of musical training are not a substitute for familiarity with a musical tradition.

### 6.3 Pilot and power simulation

The pilot estimates:

- tie and cannot-judge rates;
- rater discrimination and bias distributions;
- latent effect-size distribution;
- within-rater repeatability;
- graph connectivity requirements;
- cohort and slice variance;
- label cost and fatigue.

Then simulate the complete hierarchical data-generating process under those estimates. Increase tracks, graph degree, raters, and repeated labels until all are true:

- at least 90% of reference items have a 90% posterior score interval no wider than 18 public points;
- each supported slice meets the same target or receives its own stated wider policy;
- rank recovery and interval coverage remain stable under plausible rater and missingness perturbations;
- reference-CDF resampling moves the median score by no more than 2 points and the 95th percentile by no more than 5;
- power is at least 0.90 for preregistered minimum meaningful effects after multiplicity control.

The final label count is the result of this simulation. Planning ranges are not evidence of adequacy.

## 7. Audio prediction model

### 7.1 Axis model

For valid feature vector `x` and missingness/evidence vector `m`:

```text
qₐ(x,m) = fₐ(x,m)
```

Train one model per axis to minimize weighted negative log-likelihood of the held-in pairwise outcomes after replacing latent item worths with predicted `qₐ` values.

Begin with:

- regularized generalized additive models;
- monotonic constraints only where a causal/definitional relation is defensible;
- gradient-boosted pairwise rankers as challengers;
- general audio embeddings only as ablated challenger features.

The model may not use artist identity, popularity, engagement, label, release success, or genre label as predictors of core complexity.

### 7.2 Split rules

Group before splitting:

- original, remaster, edit, remix, instrumental, karaoke, live, and stem relations;
- alternate encodings and perceptual duplicates;
- artist;
- production family where identifiable;
- public-dataset duplicates;
- closely related covers when arrangement leakage is plausible.

Use four non-overlapping corpora:

1. development/training;
2. model-selection validation;
3. interval calibration;
4. locked release challenge.

No calibration or challenge labels influence feature selection, hyperparameters, thresholds, or equivalence margins.

## 8. Public score construction

### 8.1 Frozen weighted reference distribution

Let the frozen reference corpus for axis `a` contain `N` valid predictions `qₖ` and prespecified catalog-representation weights `wₖ > 0`. Normalize the weights so `Σₖwₖ=N`; this makes the finite-reference smoothing invariant to an arbitrary rescaling of the weights.

Define the smoothed weighted mid-distribution score:

```text
Sₐ(q) = 100 × [0.5 + Σₖ wₖ{I(qₖ < q) + 0.5I(qₖ = q)}] / (N + 1)
```

This avoids presenting an exact 0 or 100 from a finite corpus. The mapping is monotone and fixed for a score version.

A score of 70 means the model estimate is above approximately 70% of the declared weighted reference corpus for that axis. It does not mean 70% objectively complex.

### 8.2 Reference weights

Weights are frozen before outcomes are inspected and target the declared catalog population across:

- musical-condition slices;
- duration;
- production type;
- era/region where metadata is reliable;
- live/studio and mono/stereo;
- technical quality.

Cap extreme weights and publish effective sample size:

```text
N_eff = (Σwₖ)² / Σwₖ²
```

If effective sample size is inadequate for an axis or slice, the percentile scale is unsupported.

### 8.3 Score versioning

The following create a new semantic score version:

- changed estimand/rubric;
- changed feature meaning;
- changed model weights;
- changed reference assets or weights;
- changed percentile mapping;
- changed abstention policy that materially alters accepted inputs.

Old scores remain reproducible from the recorded model, feature, reference, and policy versions.

## 9. Uncertainty and abstention

### 9.1 Sources of uncertainty

Intervals must reflect:

- human-label uncertainty in `θ`;
- finite training data;
- model/feature uncertainty;
- reference-corpus sampling;
- detector missingness and ambiguity;
- allowed audio-encoding variation.

### 9.2 Calibration procedure

Use an untouched recording-family-separated calibration set. For calibration asset `i`, calculate a nonconformity score from the distance between model prediction and held-out latent target, incorporating target uncertainty through posterior draws or a conservative residual definition.

For nominal coverage `1−α`, use the finite-sample split-conformal order statistic:

```text
k = ceil((n_cal + 1)(1 − α))
q̂ = kth smallest calibration nonconformity score
```

Construct the interval in latent space, then transform both endpoints through the fixed monotone reference mapping `Sₐ`.

Split conformal gives a finite-sample marginal coverage guarantee under exchangeability and a fixed prediction rule; it does not automatically guarantee conditional coverage for every genre, culture, or musical condition. Non-exchangeability weakens that guarantee. [Oliveira et al., JMLR 2024](https://jmlr.org/papers/v25/23-1553.html)

Therefore ASTERISK must:

- group calibration by recording family;
- use Mondrian/group-conditional calibration for prespecified supported slices where sample size permits;
- report empirical slice coverage;
- abstain from slices without enough calibration evidence;
- monitor distribution drift after launch;
- recalibrate or version the model when exchangeability is no longer credible.

### 9.3 Abstention rule

Return no axis score when any is true:

- required evidence invalid;
- axis-specific OOD score exceeds its locked threshold;
- 90% public interval width exceeds 30 points;
- conformal slice coverage failed;
- sensitivity analysis shows missing-not-at-random labels could reverse conclusions;
- the input violates asset/axis scope;
- a required model or rights dependency is unavailable.

Intervals 19–30 points may be shown only as `lower_confidence`. Intervals no wider than 18 points are eligible for normal display if all other gates pass.

## 10. Evaluation statistics

### 10.1 Unit of inference

The independent resampling unit is the recording family, not individual pair judgments. Confidence intervals use cluster bootstrap or a hierarchical model that preserves dependence among:

- repeated judgments by one rater;
- repeated appearances of one track;
- related versions of one recording;
- multiple transformations of one source.

### 10.2 Primary metrics

For each axis:

- held-out three-outcome negative log-likelihood;
- pairwise accuracy with ties handled by preregistered scoring;
- Brier score and reliability diagram for outcome probabilities;
- rank correlation with held-out latent panel ranks;
- human-human ceiling from disjoint panel halves;
- interval coverage and width;
- selective risk as abstention increases;
- counterfactual equivalence and sensitivity effects;
- performance and coverage by supported slice.

No single metric determines release.

### 10.3 Human ceiling

Randomly split qualified raters into two balanced panels, refit the full latent model on each, and measure:

- held-out pairwise agreement;
- rank correlation;
- interval overlap;
- disagreement by slice.

Repeat this panel split many times. The resulting distribution is the empirical human ceiling. The model target is expressed as recoverable performance above a baseline, not as a raw model-to-human ratio.

For the preregistered pairwise-accuracy metric, let `M` be model accuracy, `H` the median panel-to-panel accuracy, and `B` the strongest preregistered simple baseline on exactly the same held-out pairs. Define:

```text
ceiling_fraction = (M − B) / (H − B)
```

This quantity asks how much of the empirically recoverable improvement over baseline the model captures. A raw ratio `M/H` is prohibited because chance or baseline performance would receive misleading credit. If `H−B` is not reliably positive or is smaller than the preregistered stability margin, the construct is not sufficiently recoverable for a ceiling claim and the axis is withheld. Uncertainty for the fraction is obtained by recording-family cluster bootstrap, recomputing `M`, `H`, and `B` in every replicate.

### 10.4 Multiple testing

For a joint release, define one confirmatory family containing every overall and supported-slice hypothesis for every axis intended for that release. Control family-wise error at 0.05 using Holm's sequential procedure, or use a preregistered closed hierarchical gate that controls the same release-wide error rate. An axis may use its own family only when it is evaluated and claimed as a genuinely separate release; seven parallel axis-wise families do not count as joint error control. [Holm 1979](https://www.ime.usp.br/~abe/lista/pdf4R8xPVzCnX.pdf)

Exploratory analyses are labeled exploratory and do not authorize launch claims. New slices discovered after seeing results require a new locked evaluation.

## 11. Counterfactual proof obligations

### 11.1 Equivalence tests for invariance

For transformation `T`, define paired score change:

```text
Δᵢ,a,T = Sₐ(T(xᵢ)) − Sₐ(xᵢ)
```

For a preregistered practical-equivalence margin `εₐ,T`, test:

```text
H₀: E[Δ] ≤ −ε or E[Δ] ≥ +ε
H₁: −ε < E[Δ] < +ε
```

Use two one-sided tests or an equivalent confidence-interval procedure. Failure to detect a difference is not evidence of invariance. The TOST framework explicitly tests whether an effect lies inside prespecified equivalence bounds. [Lakens, equivalence testing](https://pmc.ncbi.nlm.nih.gov/articles/PMC5502906/)

Initial engineering margins:

- median change target: no more than 2 public points;
- equivalence margin for mean change: ±3 points;
- 95th-percentile absolute change: no more than 5 points.

Margins are locked before challenge results.

Required invariance transformations:

- gain;
- approved lossless resampling;
- approved codec/bitrate;
- channel swap;
- metadata/genre-label removal or change;
- global pitch transpose for equivariant/invariant axes;
- uniform tempo change for tempo-normalized organization;
- repeat pipeline run and hardware change.

### 11.2 Sensitivity tests

For a manipulation designed to change axis `a`:

- one-sided paired effect confidence interval must exceed zero after multiplicity control;
- at least 80% of pairs move in the preregistered direction;
- median target-axis movement is at least 8 points for clearly perceptible manipulations;
- non-target axes stay inside their equivalence bounds unless the intervention necessarily changes them.

Required manipulations include:

- remove syncopation while preserving event density;
- simplify harmonic motion while preserving rhythm/melody;
- add an independent countermelody;
- double all parts in unison;
- repeat one section across the entire track;
- shuffle section order;
- change instruments while preserving symbolic material;
- flatten rendered dynamics;
- add hiss, reverb, delay, clipping, or separation artifacts.

## 12. Quantitative release gates

All confidence bounds below use recording-family-level inference and multiplicity correction.

### 12.1 Construct gates

- panel split-half rank correlation lower 95% bound at least 0.80 overall;
- within-rater repeated-pair agreement lower bound at least 0.70 after ties;
- every declared supported slice split-half lower bound at least 0.65;
- posterior predictive checks do not show material unmodeled order, rater, or pair effects;
- axis remains distinguishable from quality, familiarity, tempo, loudness, event count, and neighboring axes.

### 12.2 Ranking gates

- pairwise accuracy lower 95% bound at least 5 percentage points above the strongest simple baseline;
- lower 95% confidence bound for `(M−B)/(H−B)` is at least 0.85 overall;
- lower 95% confidence bound for the same fraction is at least 0.75 in every supported slice;
- `H−B` is reliably positive and exceeds the preregistered stability margin overall and in every claimed slice;
- three-outcome log loss and Brier score improve over baseline;
- no performance is reported after deleting ties, cannot-judge responses, failed tracks, or difficult slices unless that exclusion was preregistered.

### 12.3 Calibration gates

- nominal 90% interval coverage is 87–93% overall;
- no supported slice under-covers by more than 5 points;
- at least 90% of normally displayed results have interval width no more than 18 points;
- public intervals wider than 30 points are always withheld;
- accepted predictions have at least 25% lower pairwise error than the unfiltered set;
- error decreases monotonically as abstention increases.

### 12.4 OOD and failure gates

- at least 95% of deliberately unsupported challenge assets are rejected or partially abstained;
- silence, speech, noise, stems, mixes, corrupted files, and unsupported tuning/rhythm cases never silently receive complete profiles;
- zero remains distinguishable from unavailable throughout storage and API layers.

### 12.5 Operations gates

- identical bytes/configuration produce identical stored scores;
- 99.5% of admitted shadow jobs complete without unhandled failure;
- standard four-minute track p95 completion under five minutes on specified production hardware;
- specialist path p95 under fifteen minutes;
- every result stores feature, extractor, model, reference, policy, and dependency versions;
- rights expiry/deletion passes end-to-end audit;
- exact component code, weight, training-data, and commercial-use decisions are approved.

## 13. Overall score decision

Version 1 has no overall score.

An overall score may be researched only if:

- holistic judgments are reliable;
- a common factor replicates across cohorts and held-out musical conditions;
- the model beats equal weighting and the best single-axis baseline;
- it adds recommendation value beyond the seven-dimensional vector;
- users do not interpret it as quality, status, or intelligence;
- uncertainty remains calibrated.

If these conditions fail, the seven-axis profile remains the finished product.

## 14. Sensory, color, taste, and literary language

Density is represented internally as a vector:

- event density;
- stream density;
- stream independence;
- harmonic density;
- spectral density;
- novelty density;
- mix saturation;
- structural density.

Controlled metaphor tags can include:

- texture: airy, porous, woven, braided, monolithic, velvety, glassy, granular, saturated;
- color: dark, bright, pale, deep, monochrome, multicolored, iridescent;
- space: open, crowded, narrow, wide, close, cavernous;
- motion: breathing, accumulating, dissolving, pulsing, circling, restless, suspended;
- optional flavor: dry, rich, tart, smoky, spiced, mellow.

Every tag stores evidence, blockers, confidence, literal paraphrase, locale, and lexicon version. Preference-laden terms such as sweet, bitter, beautiful, primitive, exotic, aggressive, or sophisticated are disabled by default.

Literary text is generated from approved evidence clauses. A language model may polish syntax but cannot add instruments, chords, meters, sections, emotions, intentions, or quality judgments.

Example:

> Several lines braid together as the sound changes color and breathes around them.

This is explicitly labeled metaphorical and is accompanied by the literal explanation:

> Several independent layers interlock while timbre and intensity change across the track.

## 15. Synesthesia research boundary

Distinguish:

- music-color synesthesia/chromesthesia: involuntary percept-like experiences;
- cross-modal correspondence: intuitive associations without literal perception;
- creative metaphor: deliberate description.

Music-color associations in non-synesthetes can be systematic and emotion-mediated, while synesthetes may show more individually consistent and distinctive mappings. [Palmer et al., PNAS 2013](https://doi.org/10.1073/pnas.1212562110) [Ward et al., Psychology of Music 2024](https://journals.sagepub.com/doi/full/10.1177/03057356241250020)

The opt-in research protocol uses:

- research-screened synesthete and matched control cohorts;
- repeated stimuli and delayed retest;
- separate reports of involuntary percept, intuitive association, and deliberate metaphor;
- device-aware CIELAB/CIELUV color capture, gradients, shape, texture, motion, and spatial response;
- controlled pitch, timbre, rhythm, density, orchestration, and dynamic manipulations;
- participant-specific mappings before cohort aggregation;
- cultural/locale replication.

ASTERISK does not diagnose synesthesia, publish a universal pitch-to-color wheel, or use synesthetic responses as complexity ground truth.

## 16. Technology policy

### 16.1 Reconciliation with the ASTERISK data-sources workbook

The attached `ASTERISK Music DNA Data Sources.xlsx` correctly marks instrumental complexity as **build it yourself**, but its note—"work it out from audio embeddings"—is incomplete and must not become the implementation rule.

Embeddings may enter only as benchmark or challenger features. They do not define any of the seven estimands, cannot replace human construct validation, and cannot by themselves provide interpretable evidence, calibrated uncertainty, invariance, or an auditable explanation. A black-box embedding model ships only if it beats transparent baselines on the locked evaluation while passing every shortcut, slice, rights, and abstention gate.

The workbook's provider rows are procurement leads rather than verified capabilities or permissions. Before use, ASTERISK must reverify current API access, commercial terms, model-weight and training-data rights, audio-processing permission, retention limits, and whether a provider accepts authorized full audio, previews, identifiers, or only customer-uploaded catalogs. ISRC remains useful for catalog matching, but it is not a unique recording-file key: remasters, edits, live versions, rereleases, and alternate encodes require recording-family relationships plus acoustic fingerprints.

Third-party mood, energy, tempo, instrument, lyric, or crowd tags may enrich other Music DNA dimensions or support OOD checks. None is complexity ground truth, and no provider label is allowed to leak into the locked human-comparison evaluation.

### 16.2 Component policy

Approved starting core:

- librosa for deterministic baselines and recurrence evidence;
- pyloudnorm for EBU-style loudness evidence;
- ASTERISK-owned feature, ranking, interval, and abstention models;
- an exact legally approved decoder/FFmpeg configuration.

Conditional research candidates:

- Beat This! for beat/downbeat inference; its repository states MIT code/weights while warning about training-file rights that users must assess. [Beat This!](https://github.com/CPJKU/beat_this)
- Basic Pitch for isolated or high-quality stem evidence; its documentation says it works best on one instrument at a time. [Basic Pitch](https://github.com/spotify/basic-pitch/blob/main/README.md?plain=1)
- Demucs for conditional separation, never mandatory; the original Meta repository is archived. [Demucs](https://github.com/facebookresearch/demucs)
- YAMNet/AudioSet only for broad event/OOD evidence, never instrument count. [AudioSet](https://research.google.com/audioset/)
- MSAF and structure models as challengers, not structure truth.

Blocked until separately cleared:

- Essentia AGPL/non-commercial/proprietary combinations that do not match the deployment; [Essentia licensing](https://essentia.upf.edu/licensing_information.html)
- madmom non-commercial model artifacts; [madmom](https://github.com/CPJKU/madmom)
- any model without an affirmative commercial weight/training-data decision;
- scraped or unauthorized streaming/previews.

Apple Music playback/previews are not assumed analysis sources under current developer terms. [Apple Developer Program License Agreement](https://developer.apple.com/support/terms/apple-developer-program-license-agreement/)

## 17. API contract

```json
{
  "asset_id": "ast_asset_...",
  "scope": "full_master",
  "status": "complete_with_abstentions",
  "model_version": "complexity-4.0.0",
  "reference_version": "global-1.0",
  "policy_version": "complexity-policy-1.0",
  "profile": {
    "rhythm_meter": {
      "score": 78,
      "interval_90": [71, 84],
      "status": "complete",
      "support": "validated",
      "literal_evidence": ["bar patterns change frequently", "two periodicities persist"]
    },
    "harmony_tonality": {
      "score": null,
      "interval_90": null,
      "status": "insufficient_evidence",
      "support": "tuning_unsupported",
      "literal_evidence": []
    }
  },
  "overall_score": null,
  "sensory_language": {
    "metaphorical": true,
    "tags": ["braided", "iridescent", "breathing"],
    "summary": "Several lines braid together as the sound changes color and breathes around them."
  }
}
```

## 18. Build plan

### Weeks 1–2: lock the estimands and rights

- sign product use/prohibited-use policy;
- secure full-track rights route;
- freeze v1 axis rubrics and admission rules;
- establish recording-family identity graph;
- create component/model license register;
- preregister pilot, metrics, multiplicity families, and equivalence margins.

**Stop if:** full-track rights, panel recruitment, or prohibited-use alignment fails.

### Weeks 3–5: deterministic measurement laboratory

- build ingest, hashes, fingerprints, QC, scope router, and feature store;
- implement full-mix features and validity masks;
- create controlled audio/symbolic interventions;
- establish deterministic rerun and codec tests;
- benchmark latency/cost.

**Pass if:** the same input/configuration is reproducible and known corruptions route correctly.

### Weeks 6–9: construct pilot and detector bake-off

- run wording interviews;
- collect randomized connected pairwise graphs with ties, skips, repeats, and order reversals;
- estimate hierarchical Davidson and selection models;
- run power/graph simulations;
- evaluate specialist detectors only by downstream error reduction;
- run synesthesia/cross-modal feasibility research separately.

**Pass if:** at least five axes show stable, discriminable constructs; all seven must pass before a seven-axis public launch.

### Weeks 10–11: transparent axis models

- train simple baselines and interpretable rankers;
- audit leakage and group splits;
- fit preliminary interval/abstention models;
- run ablations, counterfactual equivalence, and sensitivity tests.

**Pass if:** models beat simple proxies and react correctly to controlled manipulations.

### Weeks 12–13: alpha go/no-go

- deliver human reliability/noise ceilings;
- locked mathematical design and expansion budget;
- supported/unsupported slice report;
- rights/license and privacy report;
- cost/latency report;
- six-month corpus, calibration, shadow, and beta plan.

**Proceed only if:** construct validity, rights, ranking performance, uncertainty, robustness, slice coverage, and operational viability are all simultaneously credible.

## 19. Kill conditions

Stop or redesign if:

1. Pairwise graphs are disconnected or unstable.
2. Rater heterogeneity invalidates a one-dimensional axis.
3. Cannot-judge selection materially changes ranks.
4. Audio models do not beat simple proxies.
5. Randomized held-out performance is weaker than actively sampled performance.
6. Conformal coverage fails or supported slices are under-calibrated.
7. Equivalence tests fail for codec, gain, metadata, tempo, or transpose invariances.
8. Noise, loudness, BPM, genre, or source count remains a shortcut.
9. Reference weighting produces inadequate effective sample size or unstable percentiles.
10. Required model/data/audio rights are unavailable.
11. Product requirements demand one universal score or use for artist ranking, compensation, or eligibility.

## 20. Defensible launch claim

> ASTERISK analyzes authorized full-track recordings across seven defined dimensions of musical organization. Scores are estimates for a documented reference population and catalog, include uncertainty, and may be withheld when evidence or validation is insufficient. The profile describes the recording; it does not judge artistic quality or performance difficulty.

## 21. Final recommendation

Fund the 90-day research alpha, not an immediate production build. The mathematical design is now complete enough to falsify. The alpha's purpose is to determine whether the human constructs are identifiable, whether the audio models recover them, and whether uncertainty and abstention make errors controllable.

If the gates pass, continue to the larger rights-cleared corpus, calibration set, locked challenge, shadow run, and private beta. If they fail, do not hide the failure with a black-box embedding or an attractive overall number.

The system works only by being precise about what it knows, what population it represents, and when it must say no.

## 22. Core references

See `docs/REFERENCES.md` for the full list with the location in the code where each is used.
