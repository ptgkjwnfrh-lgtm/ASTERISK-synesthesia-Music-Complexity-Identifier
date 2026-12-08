# Design decisions and gap-fills

The specification (`docs/SPEC.md`, v4.0) is the governing document. Where it
leaves a choice open, or where a literal reading would break the mathematics,
the decision taken in code is recorded here, with its reasoning and the
published work it rests on. A decision is open to change only through a new
policy or score version (spec §8.3).

| ID | Topic | Where |
|----|-------|-------|
| D-01 | Feature record contract enforced at construction | `features/record.py` |
| D-02 | Identifiability by reparametrisation, not penalties | `comparisons/davidson.py` |
| D-03 | Rater side bias: global effect plus zero-sum deviations | `comparisons/davidson.py` |
| D-04 | Uncertainty for human latents: Laplace approximation | `comparisons/davidson.py` |
| D-05 | Syncopation on polyphonic audio: accent-weighted LHL | `features/rhythm.py` |
| D-06 | Form without detected boundaries: fixed-block analysis | `features/form.py` |
| D-07 | Conformal target uncertainty: one posterior draw per item | `scoring/conformal.py` |
| D-08 | Family-level conformal unit: random sub-sample | `scoring/conformal.py` |
| D-09 | MNAR sensitivity: δ-adjusted multiple imputation | `comparisons/cannot_judge.py` |
| D-10 | Axis model: P-spline GAM under the Davidson likelihood | `model/ranker.py` |
| D-11 | Latent scale alignment on the validation corpus | `model/ranker.py` |
| D-12 | OOD score: Ledoit–Wolf Mahalanobis distance | `scoring/abstention.py` |
| D-13 | Music-fraction admission check: declared proxy | `audio.py` |
| D-14 | Duplicate and alternate-encoding detection | `audio.py`, `admission.py` |
| D-15 | `profile_not_supported` withholds every axis score | `profile.py` |
| D-16 | Reference weight capping and effective sample size | `scoring/reference.py` |
| D-17 | Active sampling with a positivity floor | `comparisons/graph.py` |
| D-18 | Language: clause grammar and the polish guard | `language/` |
| D-19 | Unavailable model-dependent evidence is reported, not approximated | features |
| D-20 | Release labelling: `research_only` until gates pass on human data | `profile.py`, `train.py` |
| D-21 | Spectral flatness band-limited for codec invariance | `features/timbre.py` |
| D-22 | Stem evidence: separate features, kept per axis only if validation log loss improves | `stems.py` |
| D-23 | Built-in stem splitter: an always-on worker; song checks scored again with stems | `worker/`, `stems.Dockerfile` |
| O-01 | **Open:** the interval-width rules imply very high model–human agreement | policy |

---

### D-01 Feature record contract
`FeatureRecord.__post_init__` refuses a valid record without a finite value,
an invalid record that carries any value (so "missing" can never become 0), an
invalid record without a reason code, and a missing unit. `FeatureSet.add`
refuses anything that is not a `FeatureRecord`. This makes spec §4.1 ("bare
floats are rejected") and §3.2 ("missing evidence is never converted to zero")
properties of the type, not conventions.

### D-02 Identifiability
The constraints of spec §5.4 (Σ w θ = 0, geometric mean λ = 1) are imposed by
optimising raw vectors and projecting (θ = θ_raw − wᵀθ_raw, log λ centred).
The likelihood is therefore evaluated only on the identified subspace, the
constraints hold to machine precision (see `tests/test_statistics.py`), and the
Gaussian prior on the raw vector keeps the flat null direction bounded. Weak
Gaussian priors also regularise near-perfect separation, as §5.4 requires;
the fit reports `separation_regularised` when estimates approach the prior
scale.

### D-03 Side bias
Spec §5.4 lists Σ b_r = 0. Taken literally this forces the population-average
left/first bias to zero. With randomised presentation order a population-wide
order effect is identified by the data (it is a fixed effect estimable from
left-choice rates, as in the order-effect extensions of Bradley–Terry models
discussed by Davidson & Beaver, *Biometrics* 33, 1977), and suppressing it
would bias every rater's θ contribution. The implementation keeps the spirit of
the constraint: b_r = β₀ + δ_r with Σ δ_r = 0. β₀ is reported; if it is
material, presentation should be audited.

### D-04 Human-latent uncertainty
Posterior uncertainty for θ uses the Laplace approximation: the inverse of the
finite-difference Hessian of the negative log posterior (built from the exact
analytic gradient) at the mode, pushed through the centring projection.
Posterior draws for conformal calibration (spec §9.2) are Gaussian draws from
that approximation. A full MCMC fit (e.g. Stan) is the planned challenger once
real pilot data exist; Laplace intervals were checked for coverage in
simulation (`tests/test_statistics.py::test_laplace_intervals_roughly_calibrated`).

### D-05 Syncopation on full mixes
The Longuet-Higgins & Lee (1984) measure is defined on monophonic onset/rest
patterns. On a full mix almost every subdivision carries an onset (hi-hats,
pads), so the binary measure collapses to 0 (observed during testing). The
implementation uses accent strength from the onset envelope at each grid
point: a weak position g followed by a stronger position h contributes
max(0, s_g − s_h)·(w_h − w_g). With binary strengths this reduces to LHL. The
weighting follows the general idea of graded metrical-salience models such as
the weighted note-to-beat distance and metrical-weight families compared by
Gómez, Melvin, Rappaport & Toussaint (2005, *Bridges*) and Fitch & Rosenfeld
(2007, *Music Perception* 25(1)). Duple and triple subdivision grids are both
evaluated and the better-fitting grid is reported ("multi-grid", spec §4.2).

### D-06 Form without detected boundaries
If multi-cue consensus finds fewer than two sections in a full track, that is
evidence of homogeneous form rather than missing evidence. The track is then
analysed as fixed 8 s blocks, so repeated material is measured as one family
with high exact recurrence, and the record carries `fixed_block_segmentation`.
Clips and incomplete tracks still receive no form evidence (spec §3.2).

### D-07 Target uncertainty in conformal calibration
Spec §9.2 allows "posterior draws or a conservative residual". Two modes are
implemented. Default `posterior_draw`: each calibration item is scored against
one draw of its human latent θ from the posterior, so the radius covers a
target distributed like the human posterior. `conservative`: the per-item
(1 − α/2) quantile of |q̂ − θ_d| over draws. In simulation the conservative
mode, combined with the family maximum, gave ≈98% empirical coverage for a
nominal 90%, which fails the 87–93% coverage gate (spec §12.3) by
over-coverage. The posterior-draw mode gave 87.7% in the same simulation.

### D-08 Conformal unit
Exchangeability is assumed at the recording-family level (spec §10.1). One
nonconformity score per family is used, either a randomly sub-sampled member
(default; the single-subsample construction of Dunn, Wasserman & Ramdas,
"Distribution-free prediction sets for two-layer hierarchical models", *JASA*
2023) or the family maximum (more conservative). Mondrian slices with fewer
than `mondrian_min_group_size` calibration families are reported as
`slice_uncalibrated` instead of borrowing the marginal quantile.

### D-09 Missing-not-at-random sensitivity
Spec §5.3 asks for sensitivity analyses under plausible selection effects.
Skipped comparisons are multiply imputed from the fitted Davidson
probabilities after a δ-adjustment (the tipping-point approach of Carpenter &
Kenward, *Multiple Imputation and its Application*, Wiley 2013; Little & Rubin,
*Statistical Analysis with Missing Data*, 3rd ed., 2019), under two mechanisms:
skips on close pairs (tie-enriched) and skips that favour the more complex item.
The ranking is refitted (Rubin's rules point estimate) and compared with the
complete-case fit by Kendall τ and top-decile overlap. τ < 0.90 or Jaccard <
0.60 at any tested δ marks the cohort `mnar_sensitive`. The thresholds are
engineering defaults to be preregistered.

### D-10 Axis model
Spec §7.1 names regularised GAMs as the starting point. The model is an
additive P-spline model (cubic B-splines on percentile-scaled features with a
second-difference penalty; Eilers & Marx, *Statistical Science* 11(2), 1996),
plus a coefficient on each feature's missingness indicator, trained directly on
the Davidson likelihood of human outcomes with θ replaced by q(x). Missing
values are median-imputed *inside the model only*; whether the axis may be
scored at all is decided by the support rules, separately. Monotone
constraints are opt-in per feature through sign-bounded coefficient
increments. Names containing artist, popularity, engagement, label, release,
genre, stream or chart are refused as predictors.

### D-11 Latent scale alignment
Model q and human θ share a scale only approximately (θ is identified through
the λ constraint). An affine map a + b·q is fitted by least squares against
validation-corpus θ, never against calibration or challenge data (spec §7.2).

### D-12 OOD
Axis-specific Mahalanobis distance of the standardised, median-imputed valid
feature vector under a Ledoit–Wolf shrinkage covariance (Ledoit & Wolf,
*J. Multivariate Analysis* 88(2), 2004) fitted on training items. The locked
threshold is the 99th percentile on validation items. Gate §12.4 (≥95%
rejection of deliberately unsupported challenge assets) must be measured on a
dedicated unsupported set before release.

### D-13 Music-fraction admission
Spec §3.1 requires ≥80% music. Without a cleared audio-event model, a declared
proxy after Scheirer & Slaney (*ICASSP* 1997) is used: 4 Hz syllabic
modulation energy, low-energy-frame share, and spectral tonality, per 3 s
window. It is labelled `scheirer_slaney_proxy_v1` in every result and is
designed to be replaced by a cleared classifier (spec §16.2) without changing
the admission contract.

### D-14 Duplicates and alternate encodings
Exact duplicates by SHA-256 of the file bytes; perceptual duplicates by
Haitsma & Kalker (*ISMIR* 2002) 32-bit sub-fingerprints with their published
bit-error-rate threshold of 0.35. A perceptual match is admitted only when it
was declared a member of the same recording family; otherwise it is rejected
as an `unrecognized_alternate_encoding` (spec §3.1).

### D-15 Profile not supported
When more than two axes abstain the public status is `profile_not_supported`
(spec §3.2). The spec does not say whether the remaining axis scores are still
shown. They are withheld (score and interval null, reason code added), because
a partial profile under that status would be read as a complete one.

### D-16 Reference weights
Weights are normalised to Σ w = N (spec §8.1), trimmed at `cap_multiple ×
mean` with proportional redistribution until stable (weight trimming in the
sense of Potter, *Proc. ASA Survey Research Methods Section*, 1990), and Kish's
(1965) effective sample size is reported. The public map S(q) is invariant to
rescaling the weights (tested).

### D-17 Active sampling
Pairs are drawn with probability proportional to a softmax of
p(1 − p)·Var(θ_i − θ_j), computed only from observed history, mixed with a
uniform floor so every candidate keeps probability ≥ floor/|candidates|
(positivity, spec §6.1). Selection probabilities are returned for storage and
for inverse-probability weighting through `Comparisons.weight`.

### D-18 Language
The summary is assembled only from approved clauses: the strongest tag gives
the main clause, others attach as approved verb phrases ("… as the sound
changes color and breathes around them"). At most one tag per family
(texture, color, space, motion, flavor). `verify_polish` rejects any later
polished text that adds instruments, chords, meters, sections, emotions,
intentions or quality words, or uses a disabled term.

### D-19 Model-dependent evidence
Reference-corpus surprisal, instrument-family activity and a texture posterior
need models or corpora that are not yet cleared. They are emitted as invalid
records with reason codes (`no_reference_corpus_model`, `model_not_cleared`),
never approximated by a different quantity under the same name.

### D-20 Research labelling
A bundle is `research_only` unless all seven axes pass every release gate on
locked challenge data. Axis entries carry `support: "research_only"` until
their gates pass. Bundles trained on simulated panels are always research
only.

### D-21 Spectral flatness and codec invariance
The feature-level invariance pre-check (`scripts/invariance_check.py`) showed
full-band spectral flatness moving 47% under a 44.1 kHz resampling round trip
and 75% under 192 kbit/s MP3, because near-empty bins close to Nyquist dominate
the geometric mean. Flatness is now computed over 50 Hz–8 kHz with a floor 80
dB below each frame's peak (relative change after the fix: < 0.1%). The same
check shows that the phase-vocoder transpose and time-stretch used in the lab
decorrelate the stereo channels, so `spatial_motion` is not expected to be
invariant under those two lab transforms; a production transpose/tempo test
should use a stereo-coherent shifter.

### D-22 Stem evidence

Spec §16.2 allows source separation only as conditional evidence. Stems
(Demucs, 4 sources) are checked per song (share of total energy above −30 dB;
stems summing back to the mix within −15 dB) and failed stems give missing
features, never values. Stem features are new model inputs named
`stem_<stem>.<feature>`; full-mix features are unchanged, so a model can always
fall back. Stems feed Beat (drums), Tune (vocals), Chords (bass + other) and
Parts (activity of all four); Sounds, Shape and Loud/soft have no matching stem.
Whether an axis uses them is decided before the release fit by one fixed rule:
at least half the training songs have stem features, and adding them lowers
three-outcome log loss on validation–validation judgements by at least 1%
(model fitted on train–train only). The challenge set is never consulted, so
the choice cannot inflate the locked evaluation. Songs checked on `/try` are
not separated in the request (too slow); the stems worker scores them again
with stem evidence afterwards (D-23). Plan and order of work: `docs/STEMS_PLAN.md`.

### D-23 Built-in stem splitter

The stems worker runs inside the product as a Vercel Daemon (`daemons.stems` in
`vercel.json`, image `stems.Dockerfile`, one CPU instance, 2 GiB), so ASTERISK
splits songs itself instead of relying on a machine run by hand. Order of work:
song checks from `/try` first, then pool songs without a current measurement.
A song check is scored at once from the full mix as before; its upload is kept
in the private bucket, the worker splits it, scores it again with the stem
features (`analyze(..., stem_features=…)`), stores that result in `checks` and
deletes the audio. A check not finished within 3 hours is dropped and its audio
deleted by the `grow` schedule. Long songs are separated a minute at a time
(2 s cross-fade) so memory stays flat. Whether stem features change a score is
still decided by D-22: a model only reads them for parts where they helped on
validation songs. `ASTERISK_STEMS=0` turns the song-check path off. Song checks
wait for stems only while the worker has reported in (`worker_beats`) within 30
minutes, so a stopped worker never leaves a check waiting. Status: the image
builds and runs at 1 vCPU / 2 GiB (a 3-minute song in about 5 minutes); the
Vercel project refused the `daemons` entry on its first deployments, so it is
left out of `vercel.json` until the project accepts it (README, Stems). Until
then the same worker runs in batches on GitHub's runners
(`.github/workflows/stems.yml`: every 30 minutes, 25 minutes of work, up to 10
minutes waiting for song checks; 4 CPUs, about 0.44 × song length per song).
The freshness window for song checks is 45 minutes to cover the gap between
batches.

---

## O-01 (open) Interval-width rules versus achievable agreement

The width rules in spec §6.3 and §9.3 (18 points for normal display, 30 for
lower-confidence) are percentile-point widths. If model predictions q and
human latents θ are roughly jointly normal with correlation ρ, and q is
calibrated to θ, the 90% interval at the middle of the reference distribution
is

    width ≈ 100 · [2Φ(1.645 · √(1 − ρ²) / ρ) − 1]  percentile points.

Width ≤ 18 at the median needs ρ ≳ 0.99; width ≤ 30 needs ρ ≳ 0.97, and that
is agreement with a *precisely estimated* human θ, whose own uncertainty
enters the calibration residual. For comparison, the construct gate (§12.1)
accepts a human split-half rank correlation of 0.80. In simulation with a
model–human Spearman of 0.94, the median width was about 30 points.

Consequence: under the current policy most tracks near the middle of the
distribution are expected to be `lower_confidence` or withheld, and §6.3's
power target implies on the order of a hundred or more judgements per track per
axis. The policy file is unchanged. The owner should decide, before
preregistration, whether to keep these widths (and accept heavy abstention),
widen them, or report in a coarser unit (for example quintile bands). The
`design-sim` command gives the label budget for whichever choice is made.
