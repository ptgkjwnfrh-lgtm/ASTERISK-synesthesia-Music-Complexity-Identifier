# Preregistration template (spec §18, weeks 1–2)

Fill in, commit, and record the commit hash **before** any calibration or
challenge outcome is inspected. Any later change is a new version and needs a
new locked evaluation.

## 1. Estimands
- Rubric version per axis: `axes.py` at commit ______
- Declared reference population(s) / cohorts: ______
- Supported musical-condition slices (prespecified): ______

## 2. Data
- Corpus split salt (`model.splits.assign_corpora`): ______
- Split proportions: train __ / validation __ / calibration __ / challenge __
- Leakage relations used for recording families: ______
- Reference corpus and catalogue weights (frozen): file ______, sha256 ______

## 3. Comparison design
- Pilot estimates file (`comparisons.simulate.PilotEstimates`): ______
- Design chosen by `asterisk-complexity design-sim`: items __, degree __, raters/pair __
- Minimum meaningful effect (latent units): ______
- Active-sampling floor and temperature: ______

## 4. Metrics and scoring
- Tie scoring for pairwise accuracy: `argmax3` / `half_credit`
- Strongest simple baseline family: single signed feature chosen on validation
- Ceiling-fraction stability margin for H − B: ______
- Conformal nonconformity mode: `posterior_draw` / `conservative` (D-07)
- Family reduction: `subsample` / `max` (D-08)

## 5. Confirmatory family (spec §10.4)
List every hypothesis (axis × overall/slice × gate) in the single Holm family:
- ______

## 6. Equivalence margins and sensitivity thresholds (spec §11)
- Policy file: `policy/complexity-policy-1.0.json`, sha256 ______
- Per-transform margins if they differ from the defaults: ______

## 7. MNAR sensitivity (spec §5.3)
- δ grid: ______  Mechanisms: closeness / direction
- Materiality thresholds: Kendall τ < ______ or top-decile Jaccard < ______

## 8. Exclusions
Only these exclusions are permitted in reported performance: ______

## 9. Open decision O-01
Interval widths for normal / lower-confidence display: 18 / 30 (unchanged) or ______
