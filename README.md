# ASTERISK synesthesia — Music Complexity Identifier

Seven independent, uncertainty-calibrated complexity axes for authorized
full-track recordings, with explicit abstention. There is no overall
complexity score.

| Axis | Key |
|---|---|
| Rhythm and meter | `rhythm_meter` |
| Harmony and tonal organization | `harmony_tonality` |
| Melody and voice-leading | `melody_voice_leading` |
| Texture and arrangement | `texture_arrangement` |
| Timbre and sound design | `timbre_sound_design` |
| Form and repetition | `form_repetition` |
| Dynamics and expression | `dynamics_expression` |

A score of 70 means the model's estimate is above about 70% of the declared,
weighted reference corpus for that axis, for a named listener population. It
does not mean "70% complex", and it never judges quality or difficulty.

- Governing specification: [`docs/SPEC.md`](docs/SPEC.md) (v4.0)
- Choices made where the spec is open, with sources: [`docs/DECISIONS.md`](docs/DECISIONS.md)
- References and where each is used: [`docs/REFERENCES.md`](docs/REFERENCES.md)
- Pilot annotation protocol: [`docs/ANNOTATION_PROTOCOL.md`](docs/ANNOTATION_PROTOCOL.md)
- Preregistration template: [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md)
- Component licence register: [`docs/LICENSE_REGISTER.md`](docs/LICENSE_REGISTER.md)

## Status

This is the **research-alpha build** (spec §18, weeks 1–11 engineering). The
measurement laboratory, statistical models, calibration, abstention,
counterfactual tests, release gates and API contract are implemented and
tested. **No human comparison data exist yet**, so no axis model is trained on
real judgements: without a bundle, every axis returns `dependency_unavailable`,
and bundles trained on simulated panels are always marked `research_only`.

First end-to-end run (`scripts/audio_lab_demo.py`, 240 synthetic tracks,
simulated listeners whose latent is each piece's design setting): challenge
rank correlation with the simulated latent was 0.84 harmony, 0.61 rhythm,
0.40 form, 0.38 texture, 0.25 dynamics, 0.13 melody and −0.25 timbre, with
median intervals of 72–99 points. Every axis was withheld and the profile
status was `profile_not_supported`
([`examples/sample_profile_abstained.json`](examples/sample_profile_abstained.json)).
That is the intended behaviour at this data size, and it shows which
extractors need work before the human pilot (melody, timbre, dynamics).

Read open issue **O-01** in `docs/DECISIONS.md` before preregistering: the
18- and 30-point interval rules imply very high model–human agreement.

## Layout

```
src/asterisk_complexity/
  axes.py                 seven estimands, rubrics, excluded constructs
  policy/                 locked thresholds (JSON, hashed into every result)
  audio.py                decoding, technical observation, fingerprints
  admission.py            rights registry, asset admission, duplicate detection
  features/               evidence layer: record contract + one module per axis
  comparisons/            Davidson model, cannot-judge/MNAR, graph design, power simulation
  model/                  P-spline axis ranker, baselines, recording-family splits
  scoring/                reference map S_a, conformal intervals, OOD, abstention rule
  evaluation/             metrics, human ceiling, Holm/TOST, counterfactuals, release gates
  language/               evidence-gated sensory lexicon and clause composer
  lab/                    symbolic music generator, interventions, audio transforms, simulated panels
  profile.py              end-to-end profile → API contract
  train.py                train / calibrate / challenge evaluation for a release
  cli.py                  command line
tests/                    unit, pipeline and statistical tests
scripts/audio_lab_demo.py end-to-end demo on synthetic audio with simulated listeners
```

## Install

```bash
pip install -e ".[dev]"
```

## Use

Extract the evidence layer for a recording:

```bash
asterisk-complexity features track.wav
```

Produce a profile (the API contract of spec §17). Rights must be declared;
without a bundle every axis abstains:

```bash
asterisk-complexity analyze track.wav --asset-id ast_asset_001 --rights-granted --bundle path/to/bundle
```

Choose a comparison design by simulation (spec §6.3):

```bash
asterisk-complexity design-sim --items 300 600 --degrees 10 20 40 --raters-per-pair 1 2 4
```

Render the controlled intervention set (spec §11.2) for listening checks:

```bash
asterisk-complexity lab-render --out lab_out --n 4
```

Exercise training, calibration and the release gates on a simulated panel:

```bash
asterisk-complexity train-sim --out runs/sim --items 600
```

Run the tests:

```bash
pytest
```

## Web app

A FastAPI app (`web/`), deployable on Vercel as is (`[tool.vercel]` in
`pyproject.toml`, limits and schedules in `vercel.json`).

- **`/` — "Which song is more complex?"** One player, no sign-in. A search
  bar ("Type in your favorite song"), a + to upload an MP3, and the catalog's
  top 100 as song cards. Pick one, then play A and B (8 s each, 45 s for
  Shape) and tap *A*, *Same*, *B* or *Don't know*, with an optional "why" box.
  Collection follows `docs/ANNOTATION_PROTOCOL.md`: the picked song's side is
  randomised and logged, titles stay hidden until the answer is in (then the
  songs are credited), every third round pairs two pool songs (within-split or
  bridge) so the comparison graph stays connected, ~5% exact and ~5% reversed
  repeats, and each answer logs listening time, playback share, seeks,
  replays, glitches, familiarity and how often the player asked what the
  part means. A "?" beside each part explains it in plain words (shown on
  its own the first time it comes up). New players start with Beat and
  Loud / soft; Tune and Parts open after 10 answers, the rest after 25. Uploaded songs are measured once and kept
  as numbers only; their audio is deleted and never played to anyone else.
- **`/try` — check a song.** The browser decodes the file and resamples it to
  22.05 kHz, uploads it to a private bucket with a short-lived signed URL;
  it is analysed once and deleted. Without a database, a mono excerpt of up
  to ~99 s goes in the request body (4.5 MB limit) instead.

### One database

Every song, tap and trained model lives in one Supabase project (schema in
`supabase/migrations/`). Players are anonymous: an id kept on their device.

- **Songs** come from Jamendo's free Creative Commons catalog. Each is
  admitted, measured once, grouped with other versions of the same recording
  (audio fingerprint) and credited (title, artist, licence) in the game.
- **Grow** (`/api/cron/grow`, every 30 min) adds songs until there are
  `TARGET_SONGS`.
- **Train** (`/api/cron/train`, daily) fits every part with enough taps and
  gates it; a passing part is used by `/try` at once.

| Variable | What |
|---|---|
| `SUPABASE_URL` | the project URL |
| `SUPABASE_SECRET_KEY` | the project's secret key (server only) |
| `JAMENDO_CLIENT_ID` | free, from devportal.jamendo.com |
| `CRON_SECRET` | 16+ random characters; guards the two scheduled routes |
| `TARGET_SONGS` | optional, default 400 |

**Stems** (`docs/STEMS_PLAN.md`): ASTERISK's built-in stem splitter. A worker
splits songs into drums, bass, vocals and other (Demucs), checks each stem and
stores only the measurements. Songs checked on `/try` get a full-song score at
once, then a second score with the stem evidence a few minutes later. Pool songs
are measured too, and training adds stem features per part only where they help
on validation songs (decisions D-22, D-23). Song checks only wait for stems
while the worker has reported in within 30 minutes (`/api/health` shows
`stems_worker`). Two ways to run it:

- **GitHub's runners (works now, free for this public repository):**
  `.github/workflows/stems.yml` runs every 30 minutes, does up to 25 minutes of
  work, then waits up to 10 minutes for new song checks. Add the repository
  secrets `SUPABASE_URL` and `SUPABASE_SECRET_KEY` (Settings, Secrets and
  variables, Actions; the same values as in Vercel). Song checks then get their
  stems score within about half an hour.
- **Always on, as a Vercel Daemon (public beta)**, once this is added to
  `vercel.json` and the project accepts it:

```json
"daemons": { "stems": { "root": "./", "entrypoint": "stems.Dockerfile", "instances": { "iad1": 1 } } }
```

Anywhere else, with the two Supabase variables set:

```bash
pip install -e ".[stems]"
python worker/stems_pilot.py --catalog 20   # timing and checks first
python worker/stems_worker.py               # or: docker build -f stems.Dockerfile .
```

Run locally (SQLite and a folder instead of Supabase):

```bash
pip install -e ".[dev]" uvicorn
ASTERISK_DATA_DIR=./data uvicorn web.app:app --reload
```

API: `GET /api/game/songs`, `POST /api/game/taps`, `GET /api/game/progress`,
`GET /api/health`, `POST /api/upload-target`, `POST /api/analyze`,
`POST /api/analyze-direct`; schema at `/api/docs`. The full rubric wording is
in `asterisk_complexity.axes.RUBRICS`; the game shows a plain-words version.

## What happens to an input

1. **Admission** — recorded rights, full master, 45 s–12 min, ≥80% music,
   technical QC, SHA-256 and perceptual fingerprint, no undeclared alternate
   encodings.
2. **Evidence** — every feature is a typed record with value, unit, validity,
   evidence tier, uncertainty, reason codes, extractor version, scope, window
   and coverage. Missing evidence is `null` with a reason, never 0.
3. **Axis support** — each axis decides on its own (tuning, pitched content,
   stable pitch, full track, required features).
4. **Estimate** — additive P-spline model trained on the Davidson likelihood
   of human pairwise judgements.
5. **Interval** — split-conformal radius from an untouched,
   recording-family-separated calibration set, mapped through the frozen
   reference distribution.
6. **Abstention** — OOD, interval width (>30 withheld, 19–30
   `lower_confidence`), slice calibration, MNAR sensitivity, scope, and
   dependencies.
7. **Language** — literal evidence phrases from the model's centred feature
   contributions; metaphor tags only from scored axes and density
   percentiles, labelled `metaphorical: true`.
