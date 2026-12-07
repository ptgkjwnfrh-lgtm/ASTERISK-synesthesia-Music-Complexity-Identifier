# Stems plan

Status: steps 1–2 built and running inside the product as a Vercel Daemon
(`src/asterisk_complexity/stems.py`, `worker/`, `stems.Dockerfile`, decisions
D-22 and D-23); songs checked on `/try` are scored again with stems; step 3 not
built. Spec §16.2 already allows source separation
(Demucs) as *conditional, never mandatory* evidence. This plan says how to add
it without breaking anything the spec or `docs/ANNOTATION_PROTOCOL.md` relies on.

## In one line

Split each song into drums, bass, vocals and everything else; first use the
pieces to **measure** songs better, then (later) let players **hear** one piece
on its own.

## What stems can and cannot do

| Can | Cannot |
|---|---|
| Give cleaner evidence for Beat (drums), Tune (vocals), Chords (bass + other) | Say how complex anything is: that still comes only from people |
| Let a player hear "just the drums" | Help Sounds, Shape or Loud / soft much: no single stem matches them |
| Replace weak proxies (e.g. `voice_independence`, see `features/melody.py`) with a multi-pitch read of a clean part | Be trusted blindly: separation leaks and adds artefacts |

## Step 1 — Separate songs, privately (no player sees anything)

- **Tool:** Demucs, 4-stem model (`htdemucs`). MIT licence; the original
  repository is archived, so pin an exact version and its weights, record both
  in `LICENSE_REGISTER.md` and every result's provenance.
- **Where it runs:** not in the web function (minutes per song, too heavy).
  A separate worker that reads the song table, separates one song at a time and
  writes back. Candidates: a Vercel Daemon (Docker worker, CPU), or a rented
  GPU machine run in batches. Time per song is measured in a pilot of ~20
  songs before choosing.
- **What is kept:** only the measurements (step 2). Stem audio is deleted after
  measuring. Nothing is stored for playback until step 3.
- **Quality check per song** (saved with the song): loudness share of each stem,
  "empty" stems (e.g. instrumental → no vocals), and leakage between stems.
  A stem that fails is marked unusable; it never gets a made-up value.
- **New table** `stems`: song id, model + version, checks, which stems passed,
  measured at.

## Step 2 — Measure the parts (measuring side only)

- Run the existing extractors on the matching stem, as **new, separate
  features** with `SourceScope.STEM` (e.g. onset and syncopation features on
  drums, melody features on vocals, harmony features on bass + other, and
  Basic Pitch multi-pitch for voice independence). Full-mix features stay
  as they are.
- New extractor version, so old and new results are never mixed silently.
- When separation failed or was not run (e.g. a song checked on `/try`), the
  stem features are `None` and the model works from the full-mix features as
  today. A test must show the model handles this.
- **Keep them only if they help.** Train each part twice, with and without
  stem features, on the same human answers. Stem features stay only where
  they improve agreement with people on held-out songs and pass the same
  release gates (spec §12). Otherwise they are dropped for that part.
- Robustness: spec §11.2 already lists "separation artefacts" among the audio
  transforms the model must survive; add the stem path to those tests.

## Step 3 — "Solo" button in the game (later)

Only after step 2 and once the game has steady players.

- **Which parts:** Beat → drums, Tune → vocals, Chords → bass + other. No
  solo for Sounds, Shape or Loud / soft.
- **Which songs:** only songs whose licence allows changes (Creative Commons
  licences without "ND") and whose stems passed the checks. Uploaded songs
  never get a solo (their audio is not kept).
- **Stored for playback:** the one needed stem per song, compressed, private
  bucket, short-lived signed links.
- **Kept apart in the data:** a solo answer is a different question ("the
  drums alone" ≠ "the drums in the song"). Logged as its own condition
  (`extra.solo`, prompt version `plain-2-solo`).
- **Randomised:** on eligible rounds the Solo button appears at random
  (e.g. half the time), so we can measure whether it changes answers.
- **Used in training only if it agrees:** train on full-song answers as now;
  test whether solo answers rank songs the same way (equivalence test, spec
  §11.1). Merge only if they agree; otherwise keep solo answers as a separate
  study.

## Costs and decisions needed

1. **Where the worker runs:** a Vercel Daemon on CPU (D-23). On the Hobby
   plan daemons are limited to 2 GiB / 1 vCPU and a monthly quota; when the
   quota runs out the worker stops until the next month, and song checks then
   keep their full-song score only.
2. **Storage for step 3:** one compressed stem per song for ~400 songs is a
   few GB. That is above Supabase's free storage allowance, so step 3 needs a
   paid Supabase plan (or a smaller solo pool). Steps 1–2 store no audio.
3. **Non-commercial licences:** some catalog songs are "NC"
   (non-commercial). If the game is ever part of something paid, those songs
   must be dropped from the pool, with or without stems.

## Pilot result (generated test music, 4 CPU cores)

About 0.44 × song length for separation plus measuring: roughly 1.8 minutes
for a 4-minute song. 400 songs ≈ 12 hours on one ordinary 4-core machine, once;
new songs after that take a couple of minutes each. A GPU is not needed at this
size. Re-run `python worker/stems_pilot.py --catalog 20` on real catalog songs
before relying on the stem checks.

## Order of work

1. Pilot: separate 20 pool songs, time it, look at the checks.
2. Worker + `stems` table + checks (step 1).
3. Stem features + with/without training comparison (step 2).
4. Decide per part whether stem features stay.
5. Only then: Solo button experiment (step 3).
