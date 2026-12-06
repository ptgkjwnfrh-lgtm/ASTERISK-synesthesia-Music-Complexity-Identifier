# Component and model licence register (spec §16)

Status of every third-party component the code imports or may import. Licence
terms must be re-verified from the source before a commercial release; this
table is a working register, not legal advice.

| Component | Used for | Licence (as published) | Status |
|---|---|---|---|
| librosa | STFT, CQT, onsets, beats, pYIN, chroma, HPSS, recurrence | ISC | Approved core (spec §16.2) |
| pyloudnorm | BS.1770 K-weighting filters | MIT | Approved core |
| NumPy, SciPy | numerics, optimisation | BSD-3-Clause | In use |
| scikit-learn | NMF, k-means, Ledoit–Wolf | BSD-3-Clause | In use |
| python-soundfile / libsndfile | decoding | BSD-3-Clause / LGPL-2.1 | In use; decoder version recorded per result |
| soxr (via librosa) | resampling | LGPL-2.1 | In use |
| FFmpeg | codec round-trip tests only | LGPL/GPL depending on build | Test-only; production decoder configuration still to be approved |
| Beat This! | beat/downbeat (challenger) | MIT code/weights; training-data rights to assess | Not integrated — conditional |
| Basic Pitch | multi-f0 on cleared stems | Apache-2.0 | Not integrated — conditional |
| Demucs | optional separation (stems worker only, `htdemucs`) | MIT; original repo archived; weights fetched at build time | In use, worker only (D-22); pin `demucs==4.1.0` and record model name per result |
| PyTorch | Demucs runtime (worker only) | BSD-3-Clause | In use, worker only |
| YAMNet / AudioSet | OOD / music-fraction evidence | Apache-2.0 model; AudioSet CC-BY | Not integrated — conditional; would replace the D-13 proxy |
| MSAF | structure challenger | MIT | Not integrated — conditional |
| Essentia | — | AGPL / commercial | **Blocked** unless deployment licence matches |
| madmom models | — | non-commercial model files | **Blocked** |

No model weights, scraped audio, or streaming previews are included in this
repository.
