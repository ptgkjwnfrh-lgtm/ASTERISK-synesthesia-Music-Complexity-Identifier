"""Stem evidence (spec §16.2: source separation is conditional, never mandatory).

A song is split into drums, bass, vocals and other. Each stem is checked; the
existing extractors then run on the matching stem and their model inputs are
kept as *separate* features named ``stem_<stem>.<feature>``. Full-mix features
are untouched. A stem that fails its checks yields no stem features (never a
guessed value), and the model falls back on the full mix. Whether stem
features are used at all is decided per axis on validation data
(``choose_stem_axes``), never on the challenge set. Plan: ``docs/STEMS_PLAN.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .audio import Audio
from .axes import Axis
from .features import AXIS_FEATURES

STEM_VERSION = "stems-1.0"
STEMS = ("drums", "bass", "other", "vocals")

# Which stem carries the evidence for which axis. Sounds, Shape and Loud/soft
# have no single matching stem and keep full-mix evidence only.
AXIS_STEMS: dict[Axis, tuple[str, ...]] = {
    Axis.RHYTHM_METER: ("drums",),
    Axis.MELODY_VOICE_LEADING: ("vocals",),
    Axis.HARMONY_TONALITY: ("bass", "other"),   # analysed as one mix
}
# Texture uses all four stems through new activity features.
TEXTURE_STEM_FEATURES = ("stem_activity.active_count_mean", "stem_activity.entries_exits_rate",
                         "stem_activity.independence")

# Checks (locked with STEM_VERSION)
EMPTY_SHARE_DB = -30.0        # a stem quieter than this share of the total is "empty" (e.g. no vocals)
MAX_RESIDUAL_DB = -15.0       # mix minus the sum of stems, relative to the mix
ACTIVE_REL_DB = -35.0         # a stem is "playing" in a frame above this level relative to its own peak
FRAME_S = 0.5


class Separator(Protocol):
    name: str

    def separate(self, audio: Audio) -> dict[str, np.ndarray]:
        """(channels, samples) per stem name, at ``audio.sr``."""


def stem_name(stem: str, feature: str) -> str:
    return f"stem_{stem}.{feature}"


def stem_feature_names(axis: Axis) -> tuple[str, ...]:
    """Model inputs an axis gains from stems (empty for axes without a stem)."""
    if axis is Axis.TEXTURE_ARRANGEMENT:
        return TEXTURE_STEM_FEATURES
    stems = AXIS_STEMS.get(axis)
    if not stems:
        return ()
    return tuple(stem_name("+".join(stems), f) for f in AXIS_FEATURES[axis])


@dataclass
class StemResult:
    model: str
    version: str = STEM_VERSION
    checks: dict = field(default_factory=dict)
    passed: list[str] = field(default_factory=list)
    features: dict[str, float | None] = field(default_factory=dict)
    seconds: float | None = None

    def to_row(self, song_id: str) -> dict:
        return {"song_id": song_id, "model": self.model, "version": self.version, "checks": self.checks,
                "passed": self.passed, "features": self.features, "seconds": self.seconds}


# --------------------------------------------------------------------------- checks


def _db(x: float) -> float:
    return float(10 * np.log10(max(x, 1e-12)))


def check_stems(mix: np.ndarray, stems: dict[str, np.ndarray]) -> tuple[dict, list[str]]:
    """Loudness share per stem, empty stems, and how well the stems add back up
    to the mix. Returns ``(checks, stems that passed)``."""
    n = min([mix.shape[-1]] + [s.shape[-1] for s in stems.values()])
    mix = mix[..., :n]
    energy = {k: float(np.mean(np.square(v[..., :n]))) for k, v in stems.items()}
    total = sum(energy.values())
    residual = mix - sum(v[..., :n] for v in stems.values())
    residual_db = _db(float(np.mean(np.square(residual)))) - _db(float(np.mean(np.square(mix))))
    checks = {"residual_db": round(residual_db, 2), "stems": {}}
    passed = []
    for k, e in energy.items():
        share = _db(e) - _db(total)
        reasons = []
        if share < EMPTY_SHARE_DB:
            reasons.append("stem_empty")
        if residual_db > MAX_RESIDUAL_DB:
            reasons.append("stems_do_not_add_up")
        checks["stems"][k] = {"share_db": round(share, 2), "ok": not reasons, "reasons": reasons}
        if not reasons:
            passed.append(k)
    return checks, passed


# --------------------------------------------------------------------------- features


def _activity(stems: dict[str, np.ndarray], sr: int) -> np.ndarray:
    """(n_stems, frames) boolean: stem playing in each 0.5 s frame."""
    hop = int(FRAME_S * sr)
    rows = []
    for k in STEMS:
        if k not in stems:
            continue
        m = stems[k].mean(axis=0) if stems[k].ndim == 2 else stems[k]
        f = len(m) // hop
        if f == 0:
            return np.zeros((0, 0), bool)
        rms = np.sqrt(np.mean(np.square(m[: f * hop].reshape(f, hop)), axis=1))
        peak = rms.max()
        rows.append(rms > peak * 10 ** (ACTIVE_REL_DB / 20) if peak > 0 else np.zeros(f, bool))
    return np.array(rows, bool)


def activity_features(stems: dict[str, np.ndarray], sr: int) -> dict[str, float | None]:
    """Parts: how many stems play at once, how often they come and go, and
    how independently they switch."""
    act = _activity(stems, sr)
    names = TEXTURE_STEM_FEATURES
    if act.size == 0 or act.shape[1] < 8 or act.shape[0] < 2:
        return dict.fromkeys(names)
    minutes = act.shape[1] * FRAME_S / 60
    changes = np.abs(np.diff(act.astype(int), axis=1)).sum()
    corr = []
    for i in range(act.shape[0]):
        for j in range(i + 1, act.shape[0]):
            a, b = act[i].astype(float), act[j].astype(float)
            if a.std() > 0 and b.std() > 0:
                corr.append(abs(float(np.corrcoef(a, b)[0, 1])))
    return {names[0]: float(act.sum(axis=0).mean()), names[1]: float(changes / minutes),
            names[2]: (1.0 - float(np.mean(corr))) if corr else None}


def stem_features(audio: Audio, stems: dict[str, np.ndarray], passed: list[str]) -> dict[str, float | None]:
    """Run each axis extractor on its stem(s). Features of a failed stem are None."""
    from .features import EXTRACTORS
    from .features.context import AnalysisContext

    out: dict[str, float | None] = {}
    for axis, use in AXIS_STEMS.items():
        names = stem_feature_names(axis)
        if not all(s in passed for s in use):
            out.update(dict.fromkeys(names))
            continue
        x = sum(stems[s] for s in use)
        a = Audio(stereo=np.ascontiguousarray(x, dtype=np.float32), sr=audio.sr, source_sr=audio.source_sr,
                  source_channels=audio.source_channels, sha256=f"{audio.sha256}:{'+'.join(use)}")
        try:
            recs = {r.name: r for r in EXTRACTORS[axis](AnalysisContext(a))}
        except Exception:  # noqa: BLE001 — a failed stem analysis is missing evidence, not an error
            recs = {}
        for f, n in zip(AXIS_FEATURES[axis], names):
            r = recs.get(f)
            out[n] = float(r.value) if r is not None and r.validity and r.value is not None and np.isfinite(r.value) else None
    out.update(activity_features({k: v for k, v in stems.items() if k in passed}, audio.sr)
               if len(passed) >= 2 else dict.fromkeys(TEXTURE_STEM_FEATURES))
    return out


def analyse(audio: Audio, separator: Separator) -> StemResult:
    import time

    t0 = time.time()
    stems = separator.separate(audio)
    checks, passed = check_stems(audio.stereo, stems)
    feats = stem_features(audio, stems, passed)
    return StemResult(separator.name, checks=checks, passed=passed, features=feats, seconds=round(time.time() - t0, 1))


# --------------------------------------------------------------------------- Demucs


class DemucsSeparator:
    """Demucs 4-stem separation on CPU or GPU (``pip install demucs``). The
    model name and package version are recorded with every result."""

    def __init__(self, model: str = "htdemucs", device: str | None = None, shifts: int = 0):
        import demucs
        import torch
        from demucs.pretrained import get_model

        self.model = get_model(model)
        self.model.eval()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        if self.device == "cpu":
            import os

            torch.set_num_threads(max(1, os.cpu_count() or 1))
        self.shifts = shifts
        self.name = f"demucs-{getattr(demucs, '__version__', '?')}:{model}"

    CHUNK_S = 60.0     # songs are split a minute at a time, so memory stays flat for long songs
    OVERLAP_S = 2.0    # cross-faded between chunks

    def _chunk(self, x: np.ndarray, sr_in: int) -> np.ndarray:
        import librosa
        import torch
        from demucs.apply import apply_model

        sr_m = self.model.samplerate
        y = librosa.resample(x, orig_sr=sr_in, target_sr=sr_m, res_type="soxr_hq") if sr_in != sr_m else x
        wav = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
        ref = wav.mean(0)
        mu, sd = ref.mean(), ref.std() + 1e-8
        with torch.no_grad():
            out = apply_model(self.model, ((wav - mu) / sd)[None], device=self.device, shifts=self.shifts,
                              split=True, overlap=0.25, progress=False)[0]
        out = (out * sd + mu).cpu().numpy()
        if sr_m != sr_in:
            out = librosa.resample(out, orig_sr=sr_m, target_sr=sr_in, res_type="soxr_hq")
        return out[..., : x.shape[1]].astype(np.float32)

    def separate(self, audio: Audio) -> dict[str, np.ndarray]:
        x = audio.stereo if audio.stereo.shape[0] == 2 else np.repeat(audio.stereo[:1], 2, axis=0)
        n, sr = x.shape[1], audio.sr
        chunk, ov = int(self.CHUNK_S * sr), int(self.OVERLAP_S * sr)
        out = np.zeros((len(self.model.sources), 2, n), np.float32)
        start = 0
        while start < n:
            lo, hi = max(0, start - ov), min(n, start + chunk)
            part = self._chunk(x[:, lo:hi], sr)
            if lo < start:  # cross-fade the overlap with the previous chunk
                k = start - lo
                ramp = np.linspace(0.0, 1.0, k, dtype=np.float32)
                out[..., lo:start] = out[..., lo:start] * (1 - ramp) + part[..., :k] * ramp
                part = part[..., k:]
            out[..., start:hi] = part
            start = hi
        res = {}
        for k, name in enumerate(self.model.sources):
            res[name] = out[k] if audio.stereo.shape[0] == 2 else out[k].mean(axis=0, keepdims=True)
        return res


# --------------------------------------------------------------------------- choosing, on validation only


def validation_nll(X: np.ndarray, names: list[str], comps, corpus: np.ndarray, axis: Axis) -> float | None:
    """Three-outcome log loss on validation–validation judgements of a model
    fitted on train–train judgements."""
    from .comparisons.davidson import Outcome
    from .evaluation.metrics import davidson_probs, three_outcome_nll
    from .model.ranker import fit_axis_model
    from .model.splits import Corpus
    from .train import _reindex

    m_tr, m_val = corpus == Corpus.TRAIN.value, corpus == Corpus.VALIDATION.value
    c_tr, idx_tr = _reindex(comps, m_tr)
    c_val, idx_val = _reindex(comps, m_val)
    use = c_val.outcome != Outcome.CANNOT_JUDGE
    if len(c_tr) == 0 or not use.any():
        return None
    model = fit_axis_model(axis.value, X[idx_tr], names, c_tr)
    c_use = c_val.subset(use)
    P = davidson_probs(model.raw_q(X[idx_val]), c_use, model.beta0, model.log_nu)
    return float(three_outcome_nll(P, c_use.outcome))


MIN_STEM_COVERAGE = 0.5      # share of training songs that must have stem features
MIN_NLL_GAIN = 0.01          # relative improvement in validation log loss needed to keep stems


def choose_stem_axes(sc, stem_features_by_id: dict[str, dict]) -> dict[str, dict]:
    """Per axis: does adding stem features lower validation log loss enough?
    Decision rule fixed here (MIN_STEM_COVERAGE, MIN_NLL_GAIN) before any data."""
    from .model.splits import Corpus

    out = {}
    train_ids = [i for i, c in zip(sc.item_ids, sc.corpus) if c == Corpus.TRAIN.value]
    for axis in Axis:
        extra = list(stem_feature_names(axis))
        ad = sc.axes.get(axis)
        if not extra or ad is None:
            continue
        covered = [i for i in train_ids if any(stem_features_by_id.get(i, {}).get(n) is not None for n in extra)]
        cov = len(covered) / max(len(train_ids), 1)
        row = {"coverage": round(cov, 3), "use": False}
        if cov < MIN_STEM_COVERAGE:
            row["reason"] = "not_enough_stems"
            out[axis.value] = row
            continue
        base_names = list(ad.feature_names or AXIS_FEATURES[axis])
        S = np.array([[np.nan if stem_features_by_id.get(i, {}).get(n) is None else stem_features_by_id[i][n]
                       for n in extra] for i in sc.item_ids], float)
        try:
            base = validation_nll(ad.X, base_names, ad.comps, sc.corpus, axis)
            with_stems = validation_nll(np.hstack([ad.X, S]), base_names + extra, ad.comps, sc.corpus, axis)
        except Exception as e:  # noqa: BLE001 — too little data to fit either model
            row["reason"] = f"fit_failed:{type(e).__name__}"
            out[axis.value] = row
            continue
        row.update(base_nll=base, stem_nll=with_stems)
        if base is None or with_stems is None:
            row["reason"] = "no_validation_judgements"
        else:
            row["use"] = with_stems < base * (1 - MIN_NLL_GAIN)
            row["reason"] = "helps" if row["use"] else "no_gain"
        out[axis.value] = row
    return out


def add_stem_features(sc, stem_features_by_id: dict[str, dict], axes: list[str]) -> None:
    """Append stem columns to the chosen axes of a studio corpus, in place."""
    from .train import AxisData

    for a in axes:
        axis = Axis(a)
        ad = sc.axes.get(axis)
        extra = list(stem_feature_names(axis))
        if ad is None or not extra:
            continue
        S = np.array([[np.nan if stem_features_by_id.get(i, {}).get(n) is None else stem_features_by_id[i][n]
                       for n in extra] for i in sc.item_ids], float)
        sc.axes[axis] = AxisData(np.hstack([ad.X, S]), ad.comps, ad.n_raters,
                                 list(ad.feature_names or AXIS_FEATURES[axis]) + extra)
