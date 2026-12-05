"""Pairwise-rating studio: from stored tracks and listener judgements to a
trained, gated bundle and a plain-language report.

Storage-agnostic: callers pass plain dicts (track metadata, feature values,
judgement records). Judgement records follow ``docs/ANNOTATION_PROTOCOL.md``:
``a`` is the recording presented first/left and ``b`` the second/right.

    {"rater": "sam", "axis": "rhythm_meter", "a": "<track id>", "b": "<track id>",
     "outcome": "a_more" | "b_more" | "about_same" | "cannot_judge",
     "pair_type": "within" | "bridge" | "repeat" | "reversed",
     "rt_ms": 41000, "play_a_s": 30.2, "play_b_s": 28.9, "knew_a": false, "knew_b": false}
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field

import numpy as np

from .audio import FINGERPRINT_MATCH_BER, fingerprint_ber
from .axes import RUBRICS, Axis
from .comparisons.davidson import Comparisons, Outcome
from .features import AXIS_FEATURES
from .model.splits import Corpus, assign_corpora
from .policy import Policy, load_policy

RUBRIC_VERSION = "rubric-1.0"
SPLIT_SALT = "studio-split-1"
OUTCOMES = {"a_more": Outcome.I_MORE, "b_more": Outcome.J_MORE, "about_same": Outcome.ABOUT_SAME,
            "cannot_judge": Outcome.CANNOT_JUDGE}
FP_SECONDS = 60.0
FP_FPS = 5512 / 64
DURATION_MATCH_S = 3.0

# Minimums below which an axis is not trained at all (the release gates are
# stricter still; these only stop the statistics from being meaningless).
MIN_TRACKS = 24
MIN_PER_SPLIT = 4
MIN_USABLE_JUDGEMENTS = 150
MIN_WITHIN = {Corpus.TRAIN: 40, Corpus.VALIDATION: 10, Corpus.CHALLENGE: 10}


# --------------------------------------------------------------------------- families


def pack_fingerprint(bits: np.ndarray) -> str:
    """First 60 s of a (frames, 32) bit fingerprint as base64 uint32 words."""
    b = np.asarray(bits[: int(FP_SECONDS * FP_FPS)], dtype=np.uint8)
    words = np.packbits(b, axis=1, bitorder="little").view("<u4").ravel()
    return base64.b64encode(words.tobytes()).decode()


def unpack_fingerprint(s: str) -> np.ndarray:
    words = np.frombuffer(base64.b64decode(s), dtype="<u4")
    return np.unpackbits(words.view(np.uint8).reshape(-1, 4), axis=1, bitorder="little")


def match_family(fp: str, duration_s: float, candidates: list[dict]) -> str | None:
    """Family of an existing track that is an alternate encoding of this one
    (Haitsma–Kalker BER below 0.35 on the first minute, duration within 3 s)."""
    a = unpack_fingerprint(fp)
    for c in candidates:
        if not c.get("fingerprint") or abs(float(c.get("duration_s", 0)) - duration_s) > DURATION_MATCH_S:
            continue
        if fingerprint_ber(a, unpack_fingerprint(c["fingerprint"])) < FINGERPRINT_MATCH_BER:
            return c.get("family") or c["id"]
    return None


def split_of(family: str, salt: str = SPLIT_SALT) -> str:
    return assign_corpora({"x": family}, salt=salt)["x"].value


# --------------------------------------------------------------------------- corpus


@dataclass
class Track:
    id: str
    family: str
    features: dict[str, float | None]


@dataclass
class StudioCorpus:
    item_ids: list[str]
    families: np.ndarray
    corpus: np.ndarray
    raters: list[str]
    axes: dict[Axis, "object"] = field(default_factory=dict)   # Axis -> AxisData
    counts: dict[str, dict] = field(default_factory=dict)


def build_corpus(tracks: list[Track], judgements: list[dict], *, salt: str = SPLIT_SALT) -> StudioCorpus:
    from .train import AxisData

    ids = [t.id for t in tracks]
    index = {t: k for k, t in enumerate(ids)}
    families = np.array([t.family or t.id for t in tracks])
    corpus = np.array([split_of(f, salt) for f in families])
    raters = sorted({str(j.get("rater", "")) for j in judgements if j.get("rater")})
    r_index = {r: k for k, r in enumerate(raters)}
    sc = StudioCorpus(ids, families, corpus, raters)
    for axis in Axis:
        names = list(AXIS_FEATURES[axis])
        X = np.full((len(tracks), len(names)), np.nan)
        for k, t in enumerate(tracks):
            for m, nm in enumerate(names):
                v = t.features.get(nm)
                if v is not None and np.isfinite(v):
                    X[k, m] = float(v)
        rows = [j for j in judgements if j.get("axis") == axis.value and j.get("a") in index and j.get("b") in index
                and j.get("a") != j.get("b") and j.get("outcome") in OUTCOMES and j.get("rater") in r_index]
        if not rows:
            sc.counts[axis.value] = {"judgements": 0, "usable": 0, "raters": 0, "tracks_rated": 0}
            continue
        I = np.array([index[j["a"]] for j in rows])
        J = np.array([index[j["b"]] for j in rows])
        R = np.array([r_index[j["rater"]] for j in rows])
        Y = np.array([int(OUTCOMES[j["outcome"]]) for j in rows])
        comps = Comparisons(I, J, R, Y, np.ones(len(rows), bool))
        sc.axes[axis] = AxisData(X, comps, len(raters), names)
        usable = Y != Outcome.CANNOT_JUDGE
        sc.counts[axis.value] = {
            "judgements": len(rows), "usable": int(usable.sum()), "raters": int(len(np.unique(R))),
            "tracks_rated": int(len(np.unique(np.concatenate([I, J])))),
            "cannot_judge_share": float(np.mean(~usable)),
            "tie_share": float(np.mean(Y[usable] == Outcome.ABOUT_SAME)) if usable.any() else None,
        }
    return sc


def readiness(sc: StudioCorpus, axis: Axis) -> dict:
    """Whether an axis has enough data to train at all, and what is missing."""
    need: list[str] = []
    ad = sc.axes.get(axis)
    n_tracks = len(sc.item_ids)
    if n_tracks < MIN_TRACKS:
        need.append(f"at least {MIN_TRACKS} tracks in the library (now {n_tracks})")
    for c in Corpus:
        k = int(np.sum(sc.corpus == c.value))
        if k < MIN_PER_SPLIT:
            need.append(f"at least {MIN_PER_SPLIT} tracks in the {c.value} split (now {k})")
    if ad is None:
        need.append(f"at least {MIN_USABLE_JUDGEMENTS} usable judgements (now 0)")
        return {"ready": False, "need": need}
    c = ad.comps
    usable = c.outcome != Outcome.CANNOT_JUDGE
    if usable.sum() < MIN_USABLE_JUDGEMENTS:
        need.append(f"at least {MIN_USABLE_JUDGEMENTS} usable judgements (now {int(usable.sum())})")
    for split, k_min in MIN_WITHIN.items():
        m = sc.corpus == split.value
        k = int(np.sum(m[c.i] & m[c.j] & usable))
        if k < k_min:
            need.append(f"at least {k_min} judgements between two {split.value} tracks (now {k})")
    return {"ready": not need, "need": need}


def train_studio(sc: StudioCorpus, policy: Policy | None = None, *, axes=None, seed: int = 0,
                 model_version: str = "complexity-4.0.0", reference_version: str = "studio-1.0"):
    """Train every ready axis. Returns ``(bundle_or_None, report)``."""
    from .train import TrainingCorpus, train_release

    policy = policy or load_policy()
    wanted = [Axis(a) for a in axes] if axes else list(Axis)
    ready = {a: readiness(sc, a) for a in wanted}
    trainable = {a: sc.axes[a] for a in wanted if ready[a]["ready"]}
    report: dict = {"tracks": len(sc.item_ids), "raters": len(sc.raters),
                    "splits": {c.value: int(np.sum(sc.corpus == c.value)) for c in Corpus},
                    "counts": sc.counts, "readiness": {a.value: r for a, r in ready.items()}, "axes": {},
                    "release": None}
    if not trainable:
        return None, report
    tc = TrainingCorpus(sc.item_ids, sc.families, sc.corpus, trainable)
    kw = {"ceiling_splits": 10, "n_boot": 200}
    if len(sc.raters) < 2:
        kw["ceiling_splits"] = 0
    bundle, rep = train_release(tc, policy, model_version=model_version, reference_version=reference_version,
                                seed=seed, **kw)
    report["axes"] = rep["axes"]
    report["release"] = rep["release"]
    return bundle, report


# --------------------------------------------------------------------------- reporting

GATE_LABELS = {
    "construct.split_half_rank": "Listeners agree with each other",
    "construct.repeat_agreement": "Listeners repeat their own answers",
    "construct.slice_split_half": "Listeners agree within each music group",
    "construct.posterior_predictive": "Listener model fits the answers",
    "construct.distinct_from_quality_familiarity_proxies": "Not just measuring quality or familiarity",
    "ranking.accuracy_over_baseline": "Model beats the best single measurement",
    "ranking.H_minus_B_reliably_positive": "There is room above simple measurements",
    "ranking.ceiling_fraction": "Model reaches enough of the listener ceiling",
    "ranking.slice_ceiling_fraction": "Model reaches the ceiling in each music group",
    "ranking.logloss_beats_baseline": "Better probabilities than the simple baseline",
    "ranking.brier_beats_baseline": "Better calibrated than the simple baseline",
    "ranking.no_post_hoc_exclusions": "Only planned exclusions used",
    "calibration.coverage_90": "90% ranges really hold 90% of the time",
    "calibration.slice_coverage": "Ranges hold for each music group",
    "calibration.normal_width_share": "Ranges are narrow enough",
    "calibration.selective_error_reduction": "Holding back uncertain answers cuts errors",
    "calibration.error_monotone_in_abstention": "Errors fall as it holds back more",
    "ood.unsupported_rejection": "Refuses inputs it cannot handle",
    "ood.never_silently_complete": "Never silently scores unsupported input",
}


def gate_label(gate: str) -> str:
    base, _, rest = gate.partition("[")
    label = GATE_LABELS.get(base, gate)
    return f"{label} ({rest.rstrip(']')})" if rest else label


def _checks(results: list[dict]) -> list[dict]:
    return [{"gate": r.get("gate"), "name": gate_label(str(r.get("gate"))), "passed": bool(r.get("passed")),
             "value": r.get("observed"), "threshold": r.get("threshold"),
             "missing": r.get("note") == "missing_evidence"} for r in results]


def summarise(report: dict) -> dict:
    """Short, plain per-axis summary for the studio page."""
    out = {"tracks": report.get("tracks"), "raters": report.get("raters"), "splits": report.get("splits"),
           "release": report.get("release"), "axes": {}}
    for axis in Axis:
        a = axis.value
        cnt = report.get("counts", {}).get(a, {})
        rd = report.get("readiness", {}).get(a, {"ready": False, "need": []})
        full = report.get("axes", {}).get(a)
        row = {"label": RUBRICS[axis].question, "counts": cnt, "ready": rd.get("ready", False),
               "need": rd.get("need", []), "trained": full is not None}
        if full:
            ch = full.get("challenge", {})
            g = full.get("gates", {})
            row.update(
                gates_passed=bool(g.get("passed")),
                agreement=full.get("human", {}).get("repeat_agreement"),
                rank_vs_listeners=(ch.get("rank_vs_human") or {}).get("spearman"),
                accuracy_model=ch.get("accuracy_model"), accuracy_baseline=ch.get("accuracy_baseline"),
                baseline_feature=ch.get("baseline_feature"),
                coverage_90=ch.get("coverage_90"), median_width=ch.get("median_width_points"),
                checks=_checks(g.get("results", [])),
            )
        out["axes"][a] = row
    return out


def simulate_plan(n_tracks: int, n_listeners: int, judgements_per_track: int, *, seed: int = 0) -> dict:
    """Predict what one axis would achieve with this much data, using a
    simulated listener panel (spec §6.3). Planning aid only."""
    from .lab.simulated_panel import make_corpus
    from .train import train_axis

    n_tracks = int(np.clip(n_tracks, 40, 1500))
    n_listeners = int(np.clip(n_listeners, 1, 200))
    degree = int(np.clip(judgements_per_track, 2, 80))
    tc, _ = make_corpus(n_items=n_tracks, n_raters=max(n_listeners, 1), axes=[Axis.RHYTHM_METER], degree=degree,
                        raters_per_pair=1, seed=seed)
    kw = {"n_boot": 150, "ceiling_splits": 8 if n_listeners >= 2 else 0}
    _, rep = train_axis(Axis.RHYTHM_METER, tc, load_policy(), seed=seed, **kw)
    ch = rep.challenge
    n_j = len(tc.axes[Axis.RHYTHM_METER].comps)
    return {
        "tracks": n_tracks, "listeners": n_listeners, "judgements_per_track": degree, "total_judgements": n_j,
        "listening_hours": round(n_j * 75 / 3600, 1),
        "median_width": ch.get("median_width_points"), "coverage_90": ch.get("coverage_90"),
        "rank_vs_listeners": (ch.get("rank_vs_human") or {}).get("spearman"),
        "normal_width_share": ch.get("normal_width_share"),
        "gates_passed": rep.gates.get("passed"),
        "checks": _checks(rep.gates.get("results", [])),
    }
