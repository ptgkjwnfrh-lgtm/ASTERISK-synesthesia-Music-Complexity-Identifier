"""End-to-end demo on SYNTHETIC audio with SIMULATED listeners.

Generates symbolic pieces with known design knobs, renders them, extracts the
full evidence layer, simulates a listener panel whose latent per axis is the
design knob plus noise, trains/calibrates a seven-axis bundle, and analyses a
new piece. The result demonstrates the plumbing and the API contract only:
simulated listeners are not human judgements, so the bundle stays
``research_only`` and its scores must not be published.

    python scripts/audio_lab_demo.py --n 240 --out runs/demo
"""

from __future__ import annotations

import argparse
import json
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from asterisk_complexity.admission import AssetKind, RightsRecord, RightsRegistry
from asterisk_complexity.audio import from_array
from asterisk_complexity.axes import Axis
from asterisk_complexity.comparisons.davidson import Comparisons, Outcome
from asterisk_complexity.comparisons.graph import backbone
from asterisk_complexity.features import AXIS_FEATURES, extract_all
from asterisk_complexity.lab import symbolic as S
from asterisk_complexity.model.splits import assign_corpora
from asterisk_complexity.profile import analyze, feature_vector
from asterisk_complexity.train import AxisData, TrainingCorpus, train_release

KNOB = {Axis.RHYTHM_METER: "rhythm", Axis.HARMONY_TONALITY: "harmony", Axis.MELODY_VOICE_LEADING: "melody",
        Axis.TEXTURE_ARRANGEMENT: "texture", Axis.TIMBRE_SOUND_DESIGN: "timbre", Axis.FORM_REPETITION: "form",
        Axis.DYNAMICS_EXPRESSION: "dynamics"}


def make_item(k: int):
    rng = np.random.default_rng(10_000 + k)
    knobs = {v: float(rng.uniform()) for v in KNOB.values()}
    p = S.generate(k, bars=int(rng.integers(26, 40)), **knobs)
    x = S.render(p, seed=k)
    fs = extract_all(from_array(x, S.SR))
    return k, knobs, {ax.value: feature_vector(fs, ax).tolist() for ax in Axis}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--raters", type=int, default=50)
    ap.add_argument("--degree", type=int, default=20)
    ap.add_argument("--out", default="runs/demo")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex:
        items = sorted(ex.map(make_item, range(a.n)), key=lambda t: t[0])
    knobs = [it[1] for it in items]
    rng = np.random.default_rng(0)
    families = np.array([f"fam{k}" for k in range(a.n)])
    slices = np.array(["synthetic"] * a.n)
    assign = assign_corpora({f"item{k}": families[k] for k in range(a.n)}, salt="demo")
    corpus = np.array([assign[f"item{k}"].value for k in range(a.n)])
    lam = np.exp(rng.normal(0, 0.3, a.raters))
    lam /= np.exp(np.log(lam).mean())
    axes = {}
    for ax in Axis:
        X = np.array([it[2][ax.value] for it in items])
        theta = 3.0 * (np.array([kn[KNOB[ax]] for kn in knobs]) - 0.5) + rng.normal(0, 0.25, a.n)  # SIMULATED
        plan = backbone(a.n, slices, degree=a.degree, seed=zlib.crc32(ax.value.encode()) % 1000)
        I, J, L = np.repeat(plan.i, 2), np.repeat(plan.j, 2), np.repeat(plan.i_left, 2)
        r = rng.integers(0, a.raters, len(I))
        A, C = lam[r] * theta[I] + 0.05 * L, lam[r] * theta[J] + 0.05 * (~L)
        T = np.log(0.4) + 0.5 * (A + C)
        P = np.exp(np.stack([A, C, T]) - np.max(np.stack([A, C, T]), 0))
        P /= P.sum(0)
        u = rng.random(len(I))
        y = np.where(u < P[0], Outcome.I_MORE, np.where(u < P[0] + P[1], Outcome.J_MORE, Outcome.ABOUT_SAME))
        y = np.where(rng.random(len(I)) < 0.04, Outcome.CANNOT_JUDGE, y)
        axes[ax] = AxisData(X, Comparisons(I, J, r, y, L), a.raters, list(AXIS_FEATURES[ax]))
    tc = TrainingCorpus([f"item{k}" for k in range(a.n)], families, corpus, axes, slices)
    bundle, report = train_release(tc, n_boot=100, ceiling_splits=6)
    bundle.provenance.update(simulation=True, note="simulated listeners on synthetic audio; not for publication")
    bundle.save(out / "bundle")
    (out / "report.json").write_text(json.dumps(report, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o), indent=1))
    # analyse an unseen piece
    p = S.generate(99_999, rhythm=0.85, harmony=0.6, melody=0.7, texture=0.9, timbre=0.8, form=0.7, dynamics=0.8, bars=36)
    audio = from_array(S.render(p, seed=7), S.SR)
    rights = RightsRegistry()
    rights.grant(RightsRecord("ast_asset_demo", True, True, source="synthetic"))
    prof = analyze(audio, "ast_asset_demo", kind=AssetKind.FULL_MASTER, rights=rights, bundle=bundle)
    (out / "sample_profile.json").write_text(json.dumps(prof, indent=1, default=str))
    summary = {ax: {k: report["axes"][ax]["challenge"].get(k) for k in
                    ("rank_vs_human", "coverage_90", "median_width_points", "accuracy_model", "accuracy_baseline")}
               for ax in report["axes"]}
    print(json.dumps({"release": report["release"], "challenge": summary}, indent=1, default=str))
    print(json.dumps({k: (v["score"], v["interval_90"], v["status"]) for k, v in prof["profile"].items()}, indent=1))
    print(prof["sensory_language"])


if __name__ == "__main__":
    main()
