"""Command-line entry point: ``asterisk-complexity <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _json(obj) -> str:
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return str(o)

    return json.dumps(obj, default=default, indent=2)


def cmd_features(a) -> int:
    from .audio import load
    from .features import extract_all

    audio = load(a.audio)
    fs = extract_all(audio, full_track=not a.clip)
    print(_json(fs.to_dict()))
    return 0


def _rights(a):
    from .admission import RightsRecord, RightsRegistry

    reg = RightsRegistry()
    if a.rights_granted:
        reg.grant(RightsRecord(a.asset_id, True, True, source="cli-declaration"))
    return reg


def cmd_admit(a) -> int:
    from .admission import AssetKind, admit
    from .audio import load
    from .policy import load_policy

    d = admit(load(a.audio), a.asset_id, kind=AssetKind(a.kind), rights=_rights(a), policy=load_policy(a.policy))
    print(_json(d.to_dict()))
    return 0 if d.admitted else 2


def cmd_analyze(a) -> int:
    from .admission import AssetKind
    from .audio import load
    from .policy import load_policy
    from .profile import ModelBundle, analyze

    bundle = ModelBundle.load(a.bundle) if a.bundle else None
    out = analyze(load(a.audio), a.asset_id, kind=AssetKind(a.kind), rights=_rights(a), bundle=bundle,
                  policy=load_policy(a.policy), full_track=not a.clip, slice_label=a.slice,
                  include_features=a.features)
    print(_json(out))
    return 0


def cmd_design_sim(a) -> int:
    from .comparisons.simulate import PilotEstimates, search_design

    pilot = PilotEstimates(**json.loads(Path(a.pilot).read_text())) if a.pilot else PilotEstimates()
    best, log = search_design(pilot, n_items_grid=tuple(a.items), degree_grid=tuple(a.degrees),
                              raters_grid=tuple(a.raters_per_pair), n_raters=a.n_raters, n_rep=a.reps)
    print(_json({"best": best.__dict__ if best else None, "log": [x.__dict__ for x in log]}))
    return 0 if best else 3


def cmd_lab_render(a) -> int:
    import soundfile as sf

    from .lab import symbolic as S

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manip = {"original": lambda p: p, "no_syncopation": S.remove_syncopation, "simple_harmony": S.simplify_harmony,
             "countermelody": S.add_countermelody, "unison_double": S.unison_double,
             "repeat_section": S.repeat_first_section, "shuffle_sections": S.shuffle_sections,
             "change_instruments": S.change_instruments, "flat_dynamics": S.flatten_dynamics}
    for k in range(a.n):
        p = S.generate(a.seed + k, rhythm=0.8, harmony=0.7, melody=0.7, texture=0.5, timbre=0.6, form=0.8,
                       dynamics=0.8, bars=a.bars)
        for name, fn in manip.items():
            sf.write(out / f"piece{k:03d}_{name}.wav", S.render(fn(p), seed=k).T, S.SR)
    print(f"wrote {a.n * len(manip)} files to {out}")
    return 0


def cmd_train_sim(a) -> int:
    from .axes import Axis
    from .lab.simulated_panel import make_corpus
    from .train import train_release

    axes = tuple(Axis(x) for x in a.axes) if a.axes else tuple(Axis)
    tc, _ = make_corpus(a.items, a.n_raters, axes, degree=a.degree, raters_per_pair=a.raters_per_pair, seed=a.seed)
    bundle, report = train_release(tc, seed=a.seed, n_boot=a.boot, ceiling_splits=a.splits)
    out = Path(a.out)
    bundle.provenance["simulation"] = True
    bundle.save(out)
    (out / "report.json").write_text(_json(report))
    print(_json(report["release"]))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="asterisk-complexity", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def audio_args(sp):
        sp.add_argument("audio")
        sp.add_argument("--asset-id", default="ast_asset_local")
        sp.add_argument("--kind", default="full_master")
        sp.add_argument("--rights-granted", action="store_true",
                        help="declare that full-audio processing and derived-evidence retention rights are held")
        sp.add_argument("--policy", default=None)
        sp.add_argument("--clip", action="store_true", help="input is not a full track (disables form)")

    sp = sub.add_parser("features", help="extract the feature records for one recording")
    sp.add_argument("audio")
    sp.add_argument("--clip", action="store_true")
    sp.set_defaults(fn=cmd_features)

    sp = sub.add_parser("admit", help="run asset admission")
    audio_args(sp)
    sp.set_defaults(fn=cmd_admit)

    sp = sub.add_parser("analyze", help="produce the complexity profile (API contract)")
    audio_args(sp)
    sp.add_argument("--bundle", default=None)
    sp.add_argument("--slice", default=None)
    sp.add_argument("--features", action="store_true")
    sp.set_defaults(fn=cmd_analyze)

    sp = sub.add_parser("design-sim", help="search comparison designs by simulation (spec §6.3)")
    sp.add_argument("--pilot", default=None, help="JSON of PilotEstimates fields")
    sp.add_argument("--items", type=int, nargs="+", default=[150, 300, 600])
    sp.add_argument("--degrees", type=int, nargs="+", default=[6, 10, 16, 24])
    sp.add_argument("--raters-per-pair", type=int, nargs="+", default=[1, 2, 3])
    sp.add_argument("--n-raters", type=int, default=60)
    sp.add_argument("--reps", type=int, default=2)
    sp.set_defaults(fn=cmd_design_sim)

    sp = sub.add_parser("lab-render", help="render controlled symbolic interventions to WAV")
    sp.add_argument("--out", required=True)
    sp.add_argument("--n", type=int, default=4)
    sp.add_argument("--bars", type=int, default=32)
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(fn=cmd_lab_render)

    sp = sub.add_parser("train-sim", help="exercise training/calibration/gates on a SIMULATED panel")
    sp.add_argument("--out", required=True)
    sp.add_argument("--items", type=int, default=600)
    sp.add_argument("--n-raters", type=int, default=60)
    sp.add_argument("--degree", type=int, default=16)
    sp.add_argument("--raters-per-pair", type=int, default=3)
    sp.add_argument("--axes", nargs="*", default=None)
    sp.add_argument("--boot", type=int, default=200)
    sp.add_argument("--splits", type=int, default=8)
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(fn=cmd_train_sim)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
