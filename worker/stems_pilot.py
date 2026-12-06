"""Stems pilot (docs/STEMS_PLAN.md, "Order of work" 1): time the split on a
few songs and look at the checks, before choosing where the worker runs.

    python worker/stems_pilot.py --catalog 20        # 20 catalog songs (needs JAMENDO_CLIENT_ID)
    python worker/stems_pilot.py --files a.mp3 b.wav # local files
    python worker/stems_pilot.py --synthetic 3       # generated test music (timing only)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT / "src", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

from asterisk_complexity.audio import from_array  # noqa: E402
from asterisk_complexity.stems import DemucsSeparator, analyse  # noqa: E402


def songs(a):
    if a.catalog:
        from web import catalog
        from worker.stems_worker import load

        for t in catalog.top(a.catalog):
            yield t["title"], load(t["audio_url"])
    for f in a.files or []:
        import soundfile as sf

        x, sr = sf.read(f, always_2d=True, dtype="float32")
        yield Path(f).stem, from_array(x[:, :2].T, sr)
    for k in range(a.synthetic):
        from asterisk_complexity.lab.symbolic import SR, generate, render

        yield f"synthetic-{k}", from_array(render(generate(k), seed=k), SR)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", type=int, default=0)
    ap.add_argument("--files", nargs="*")
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--model", default="htdemucs")
    a = ap.parse_args()
    t0 = time.time()
    sep = DemucsSeparator(a.model)
    print(f"model {sep.name} on {sep.device}, loaded in {time.time() - t0:.1f} s")
    rows = []
    for name, audio in songs(a):
        r = analyse(audio, sep)
        dur = audio.stereo.shape[1] / audio.sr
        rows.append({"song": name, "duration_s": round(dur, 1), "seconds": r.seconds,
                     "x_realtime": round(r.seconds / dur, 2), "passed": r.passed, "residual_db": r.checks.get("residual_db"),
                     "share_db": {k: v["share_db"] for k, v in r.checks.get("stems", {}).items()},
                     "stem_features": sum(v is not None for v in r.features.values())})
        print(json.dumps(rows[-1]), flush=True)
    if rows:
        xs = [r["x_realtime"] for r in rows]
        print(json.dumps({"songs": len(rows), "median_x_realtime": float(np.median(xs)),
                          "minutes_per_4min_song": round(4 * float(np.median(xs)), 1),
                          "all_stems_passed": sum(len(r["passed"]) == 4 for r in rows)}))


if __name__ == "__main__":
    main()
