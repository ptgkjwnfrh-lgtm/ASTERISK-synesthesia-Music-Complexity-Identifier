"""Engineering pre-check of feature invariance (spec §11.1, build weeks 3–5).

Before any model exists, measures how much each feature moves under the
invariance transforms (gain, resampling, channel swap, codec, transpose,
tempo) on synthetic pieces. Large relative changes flag features that would
make score-level equivalence tests fail later. Transpose and tempo are only
*expected* to be invariant for transposition-/tempo-normalised features.

    python scripts/invariance_check.py --n 4 --out runs/invariance.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from asterisk_complexity.audio import from_array
from asterisk_complexity.evaluation.counterfactual import feature_level_deltas
from asterisk_complexity.features import extract_all
from asterisk_complexity.lab import symbolic as S
from asterisk_complexity.lab.transforms import INVARIANCE_SUITE


def feature_fn(x: np.ndarray, sr: int) -> dict:
    fs = extract_all(from_array(x, sr))
    return {k: r.value for k, r in fs.records.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--out", default="runs/invariance.json")
    a = ap.parse_args()
    sources = []
    for k in range(a.n):
        p = S.generate(500 + k, rhythm=0.7, harmony=0.6, melody=0.6, texture=0.7, timbre=0.6, form=0.7, dynamics=0.6,
                       bars=28)
        sources.append((f"piece{k}", S.render(p, seed=k), S.SR))
    res = feature_level_deltas(sources, INVARIANCE_SUITE, feature_fn)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    for t, d in res.items():
        if t.startswith("_"):
            continue
        worst = sorted(((v, k) for k, v in d.items() if np.isfinite(v)), reverse=True)[:5]
        print(f"{t:16s} worst median relative change: " + ", ".join(f"{k}={v:.2f}" for v, k in worst))


if __name__ == "__main__":
    main()
