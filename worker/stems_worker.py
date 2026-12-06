"""Stems worker (docs/STEMS_PLAN.md, step 1): splits pool songs with Demucs,
checks the stems, measures them and stores the measurements. Stem audio is
never stored. Runs anywhere with the database variables set; not on the web
function (minutes per song).

    python worker/stems_worker.py --once          # one pass, then exit
    python worker/stems_worker.py                 # keep going, every 10 min
"""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT / "src", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from asterisk_complexity.stems import STEM_VERSION, DemucsSeparator, analyse  # noqa: E402
from web import catalog  # noqa: E402
from web import db as dbm  # noqa: E402
from web.game import _clean  # noqa: E402


def todo(d: dbm.DB) -> list[dict]:
    """Ready songs with audio and no current stem measurement. Uploaded songs
    have no audio kept, so they never get stems."""
    done = {r["song_id"] for r in d.stems() if r.get("version") == STEM_VERSION}
    return [s for s in d.songs("ready", ("id", "audio_url", "title")) if s.get("audio_url") and s["id"] not in done]


def load(url: str):
    import soundfile as sf

    from asterisk_complexity.audio import from_array

    raw = catalog.fetch_audio(url)
    data, sr = sf.read(io.BytesIO(raw), always_2d=True, dtype="float32")
    return from_array(data[:, :2].T, sr, sha256=hashlib.sha256(raw).hexdigest())


def run_once(d: dbm.DB, sep, limit: int) -> list[dict]:
    out = []
    for s in todo(d)[:limit]:
        try:
            res = analyse(load(s["audio_url"]), sep)
            row = res.to_row(s["id"])
        except Exception as e:  # noqa: BLE001 — one bad song must not stop the worker
            row = {"song_id": s["id"], "model": sep.name, "version": STEM_VERSION,
                   "checks": {"error": type(e).__name__}, "passed": [], "features": {}, "seconds": None}
        row["measured_at"] = datetime.now(timezone.utc).isoformat()
        d.upsert_stems(_clean(row))
        out.append({"id": s["id"], "passed": row["passed"], "seconds": row["seconds"]})
        print(f"{s['id']}: passed={row['passed']} seconds={row['seconds']}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--limit", type=int, default=20, help="songs per pass")
    ap.add_argument("--every", type=int, default=600, help="seconds between passes")
    ap.add_argument("--model", default="htdemucs")
    a = ap.parse_args()
    d = dbm.from_env()
    if d is None:
        sys.exit("set SUPABASE_URL and SUPABASE_SECRET_KEY (or ASTERISK_DATA_DIR)")
    sep = DemucsSeparator(a.model)
    while True:
        run_once(d, sep, a.limit)
        if a.once:
            return
        time.sleep(a.every)


if __name__ == "__main__":
    main()
