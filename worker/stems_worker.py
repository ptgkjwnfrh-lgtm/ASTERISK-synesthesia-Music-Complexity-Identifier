"""Stems worker (docs/STEMS_PLAN.md): ASTERISK's built-in stem splitter.

It splits songs into drums, bass, vocals and other with Demucs, checks the
stems and measures each part. Stem audio is never stored.

1. Song checks first: a song uploaded on /try is scored at once from the full
   mix; this worker then splits it, scores it again with the stem evidence,
   saves that result for the page and deletes the audio.
2. Then pool songs: their stem measurements are stored, and training decides
   per part whether stem evidence helps (``stems.choose_stem_axes``).

Runs always-on as a Vercel Daemon (``stems.Dockerfile``), in batches on
GitHub's runners (``.github/workflows/stems.yml``), or anywhere with the
database variables set:

    python worker/stems_worker.py --once                      # work until idle, then exit
    python worker/stems_worker.py --budget 1500 --linger 600  # a batch: 25 min of work, wait 10 min when idle
    python worker/stems_worker.py                             # keep going
"""

from __future__ import annotations

import argparse
import hashlib
import io
import signal
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT / "src", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from asterisk_complexity.stems import STEM_VERSION, analyse  # noqa: E402
from web import catalog  # noqa: E402
from web import db as dbm  # noqa: E402
from web.game import _clean  # noqa: E402

stop = threading.Event()


def todo(d: dbm.DB) -> list[dict]:
    """Ready songs with audio and no current stem measurement. Uploaded game
    songs have no audio kept, so they never get stems."""
    done = {r["song_id"] for r in d.stems() if r.get("version") == STEM_VERSION}
    return [s for s in d.songs("ready", ("id", "audio_url", "title")) if s.get("audio_url") and s["id"] not in done]


def load(url: str):
    import soundfile as sf

    from asterisk_complexity.audio import from_array

    raw = catalog.fetch_audio(url)
    data, sr = sf.read(io.BytesIO(raw), always_2d=True, dtype="float32")
    return from_array(data[:, :2].T, sr, sha256=hashlib.sha256(raw).hexdigest())


def do_song(d: dbm.DB, sep, s: dict) -> dict:
    try:
        row = analyse(load(s["audio_url"]), sep).to_row(s["id"])
    except Exception as e:  # noqa: BLE001 — one bad song must not stop the worker
        row = {"song_id": s["id"], "model": sep.name, "version": STEM_VERSION,
               "checks": {"error": type(e).__name__}, "passed": [], "features": {}, "seconds": None}
    row["measured_at"] = datetime.now(timezone.utc).isoformat()
    d.upsert_stems(_clean(row))
    print(f"song {s['id']}: passed={row['passed']} seconds={row['seconds']}", flush=True)
    return row


def do_check(d: dbm.DB, sep, c: dict) -> dict:
    """Score an uploaded song again, now with stem evidence."""
    from web.app import decode, run_analysis

    try:
        wav = d.take_upload(c["path"], keep=True)
        decoded = decode(wav)
        res = analyse(decoded[0], sep)
        out = run_analysis(wav, full_track=bool(c.get("full_track", True)),
                           rights_confirmed=bool(c.get("rights_confirmed")),
                           stem_features=res.features, decoded=decoded)
        out["stems"] = {"model": res.model, "version": res.version, "passed": res.passed, "checks": res.checks,
                        "seconds": res.seconds}
        d.finish_check(c["id"], "done", result=_clean(out))
        print(f"check {c['id']}: passed={res.passed} seconds={res.seconds}", flush=True)
        return {"id": c["id"], "status": "done"}
    except Exception as e:  # noqa: BLE001
        d.finish_check(c["id"], "failed", error=type(e).__name__)
        print(f"check {c['id']}: failed {type(e).__name__}: {e}", flush=True)
        return {"id": c["id"], "status": "failed"}
    finally:
        d.drop_upload(c["path"])


def step(d: dbm.DB, sep) -> dict | None:
    """One unit of work: a waiting song check, else one pool song. None when idle."""
    c = d.claim_check()
    if c is not None:
        return do_check(d, sep, c)
    songs = todo(d)
    if songs:
        return do_song(d, sep, songs[0])
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="work until idle, then exit")
    ap.add_argument("--budget", type=float, default=0, help="stop taking new work after this many seconds (0: no limit)")
    ap.add_argument("--linger", type=float, default=0, help="with --budget: seconds to keep waiting for work when idle")
    ap.add_argument("--idle", type=int, default=20, help="seconds to wait when there is nothing to do")
    ap.add_argument("--model", default="htdemucs")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())  # finish the current song, then stop
    d = dbm.from_env()
    if d is None:
        sys.exit("set SUPABASE_URL and SUPABASE_SECRET_KEY (or ASTERISK_DATA_DIR)")
    from asterisk_complexity.stems import DemucsSeparator

    sep = DemucsSeparator(a.model)
    print(f"stems worker ready: {sep.name}", flush=True)
    t0, idle_since = time.monotonic(), None
    while not stop.is_set():
        if a.budget and time.monotonic() - t0 >= a.budget:
            print("budget used, stopping", flush=True)
            return
        try:
            d.beat("stems", {"model": sep.name, "version": STEM_VERSION})  # song checks wait only while this is fresh
            did = step(d, sep)
        except Exception as e:  # noqa: BLE001 — database hiccup: wait and try again
            print(f"worker error {type(e).__name__}: {e}", flush=True)
            did = None
        if did is None:
            idle_since = idle_since or time.monotonic()
            if a.once or (a.budget and time.monotonic() - idle_since >= a.linger):
                print("idle, stopping", flush=True)
                return
            stop.wait(a.idle)
        else:
            idle_since = None


if __name__ == "__main__":
    main()
