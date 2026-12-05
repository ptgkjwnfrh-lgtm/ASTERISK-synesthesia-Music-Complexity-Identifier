"""The game API: songs to compare, taps in, progress out, and the two
scheduled jobs (grow the song pool, retrain from every tap).

Everything goes into one database (``web.db``). Players are anonymous: an id
kept on their device.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import os
import re
import time
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Request

from . import catalog
from . import db as dbm

router = APIRouter()

PLAYER_RE = re.compile(r"^[0-9a-f-]{8,40}$")
SONG_RE = re.compile(r"^[a-z]+-[0-9A-Za-z_-]{1,40}$")
MAX_BATCH = 50
PENDING_LOCK_S = 240          # one song is processed at a time
_cache: dict[str, tuple[float, object]] = {}


def database() -> dbm.DB:
    d = dbm.from_env()
    if d is None:
        raise HTTPException(503, "database is not configured")
    return d


def target_songs() -> int:
    return int(os.environ.get("TARGET_SONGS", "400"))


def load_bundle(max_age_s: float = 60.0):
    """Latest trained bundle, cached briefly. None until a part is ready."""
    from asterisk_complexity.profile import ModelBundle

    hit = _cache.get("bundle")
    if hit and time.time() - hit[0] < max_age_s:
        return hit[1]
    b = None
    d = dbm.from_env()
    if d is not None:
        try:
            m = d.latest_model()
            b = ModelBundle.from_dict(m["bundle"]) if m and m.get("bundle") else None
        except Exception:  # noqa: BLE001 — a broken model must not take the site down
            b = None
    _cache["bundle"] = (time.time(), b)
    return b


# --------------------------------------------------------------------------- playing


@router.get("/api/game/songs")
def songs() -> dict:
    hit = _cache.get("songs")
    if hit and time.time() - hit[0] < 30:
        return hit[1]  # type: ignore[return-value]
    rows = database().songs("ready", ("id", "family", "split", "audio_url", "title", "artist", "license_url", "page_url"))
    out = {"songs": rows}
    _cache["songs"] = (time.time(), out)
    return out


@router.post("/api/game/taps")
async def taps(request: Request) -> dict:
    from asterisk_complexity.axes import Axis
    from asterisk_complexity.studio import OUTCOMES, RUBRIC_VERSION

    body = await request.json()
    player = str(body.get("player", "")).lower()
    if not PLAYER_RE.match(player):
        raise HTTPException(400, "bad player id")
    items = body.get("items") or []
    if not isinstance(items, list) or not 0 < len(items) <= MAX_BATCH:
        raise HTTPException(400, f"send 1–{MAX_BATCH} taps")
    axes = {a.value for a in Axis}
    rows = []
    for it in items:
        a, b = str(it.get("a", "")), str(it.get("b", ""))
        if not (SONG_RE.match(a) and SONG_RE.match(b)) or a == b:
            raise HTTPException(400, "bad song id")
        if it.get("axis") not in axes or it.get("outcome") not in OUTCOMES:
            raise HTTPException(400, "bad part or answer")
        rows.append({"player": player, "axis": it["axis"], "a": a, "b": b, "outcome": it["outcome"],
                     "pair_type": str(it.get("pair_type", ""))[:16], "rubric_version": RUBRIC_VERSION,
                     "rt_ms": _num(it.get("rt_ms")), "play_a_s": _num(it.get("play_a_s")),
                     "play_b_s": _num(it.get("play_b_s")), "knew_a": bool(it.get("knew_a")),
                     "knew_b": bool(it.get("knew_b")), "client_id": str(it.get("client_id", ""))[:40] or None})
    try:
        database().add_taps(rows)
    except Exception as e:  # noqa: BLE001 — e.g. a song removed since the page loaded
        raise HTTPException(409, "could not save these taps") from e
    _cache.pop("progress", None)
    return {"saved": len(rows)}


@router.get("/api/game/progress")
def progress() -> dict:
    from asterisk_complexity.studio import MIN_USABLE_JUDGEMENTS

    hit = _cache.get("progress")
    if hit and time.time() - hit[0] < 30:
        return hit[1]  # type: ignore[return-value]
    d = database()
    b = load_bundle()
    out = {"songs": len(d.songs("ready", ("id",))), "song_goal": target_songs(),
           "taps": d.tap_counts(), "tap_goal": MIN_USABLE_JUDGEMENTS,
           "ready": [] if b is None else sorted(a.value for a in b.axes)}
    _cache["progress"] = (time.time(), out)
    return out


def _num(v):
    try:
        f = float(v)
        return f if f == f and abs(f) < 1e12 else None
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- growing the pool


def ingest(d: dbm.DB, meta: dict, audio: bytes | None = None) -> dict:
    """Measure one catalog song and add it to the pool (or record why not)."""
    import soundfile as sf

    from asterisk_complexity.admission import AssetKind, RightsRecord, RightsRegistry, admit
    from asterisk_complexity.audio import fingerprint, from_array
    from asterisk_complexity.features import extract_all
    from asterisk_complexity.policy import load_policy
    from asterisk_complexity.studio import match_family, pack_fingerprint, split_of

    row = {k: meta.get(k, "") for k in ("id", "source", "source_id", "title", "artist", "license_url", "page_url",
                                          "audio_url")}
    d.upsert_song({**row, "status": "pending", "added_at": _now()})
    try:
        raw = audio if audio is not None else catalog.fetch_audio(row["audio_url"])
        data, sr = sf.read(io.BytesIO(raw), always_2d=True, dtype="float32")
        if data.shape[1] > 2:
            data = data[:, :2]
        a = from_array(data.T, sr, sha256=hashlib.sha256(raw).hexdigest())
        reg = RightsRegistry()
        reg.grant(RightsRecord(row["id"], True, True, source=f"{row['source']}:{row['license_url']}"))
        decision = admit(a, row["id"], kind=AssetKind.FULL_MASTER, rights=reg, policy=load_policy())
        if not decision.admitted:
            d.upsert_song({**row, "status": "rejected", "reasons": list(decision.reasons),
                           "duration_s": round(a.duration_s, 2)})
            return {"id": row["id"], "status": "rejected", "reasons": list(decision.reasons)}
        fs = extract_all(a, full_track=True)
        feats = {n: r.value if r.validity else None for n, r in fs.records.items()}
        bits = decision.fingerprint if decision.fingerprint is not None else fingerprint(a.mono, a.sr)
        fp = pack_fingerprint(bits)
        near = [s for s in d.songs("ready", ("id", "family", "duration_s", "fingerprint"))
                if s.get("duration_s") is not None and abs(s["duration_s"] - a.duration_s) <= 3.0]
        family = match_family(fp, a.duration_s, near) or row["id"]
        d.upsert_song({**row, "status": "ready", "duration_s": round(a.duration_s, 2), "family": family,
                       "split": split_of(family), "fingerprint": fp, "features": _clean(feats),
                       "valid_features": int(sum(v is not None for v in feats.values())), "reasons": []})
        _cache.pop("songs", None)
        return {"id": row["id"], "status": "ready", "family": family}
    except Exception as e:  # noqa: BLE001 — one bad file must not stop the pool growing
        d.upsert_song({**row, "status": "rejected", "reasons": [f"error:{type(e).__name__}"]})
        return {"id": row["id"], "status": "rejected", "reasons": [f"error:{type(e).__name__}"]}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _busy(d: dbm.DB) -> bool:
    cutoff = time.time() - PENDING_LOCK_S
    for s in d.songs("pending", ("id", "added_at")):
        t = s.get("added_at")
        ts = t if isinstance(t, (int, float)) else datetime.fromisoformat(str(t).replace("Z", "+00:00")).timestamp()
        if ts > cutoff:
            return True
    return False


def grow(d: dbm.DB, budget_s: float = 240.0, max_songs: int = 50) -> dict:
    """Add catalog songs until the pool reaches its target or time runs out."""
    t0, done = time.time(), []
    if catalog.client_id() is None:
        return {"added": [], "note": "JAMENDO_CLIENT_ID is not set"}
    while time.time() - t0 < budget_s - 45 and len(done) < max_songs:
        if len(d.songs("ready", ("id",))) >= target_songs() or _busy(d):
            break
        cands = catalog.candidates(5, seen=d.song_ids())
        if not cands:
            break
        done.append(ingest(d, cands[0]))
    return {"added": done, "seconds": round(time.time() - t0, 1)}


# --------------------------------------------------------------------------- training


def train_now(d: dbm.DB) -> dict:
    from asterisk_complexity.studio import Track, build_corpus, summarise, train_studio

    t0 = time.time()
    songs = d.songs("ready", ("id", "family", "features"))
    tracks = [Track(s["id"], s.get("family") or s["id"], s.get("features") or {}) for s in songs]
    judged = [{"rater": t["player"], "axis": t["axis"], "a": t["a"], "b": t["b"], "outcome": t["outcome"]}
              for t in d.taps()]
    sc = build_corpus(tracks, judged)
    bundle, report = train_studio(sc)
    stamp = _now()
    report.update(trained_at=stamp, seconds=round(time.time() - t0, 1), judgements_total=len(judged))
    clean = _clean(report)
    bd = None
    if bundle is not None:
        bd = bundle.to_dict()
        bd["provenance"].update(trained_at=stamp, tracks=len(tracks), judgements=len(judged), raters=len(sc.raters))
        bd = _clean(bd)
    d.save_model(bd, clean)
    _cache.pop("bundle", None)
    _cache.pop("progress", None)
    return {**summarise(clean), "trained_at": stamp, "seconds": clean["seconds"], "taps": len(judged),
            "model_saved": bd is not None}


# --------------------------------------------------------------------------- scheduled jobs


def _cron(request: Request) -> dbm.DB:
    secret = os.environ.get("CRON_SECRET", "")
    got = request.headers.get("authorization", "")
    if len(secret) < 16 or not hmac.compare_digest(got.encode(), f"Bearer {secret}".encode()):
        raise HTTPException(401, "unauthorized")
    return database()


@router.get("/api/cron/grow")
def cron_grow(request: Request) -> dict:
    return grow(_cron(request))


@router.get("/api/cron/train")
def cron_train(request: Request) -> dict:
    return train_now(_cron(request))


def _clean(obj):
    """JSON-safe copy: numpy scalars and arrays to Python, NaN and inf to None."""
    import numpy as np

    if isinstance(obj, dict):
        return {str(k.value if hasattr(k, "value") else k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if obj is None or isinstance(obj, (str, int, bool)):
        return obj
    return str(obj)
