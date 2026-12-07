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


LIST_COLUMNS = ("id", "title", "artist", "image_url", "audio_url", "license_url", "page_url")


@router.get("/api/game/songs")
def songs() -> dict:
    """Songs that can be played against the one a player picks."""
    hit = _cache.get("songs")
    if hit and time.time() - hit[0] < 30:
        return hit[1]  # type: ignore[return-value]
    rows = database().songs(("ready", "queued"), ("id", "family", "split", *LIST_COLUMNS[1:], "status"))
    out = {"songs": [r for r in rows if r.get("audio_url")]}
    _cache["songs"] = (time.time(), out)
    return out


@router.get("/api/game/list")
def song_list(q: str = "") -> dict:
    """The song list: the catalog's top 100, or search results."""
    q = q.strip()[:80]
    key = "list:" + q.lower()
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < (3600 if not q else 600):
        return hit[1]  # type: ignore[return-value]
    try:
        rows = catalog.search(q) if q else catalog.top(100)
    except Exception:  # noqa: BLE001 — catalog down: fall back to the pool
        rows = []
    if not rows and not q:
        rows = [{k: s.get(k, "") for k in LIST_COLUMNS} for s in songs()["songs"]][:100]
    out = {"songs": [{k: r.get(k, "") for k in LIST_COLUMNS} for r in rows], "query": q}
    if rows:
        _cache[key] = (time.time(), out)
    return out


MIX_BATCHES = 20  # distinct random batches kept per hour, so catalog calls stay low


@router.get("/api/game/mix")
def song_mix(batch: int = 0) -> dict:
    """A big random spread of catalog songs to pair against, beyond the top 100."""
    key = f"mix:{batch % MIX_BATCHES}"
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < 3600:
        return hit[1]  # type: ignore[return-value]
    try:
        rows = catalog.mix(200)
    except Exception:  # noqa: BLE001 — catalog down: nothing extra this time
        rows = []
    out = {"songs": [{k: r.get(k, "") for k in LIST_COLUMNS} for r in rows]}
    if rows:
        _cache[key] = (time.time(), out)
    return out


@router.post("/api/game/ensure")
async def ensure(request: Request) -> dict:
    """Make sure the songs about to be played are in the database (queued for measuring)."""
    body = await request.json()
    ids = [str(i) for i in (body.get("ids") or [])][:10]
    if not ids or not all(SONG_RE.match(i) for i in ids):
        raise HTTPException(400, "bad song id")
    d = database()
    have = d.song_ids()
    missing = [i.split("-", 1)[1] for i in ids if i not in have and i.startswith("jamendo-")]
    for t in catalog.by_ids(missing):
        d.upsert_song({**t, "status": "queued", "added_at": _now()})
    left = [i for i in ids if i not in d.song_ids()]
    if left:
        raise HTTPException(404, "song not found")
    _cache.pop("songs", None)
    return {"ok": True}


@router.post("/api/game/upload")
async def upload(request: Request) -> dict:
    """A player's own song: measured once, kept as numbers only (the audio is deleted, never shared)."""
    body = await request.json()
    path = str(body.get("path", ""))
    m = re.fullmatch(r"check/([0-9a-f]{32})\.wav", path)
    if not m:
        raise HTTPException(400, "bad upload path")
    if not body.get("rights_confirmed"):
        raise HTTPException(400, "confirm you may use this song")
    d = database()
    try:
        wav = d.take_upload(path)
    except dbm.NotFound as e:
        raise HTTPException(400, "upload not found") from e
    meta = {"id": f"upload-{m.group(1)}", "source": "upload", "source_id": m.group(1),
            "title": str(body.get("title", ""))[:120], "artist": "", "license_url": "", "page_url": "", "audio_url": ""}
    return ingest(d, meta, audio=wav)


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
                     "knew_b": bool(it.get("knew_b")), "client_id": str(it.get("client_id", ""))[:40] or None,
                     "note": str(it.get("note") or "").strip()[:500] or None, "extra": _extra(it.get("extra"))})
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


EXTRA_KEYS = {"seeks_a", "seeks_b", "replays_a", "replays_b", "share_a", "share_b", "glitch_a", "glitch_b",
              "picked", "prompt", "history", "explain"}


def _extra(v) -> dict:
    """Small per-trial details: known keys only, numbers or short strings."""
    if not isinstance(v, dict):
        return {}
    out = {}
    for k, x in v.items():
        if k not in EXTRA_KEYS:
            continue
        if isinstance(x, bool) or x is None:
            out[k] = x
        elif isinstance(x, (int, float)):
            out[k] = _num(x)
        else:
            out[k] = str(x)[:40]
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
                                          "audio_url", "image_url")}
    d.upsert_song({**row, "status": "pending", "added_at": _now()})
    try:
        raw = audio if audio is not None else catalog.fetch_audio(row["audio_url"])
        data, sr = sf.read(io.BytesIO(raw), always_2d=True, dtype="float32")
        if data.shape[1] > 2:
            data = data[:, :2]
        a = from_array(data.T, sr, sha256=hashlib.sha256(raw).hexdigest())
        reg = RightsRegistry()
        reg.grant(RightsRecord(row["id"], True, True, source=f"{row['source']}:{row['license_url'] or 'player'}"))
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
        return {"id": row["id"], "status": "ready", "family": family, "valid_features": int(sum(v is not None for v in feats.values()))}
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
    """Measure songs players picked, then add catalog songs until the pool
    reaches its target or time runs out."""
    t0, done = time.time(), []
    if _busy(d):
        return {"added": [], "note": "another run is measuring"}
    for s in d.songs("queued"):
        if time.time() - t0 >= budget_s - 45 or len(done) >= max_songs:
            return {"added": done, "seconds": round(time.time() - t0, 1)}
        done.append(ingest(d, s))
    if catalog.client_id() is None:
        return {"added": done, "note": "JAMENDO_CLIENT_ID is not set"}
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
    # stem evidence: used per part only where it lowers validation log loss (docs/STEMS_PLAN.md)
    from asterisk_complexity.stems import STEM_VERSION, add_stem_features, choose_stem_axes

    stem = {r["song_id"]: r.get("features") or {} for r in d.stems() if r.get("version") == STEM_VERSION}
    stems_choice = choose_stem_axes(sc, stem) if stem else {}
    add_stem_features(sc, stem, [a for a, r in stems_choice.items() if r.get("use")])
    bundle, report = train_studio(sc)
    report["stems"] = stems_choice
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
            "model_saved": bd is not None, "stems": clean.get("stems", {})}


# --------------------------------------------------------------------------- scheduled jobs


def _cron(request: Request) -> dbm.DB:
    secret = os.environ.get("CRON_SECRET", "")
    got = request.headers.get("authorization", "")
    if len(secret) < 16 or not hmac.compare_digest(got.encode(), f"Bearer {secret}".encode()):
        raise HTTPException(401, "unauthorized")
    return database()


CHECK_MAX_AGE_S = 3 * 3600  # a song check the stems worker has not finished by then is dropped


def expire_checks(d: dbm.DB) -> int:
    """Delete the audio of song checks the stems worker never finished."""
    old = d.old_checks(CHECK_MAX_AGE_S)
    for c in old:
        d.drop_upload(c["path"])
        d.finish_check(c["id"], "failed", error="timed_out")
    return len(old)


@router.get("/api/cron/grow")
def cron_grow(request: Request) -> dict:
    d = _cron(request)
    return {**grow(d), "expired_checks": expire_checks(d)}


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
