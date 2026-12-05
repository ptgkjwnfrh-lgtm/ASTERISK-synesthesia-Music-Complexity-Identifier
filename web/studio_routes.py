"""Rating studio API: track library, pairwise judgements, training, reports.

Access: ``STUDIO_CODE`` lets a listener rate; ``OWNER_CODE`` also manages the
library and trains. With neither set, or with no storage, the studio is off.
Codes travel in the ``x-studio-code`` header (or ``k`` query parameter for
audio elements).

Storage layout (private):

    library/index.json                 track index: id, family, split, duration, play path, title
    library/<id>/meta.json             admission record, fingerprint, uploader
    library/<id>/features.json         evidence layer (value per feature, null if invalid)
    library/<id>/play.<ext>            original file, for listening
    incoming/<id>.wav                  analysis-rate WAV, deleted after extraction
    rejected/<id>.json                 admission refusals
    judgements/<yyyy-mm-dd>/<uuid>.json  batches of judgement records
    models/latest-bundle.json, models/latest-report.json, models/history/<ts>-*.json
"""

from __future__ import annotations

import hashlib
import hmac
import io
import os
import re
import time
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from . import storage as st

router = APIRouter(prefix="/api/studio")

ID_RE = re.compile(r"^[0-9a-f]{16}$")
NAME_RE = re.compile(r"^[\w .'-]{1,40}$", re.UNICODE)
PLAY_TYPES = {"mp3": "audio/mpeg", "m4a": "audio/mp4", "mp4": "audio/mp4", "aac": "audio/aac", "wav": "audio/wav",
              "flac": "audio/flac", "ogg": "audio/ogg", "opus": "audio/ogg", "webm": "audio/webm",
              "aif": "audio/aiff", "aiff": "audio/aiff"}
MAX_PLAY_BYTES = 150 * 1024 * 1024
MAX_WAV_BYTES = 80 * 1024 * 1024
MAX_BATCH = 50
_cache: dict[str, tuple[float, object]] = {}


# --------------------------------------------------------------------------- access


def storage() -> st.Storage:
    s = _cache.get("storage")
    if s is None:
        s = (0.0, st.from_env())
        _cache["storage"] = s
    if s[1] is None:
        raise HTTPException(503, "studio storage is not configured")
    return s[1]  # type: ignore[return-value]


def _codes() -> tuple[str | None, str | None]:
    return os.environ.get("STUDIO_CODE") or None, os.environ.get("OWNER_CODE") or None


def role_for(code: str | None) -> str | None:
    listener, owner = _codes()
    if not code:
        return None
    if owner and hmac.compare_digest(code.encode(), owner.encode()):
        return "owner"
    if listener and hmac.compare_digest(code.encode(), listener.encode()):
        return "listener"
    return None


def _require(request: Request, need: str) -> str:
    code = request.headers.get("x-studio-code") or request.query_params.get("k")
    role = role_for(code)
    if role is None or (need == "owner" and role != "owner"):
        raise HTTPException(401 if role is None else 403, "studio code required" if role is None else "owner only")
    return role


def enabled() -> bool:
    listener, owner = _codes()
    return bool(owner or listener) and st.from_env() is not None


# --------------------------------------------------------------------------- index helpers


def _index(s: st.Storage) -> dict:
    return s.get_json("library/index.json", {"tracks": {}})


def _save_index(s: st.Storage, idx: dict) -> None:
    s.put_json("library/index.json", idx)


def load_bundle(max_age_s: float = 60.0):
    """Latest trained bundle from storage, cached briefly. None if absent."""
    from asterisk_complexity.profile import ModelBundle

    hit = _cache.get("bundle")
    if hit and time.time() - hit[0] < max_age_s:
        return hit[1]
    s = st.from_env()
    b = None
    if s is not None:
        try:
            d = s.get_json("models/latest-bundle.json")
            b = ModelBundle.from_dict(d) if d else None
        except Exception:  # noqa: BLE001 — a broken bundle must not take the site down
            b = None
    _cache["bundle"] = (time.time(), b)
    return b


# --------------------------------------------------------------------------- config / login


@router.get("/config")
def config() -> dict:
    from asterisk_complexity.axes import RUBRICS
    from asterisk_complexity.studio import RUBRIC_VERSION

    s = st.from_env()
    return {
        "enabled": enabled(), "storage": None if s is None else s.kind, "rubric_version": RUBRIC_VERSION,
        "rubrics": {a.value: {"question": r.question, "prompt": r.rater_prompt, "not_this": list(r.not_this),
                              "full_track": r.requires_full_track} for a, r in RUBRICS.items()},
    }


@router.post("/login")
async def login(request: Request) -> dict:
    body = await request.json()
    role = role_for(str(body.get("code", "")))
    if role is None:
        raise HTTPException(401, "wrong code")
    return {"role": role}


# --------------------------------------------------------------------------- listening


@router.get("/tracks")
def tracks(request: Request) -> dict:
    _require(request, "listener")
    idx = _index(storage())
    return {"tracks": [{"id": t["id"], "family": t["family"], "split": t["split"], "duration_s": t["duration_s"]}
                       for t in idx["tracks"].values()]}


@router.get("/audio/{tid}")
def audio(tid: str, request: Request):
    _require(request, "listener")
    if not ID_RE.match(tid):
        raise HTTPException(404, "no such track")
    s = storage()
    t = _index(s)["tracks"].get(tid)
    if not t:
        raise HTTPException(404, "no such track")
    try:
        status, headers, body = s.open_range(t["play"], request.headers.get("range"))
    except st.NotFound as e:
        raise HTTPException(404, "audio missing") from e
    headers["cache-control"] = "private, max-age=3600"
    return StreamingResponse(body, status_code=status, headers=headers, media_type=t.get("play_type", "audio/mpeg"))


@router.post("/judgements")
async def judgements(request: Request) -> dict:
    from asterisk_complexity.axes import Axis
    from asterisk_complexity.studio import OUTCOMES, RUBRIC_VERSION

    _require(request, "listener")
    body = await request.json()
    rater = str(body.get("rater", "")).strip()
    if not NAME_RE.match(rater):
        raise HTTPException(400, "pick a name (letters, numbers, spaces)")
    items = body.get("items") or []
    if not isinstance(items, list) or not 0 < len(items) <= MAX_BATCH:
        raise HTTPException(400, f"send 1–{MAX_BATCH} judgements")
    axes = {a.value for a in Axis}
    clean = []
    for it in items:
        a, b = str(it.get("a", "")), str(it.get("b", ""))
        if not (ID_RE.match(a) and ID_RE.match(b)) or a == b:
            raise HTTPException(400, "bad track id")
        if it.get("axis") not in axes or it.get("outcome") not in OUTCOMES:
            raise HTTPException(400, "bad axis or outcome")
        clean.append({
            "rater": rater, "axis": it["axis"], "a": a, "b": b, "outcome": it["outcome"],
            "pair_type": str(it.get("pair_type", ""))[:16], "rubric_version": RUBRIC_VERSION,
            "rt_ms": _num(it.get("rt_ms")), "play_a_s": _num(it.get("play_a_s")), "play_b_s": _num(it.get("play_b_s")),
            "knew_a": bool(it.get("knew_a")), "knew_b": bool(it.get("knew_b")),
            "client_id": str(it.get("client_id", ""))[:40], "ts": _num(it.get("ts")),
        })
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    storage().put_json(f"judgements/{day}/{uuid.uuid4().hex}.json", {"received": time.time(), "items": clean})
    return {"saved": len(clean)}


def _num(v):
    try:
        f = float(v)
        return f if f == f and abs(f) < 1e12 else None
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- library (owner)


@router.get("/library")
def library(request: Request) -> dict:
    _require(request, "owner")
    s = storage()
    idx = _index(s)
    rejected = [p for p in s.list("rejected/") if p.endswith(".json")]
    return {"tracks": sorted(idx["tracks"].values(), key=lambda t: t.get("added", 0), reverse=True),
            "rejected": [r for r in s.get_many_json(rejected) if r]}


@router.post("/track/begin")
async def track_begin(request: Request) -> dict:
    _require(request, "owner")
    body = await request.json()
    sha = str(body.get("sha256", "")).lower()
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise HTTPException(400, "sha256 of the original file required")
    if body.get("rights") is not True:
        raise HTTPException(400, "confirm you hold the rights to this recording")
    ext = str(body.get("ext", "")).lower().lstrip(".")
    if ext not in PLAY_TYPES:
        raise HTTPException(400, f"unsupported file type .{ext}")
    tid = sha[:16]
    s = storage()
    if tid in _index(s)["tracks"]:
        return {"id": tid, "exists": True}
    out = {"id": tid, "exists": False, "play_path": f"library/{tid}/play.{ext}", "play_type": PLAY_TYPES[ext],
           "wav_path": f"incoming/{tid}.wav", "mode": s.kind}
    if isinstance(s, st.BlobStorage):
        out.update(store_id=s.store_id,
                   play_token=s.client_token(out["play_path"], max_bytes=MAX_PLAY_BYTES, content_types=[PLAY_TYPES[ext]]),
                   wav_token=s.client_token(out["wav_path"], max_bytes=MAX_WAV_BYTES,
                                            content_types=["audio/wav"]))
    return out


@router.put("/track/{tid}/local/{kind}")
async def track_local_upload(tid: str, kind: str, request: Request) -> dict:
    """Development path: the file is the request body (local storage only)."""
    _require(request, "owner")
    s = storage()
    if s.kind != "local" or not ID_RE.match(tid) or kind not in ("play", "wav"):
        raise HTTPException(404, "not available")
    ext = request.query_params.get("ext", "wav").lower()
    if kind == "play" and ext not in PLAY_TYPES:
        raise HTTPException(400, "unsupported file type")
    path = f"library/{tid}/play.{ext}" if kind == "play" else f"incoming/{tid}.wav"
    s.put(path, await request.body(), PLAY_TYPES.get(ext, "audio/wav"))
    return {"ok": True}


@router.post("/track/{tid}/finish")
async def track_finish(tid: str, request: Request) -> dict:
    import numpy as np
    import soundfile as sf

    from asterisk_complexity.admission import AssetKind, RightsRecord, RightsRegistry, admit
    from asterisk_complexity.audio import fingerprint, from_array
    from asterisk_complexity.features import extract_all
    from asterisk_complexity.policy import load_policy
    from asterisk_complexity.studio import match_family, pack_fingerprint, split_of

    _require(request, "owner")
    if not ID_RE.match(tid):
        raise HTTPException(404, "no such upload")
    body = await request.json()
    title = str(body.get("title", ""))[:200] or tid
    uploader = str(body.get("uploader", ""))[:40]
    ext = str(body.get("ext", "")).lower().lstrip(".")
    if ext not in PLAY_TYPES:
        raise HTTPException(400, "unsupported file type")
    s = storage()
    play_path, wav_path = f"library/{tid}/play.{ext}", f"incoming/{tid}.wav"
    try:
        wav = s.get(wav_path)
    except st.NotFound as e:
        raise HTTPException(400, "analysis audio was not uploaded") from e
    try:
        data, sr = sf.read(io.BytesIO(wav), always_2d=True, dtype="float32")
        if data.shape[1] > 2:
            raise ValueError("more than two channels")
        audio = from_array(data.T, sr, sha256=hashlib.sha256(wav).hexdigest())
    except Exception as e:  # noqa: BLE001
        s.delete([wav_path, play_path])
        raise HTTPException(400, f"could not decode audio: {e}") from e

    policy = load_policy()
    reg = RightsRegistry()
    reg.grant(RightsRecord(tid, True, True, source=f"studio-upload:{uploader or 'owner'}"))
    decision = admit(audio, tid, kind=AssetKind.FULL_MASTER, rights=reg, policy=policy)
    record = {"id": tid, "title": title, "uploader": uploader, "added": time.time(), "ext": ext,
              "admission": decision.to_dict()}
    if not decision.admitted:
        s.put_json(f"rejected/{tid}.json", record)
        s.delete([wav_path, play_path])
        return {"id": tid, "admitted": False, "reasons": decision.reasons}

    fs = extract_all(audio, full_track=True)
    feats = {n: r.value if r.validity else None for n, r in fs.records.items()}
    bits = decision.fingerprint if decision.fingerprint is not None else fingerprint(audio.mono, audio.sr)
    fp = pack_fingerprint(bits)
    idx = _index(s)
    candidates = [dict(t, fingerprint=(s.get_json(f"library/{t['id']}/meta.json") or {}).get("fingerprint"))
                  for t in idx["tracks"].values() if abs(t["duration_s"] - audio.duration_s) <= 3.0]
    family = match_family(fp, audio.duration_s, candidates) or tid
    record.update(family=family, fingerprint=fp, duration_s=round(audio.duration_s, 2),
                  channels=int(audio.stereo.shape[0]))
    s.put_json(f"library/{tid}/features.json", {"features": feats, "records": _clean(fs.to_dict())})
    s.put_json(f"library/{tid}/meta.json", record)
    idx = _index(s)
    idx["tracks"][tid] = {"id": tid, "title": title, "family": family, "split": split_of(family),
                          "duration_s": round(audio.duration_s, 2), "play": play_path, "play_type": PLAY_TYPES[ext],
                          "added": record["added"], "uploader": uploader,
                          "valid_features": int(sum(v is not None for v in feats.values()))}
    _save_index(s, idx)
    s.delete([wav_path])
    return {"id": tid, "admitted": True, "family": family, "same_as": None if family == tid else family,
            "duration_s": round(audio.duration_s, 2), "valid_features": idx["tracks"][tid]["valid_features"],
            "total_features": len(feats), "music_fraction": float(np.round(decision.technical.music_fraction, 3))
            if getattr(decision, "technical", None) else None}


@router.post("/track/{tid}/delete")
def track_delete(tid: str, request: Request) -> dict:
    _require(request, "owner")
    if not ID_RE.match(tid):
        raise HTTPException(404, "no such track")
    s = storage()
    idx = _index(s)
    t = idx["tracks"].pop(tid, None)
    _save_index(s, idx)
    paths = [p for p in s.list(f"library/{tid}/")] + [f"rejected/{tid}.json"]
    s.delete(paths)
    return {"deleted": bool(t)}


# --------------------------------------------------------------------------- training and reports


def _load_judgements(s: st.Storage) -> list[dict]:
    files = [p for p in s.list("judgements/") if p.endswith(".json")]
    out: list[dict] = []
    for batch in s.get_many_json(files):
        if batch:
            out += batch.get("items", [])
    return out


@router.post("/train")
async def train(request: Request) -> dict:
    from asterisk_complexity.studio import Track, build_corpus, summarise, train_studio

    _require(request, "owner")
    body = await request.json() if request.headers.get("content-length", "0") != "0" else {}
    s = storage()
    t0 = time.time()
    idx = _index(s)
    ids = sorted(idx["tracks"])
    feats = s.get_many_json([f"library/{t}/features.json" for t in ids])
    tracks = [Track(t, idx["tracks"][t]["family"], (f or {}).get("features", {})) for t, f in zip(ids, feats) if f]
    judged = _load_judgements(s)
    sc = build_corpus(tracks, judged)
    bundle, report = train_studio(sc, axes=body.get("axes"))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report.update(trained_at=stamp, seconds=round(time.time() - t0, 1), judgements_total=len(judged))
    clean = _clean(report)
    s.put_json("models/latest-report.json", clean)
    s.put_json(f"models/history/{stamp}-report.json", clean)
    if bundle is not None:
        d = bundle.to_dict()
        d["provenance"].update(trained_at=stamp, tracks=len(tracks), judgements=len(judged), raters=len(sc.raters))
        s.put_json("models/latest-bundle.json", d)
        s.put_json(f"models/history/{stamp}-bundle.json", d)
    _cache.pop("bundle", None)
    return {**summarise(clean), "trained_at": stamp, "seconds": clean["seconds"], "judgements_total": len(judged),
            "bundle_saved": bundle is not None}


@router.get("/report")
def report(request: Request) -> dict:
    from asterisk_complexity.studio import summarise

    _require(request, "listener")
    r = storage().get_json("models/latest-report.json")
    if not r:
        return {"trained_at": None}
    return {**summarise(r), "trained_at": r.get("trained_at"), "judgements_total": r.get("judgements_total")}


@router.post("/plan")
async def plan(request: Request) -> dict:
    from asterisk_complexity.studio import simulate_plan

    _require(request, "owner")
    body = await request.json()
    try:
        args = [int(body.get(k)) for k in ("tracks", "listeners", "judgements_per_track")]
    except (TypeError, ValueError) as e:
        raise HTTPException(400, "tracks, listeners and judgements_per_track are numbers") from e
    return _clean(simulate_plan(*args, seed=int(body.get("seed", 0))))


def _clean(obj):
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


__all__ = ["router", "load_bundle", "enabled", "JSONResponse"]
