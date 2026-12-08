"""Web app: the listening game (``/``), the song checker (``/try``) and their
HTTP API (spec §17). One database holds every song, tap and trained model
(``web.db``).

The song checker's upload path: the browser decodes the file, resamples it to
the analysis rate and uploads it straight to the database's private bucket
with a short-lived signed URL; the API reads it once and deletes it. Without
a database, a short excerpt is sent in the request body instead (function
request bodies are capped at 4.5 MB) and the full-song part is out of scope.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import sys
import time
import uuid
from pathlib import Path

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")

_ROOT = Path(__file__).resolve().parent.parent
for _p in (_ROOT / "src", _ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from asterisk_complexity import MODEL_VERSION, __version__  # noqa: E402
from web import db as dbm  # noqa: E402
from web.game import _clean, load_bundle, router as game_router  # noqa: E402

MAX_UPLOAD_BYTES = 80 * 1024 * 1024  # 12 min of 22.05 kHz stereo 16-bit WAV is ~64 MB
DIRECT_MAX_BYTES = 4_400_000
UPLOAD_RE = re.compile(r"^check/[0-9a-f]{32}\.wav$")
CHECK_RE = re.compile(r"^[0-9a-f]{32}$")


WORKER = "stems"
WORKER_FRESH_S = 45 * 60  # the worker reports in between songs; batch runs start every 30 min


def stems_on(d: dbm.DB) -> bool:
    """Whether uploads go on to the stems worker: it has reported in recently
    and ``ASTERISK_STEMS=0`` has not turned the path off."""
    if os.environ.get("ASTERISK_STEMS", "1") == "0":
        return False
    try:
        seen = d.last_beat(WORKER)
    except Exception:  # noqa: BLE001 — no heartbeat table yet: no worker
        return False
    return seen is not None and time.time() - seen < WORKER_FRESH_S

app = FastAPI(title="ASTERISK synesthesia", version=__version__, docs_url="/api/docs", openapi_url="/api/openapi.json")
app.include_router(game_router)
_HERE = Path(__file__).parent
app.mount("/static", StaticFiles(directory=_HERE / "static"), name="static")
_GAME = (_HERE / "game.html").read_text(encoding="utf-8")
_TRY = (_HERE / "try.html").read_text(encoding="utf-8")


# --------------------------------------------------------------------------- analysis


def decode(wav: bytes):
    """The uploaded WAV as analysis audio, plus its channel count and rate."""
    import soundfile as sf

    from asterisk_complexity.audio import from_array

    try:
        data, sr = sf.read(io.BytesIO(wav), always_2d=True, dtype="float32")
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"could not decode audio: {e}") from e
    if data.shape[1] > 2:
        raise HTTPException(400, "more than two channels are out of scope")
    return from_array(data.T, sr, sha256=hashlib.sha256(wav).hexdigest()), int(data.shape[1]), int(sr)


def run_analysis(wav: bytes, *, full_track: bool, rights_confirmed: bool, stem_features: dict | None = None,
                 decoded=None) -> dict:
    """ASTERISK's profile of one song. ``stem_features`` come from the stems
    worker (``asterisk_complexity.stems.analyse``); without them the models
    use full-mix evidence only."""
    from asterisk_complexity.admission import AssetKind, RightsRecord, RightsRegistry
    from asterisk_complexity.policy import load_policy
    from asterisk_complexity.profile import analyze

    audio, channels, sr = decoded or decode(wav)
    asset_id = "web_" + uuid.uuid4().hex[:12]
    reg = RightsRegistry()
    if rights_confirmed:
        reg.grant(RightsRecord(asset_id, True, True, source="web-declaration"))
    bundle = load_bundle()
    t0 = time.time()
    out = analyze(audio, asset_id, kind=AssetKind.FULL_MASTER, rights=reg, bundle=bundle, policy=load_policy(),
                  full_track=full_track, include_features=True, research_estimates=True, stem_features=stem_features)
    out["input"] = {"full_track": full_track, "duration_s": round(audio.duration_s, 2), "channels": channels,
                    "received_sr": sr, "analysis_seconds": round(time.time() - t0, 2)}
    out["bundle"] = None if bundle is None else {k: bundle.provenance.get(k) for k in
                                                 ("trained_at", "tracks", "judgements", "raters")}
    return _clean(out)


# --------------------------------------------------------------------------- routes


@app.get("/", response_class=HTMLResponse)
def game_page() -> str:
    return _GAME


@app.get("/try", response_class=HTMLResponse)
def try_page() -> str:
    return _TRY


@app.get("/api/health")
def health() -> dict:
    b = load_bundle()
    d = dbm.from_env()
    return {"ok": True, "package": __version__, "model_version": MODEL_VERSION,
            "database": None if d is None else d.kind, "full_track_uploads": d is not None,
            "stems_worker": d is not None and stems_on(d),
            "direct_max_bytes": DIRECT_MAX_BYTES, "trained_axes": [] if b is None else sorted(a.value for a in b.axes)}


@app.post("/api/upload-target")
def upload_target() -> dict:
    d = dbm.from_env()
    if d is None:
        raise HTTPException(503, "full-song uploads are not configured")
    path = f"check/{uuid.uuid4().hex}.wav"
    return {"path": path, **d.upload_target(path)}


@app.put("/api/local-upload/{path:path}")
async def local_upload(path: str, request: Request) -> dict:
    """Development only: the upload target of the SQLite database."""
    d = dbm.from_env()
    if not isinstance(d, dbm.LocalDB) or not UPLOAD_RE.match(path):
        raise HTTPException(404, "not available")
    body = await request.body()
    if len(body) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "file too large")
    d.put_upload(path, body)
    return {"ok": True}


@app.post("/api/analyze")
async def analyze_uploaded(request: Request) -> JSONResponse:
    d = dbm.from_env()
    if d is None:
        raise HTTPException(503, "full-song uploads are not configured")
    body = await request.json()
    path = str(body.get("path", ""))
    if not UPLOAD_RE.match(path):
        raise HTTPException(400, "bad upload path")
    keep = stems_on(d)
    try:
        wav = d.take_upload(path, keep=keep)
    except dbm.NotFound as e:
        raise HTTPException(400, "upload not found") from e
    full, rights = bool(body.get("full_track", True)), bool(body.get("rights_confirmed"))
    try:
        if len(wav) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "file too large")
        out = run_analysis(wav, full_track=full, rights_confirmed=rights)
    except Exception:
        if keep:
            d.drop_upload(path)
        raise
    if keep and out.get("status") != "rejected":
        # the stems worker splits the song into drums, bass, vocals and other,
        # then scores it again with that evidence (docs/STEMS_PLAN.md)
        cid = path[len("check/"):-len(".wav")]
        d.add_check({"id": cid, "path": path, "full_track": full, "rights_confirmed": rights})
        out["stems"] = {"id": cid, "status": "waiting"}
    elif keep:
        d.drop_upload(path)
    return JSONResponse(out)


@app.get("/api/check/{check_id}")
def check_status(check_id: str) -> dict:
    """The stems version of a song check: waiting, working, done (with the new
    profile) or failed."""
    d = dbm.from_env()
    if d is None or not CHECK_RE.match(check_id):
        raise HTTPException(404, "not found")
    row = d.check(check_id)
    if row is None:
        raise HTTPException(404, "not found")
    return {"id": check_id, "status": row["status"], "result": row.get("result"), "error": row.get("error")}


@app.post("/api/analyze-direct")
async def analyze_direct(request: Request) -> JSONResponse:
    wav = await request.body()
    if len(wav) > DIRECT_MAX_BYTES:
        raise HTTPException(413, "excerpt too large for direct upload")
    rights = request.query_params.get("rights_confirmed") == "1"
    return JSONResponse(run_analysis(wav, full_track=False, rights_confirmed=rights))


__all__ = ["app", "decode", "run_analysis"]
