"""Web front end and HTTP API for the complexity profile (spec §17), plus the
rating studio (``/studio``) used to collect listener judgements and train.

Analysis upload paths:

* ``/api/upload-token`` + ``/api/analyze`` — the browser decodes the file,
  resamples it to the analysis rate, uploads it to the private Blob store with
  a short-lived scoped token, and asks the API to analyse that object. The
  object is deleted as soon as it has been read. Needs
  ``BLOB_READ_WRITE_TOKEN``; allows full tracks up to 12 min.
* ``/api/analyze-direct`` — the WAV is the request body. Function request
  bodies are capped at 4.5 MB, so this path takes excerpts only and the
  full-track axis (form) is reported out of scope.

Analysis audio is not kept. The latest bundle trained in the studio is used
when present; until its axes pass the release gates they are marked
research-only, and the abstention rule still applies.
"""

from __future__ import annotations

import hashlib
import io
import os
import sys
import time
import urllib.parse
import uuid
from pathlib import Path

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")

_ROOT = Path(__file__).resolve().parent.parent
for _p in (_ROOT / "src", _ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from asterisk_complexity import MODEL_VERSION, __version__  # noqa: E402
from web import storage as st  # noqa: E402
from web.studio_routes import _clean, load_bundle, router as studio_router  # noqa: E402

MAX_UPLOAD_BYTES = 80 * 1024 * 1024  # 12 min of 22.05 kHz stereo 16-bit WAV is ~64 MB
DIRECT_MAX_BYTES = 4_400_000
TOKEN_TTL_S = 600

app = FastAPI(title="ASTERISK synesthesia", version=__version__, docs_url="/api/docs", openapi_url="/api/openapi.json")
app.include_router(studio_router)
_HERE = Path(__file__).parent
app.mount("/static", StaticFiles(directory=_HERE / "static"), name="static")
_INDEX = (_HERE / "index.html").read_text(encoding="utf-8")
_STUDIO = (_HERE / "studio.html").read_text(encoding="utf-8")


def _blob() -> st.BlobStorage | None:
    s = st.from_env()
    return s if isinstance(s, st.BlobStorage) else None


def _check_upload_path(url: str, s: st.BlobStorage) -> str:
    u = urllib.parse.urlparse(url)
    host = (u.hostname or "").lower()
    pathname = urllib.parse.unquote(u.path.lstrip("/"))
    if u.scheme != "https" or host != urllib.parse.urlparse(s.base).hostname or not pathname.startswith("uploads/"):
        raise HTTPException(400, "url is not an upload in this store")
    return pathname


# --------------------------------------------------------------------------- analysis


def run_analysis(wav: bytes, *, full_track: bool, rights_confirmed: bool, research: bool = False) -> dict:
    import soundfile as sf

    from asterisk_complexity.admission import AssetKind, RightsRecord, RightsRegistry
    from asterisk_complexity.audio import from_array
    from asterisk_complexity.policy import load_policy
    from asterisk_complexity.profile import analyze

    try:
        data, sr = sf.read(io.BytesIO(wav), always_2d=True, dtype="float32")
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"could not decode audio: {e}") from e
    if data.shape[1] > 2:
        raise HTTPException(400, "more than two channels are out of scope")
    audio = from_array(data.T, sr, sha256=hashlib.sha256(wav).hexdigest())
    asset_id = "web_" + uuid.uuid4().hex[:12]
    reg = RightsRegistry()
    if rights_confirmed:
        reg.grant(RightsRecord(asset_id, True, True, source="web-declaration"))
    bundle = load_bundle()
    t0 = time.time()
    out = analyze(audio, asset_id, kind=AssetKind.FULL_MASTER, rights=reg, bundle=bundle, policy=load_policy(),
                  full_track=full_track, include_features=True, research_estimates=research)
    out["input"] = {"full_track": full_track, "duration_s": round(audio.duration_s, 2), "channels": int(data.shape[1]),
                    "received_sr": int(sr), "analysis_seconds": round(time.time() - t0, 2)}
    out["bundle"] = None if bundle is None else {k: bundle.provenance.get(k) for k in
                                                 ("trained_at", "tracks", "judgements", "raters")}
    return _clean(out)


# --------------------------------------------------------------------------- routes


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return _INDEX


@app.get("/studio", response_class=HTMLResponse)
def studio_page() -> str:
    return _STUDIO


@app.get("/api/health")
def health() -> dict:
    b = load_bundle()
    return {"ok": True, "package": __version__, "model_version": MODEL_VERSION,
            "full_track_uploads": _blob() is not None, "direct_max_bytes": DIRECT_MAX_BYTES,
            "trained_axes": [] if b is None else sorted(a.value for a in b.axes)}


@app.post("/api/upload-token")
async def upload_token(request: Request) -> JSONResponse:
    s = _blob()
    if s is None:
        raise HTTPException(503, "full-track uploads are not configured")
    body = await request.json()
    if body.get("type") != "blob.generate-client-token":
        raise HTTPException(400, "unsupported event")
    pathname = f"uploads/{uuid.uuid4().hex}.wav"
    token = s.client_token(pathname, max_bytes=MAX_UPLOAD_BYTES, content_types=["audio/wav", "audio/x-wav"],
                           ttl_s=TOKEN_TTL_S)
    return JSONResponse({"type": "blob.generate-client-token", "clientToken": token, "pathname": pathname,
                         "storeId": s.store_id})


@app.post("/api/analyze")
async def analyze_uploaded(request: Request) -> JSONResponse:
    from web.studio_routes import role_for

    s = _blob()
    if s is None:
        raise HTTPException(503, "full-track uploads are not configured")
    body = await request.json()
    pathname = _check_upload_path(str(body.get("url", "")), s)
    try:
        wav = s.get(pathname)
    except st.NotFound as e:
        raise HTTPException(400, "upload not found") from e
    finally:
        s.delete([pathname])
    if len(wav) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "file too large")
    research = bool(body.get("research")) and role_for(request.headers.get("x-studio-code")) is not None
    return JSONResponse(run_analysis(wav, full_track=bool(body.get("full_track", True)),
                                     rights_confirmed=bool(body.get("rights_confirmed")), research=research))


@app.post("/api/analyze-direct")
async def analyze_direct(request: Request) -> JSONResponse:
    from web.studio_routes import role_for

    wav = await request.body()
    if len(wav) > DIRECT_MAX_BYTES:
        raise HTTPException(413, "excerpt too large for direct upload")
    rights = request.query_params.get("rights_confirmed") == "1"
    research = request.query_params.get("research") == "1" and role_for(request.headers.get("x-studio-code")) is not None
    return JSONResponse(run_analysis(wav, full_track=False, rights_confirmed=rights, research=research))


__all__ = ["app", "run_analysis", "np"]
