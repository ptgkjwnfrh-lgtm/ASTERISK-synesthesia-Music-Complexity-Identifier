"""Web front end and HTTP API for the complexity profile (spec §17).

Two upload paths:

* ``/api/upload-token`` + ``/api/analyze`` — the browser decodes the file,
  resamples it to the analysis rate, uploads it to a private Vercel Blob store
  with a short-lived client token, and asks the API to analyse that object.
  The object is deleted as soon as it has been read. Used when
  ``BLOB_READ_WRITE_TOKEN`` is configured; allows full tracks up to 12 min.
* ``/api/analyze-direct`` — the WAV is the request body. Function request
  bodies are capped at 4.5 MB, so this path takes excerpts only and the
  full-track axis (form) is reported out of scope.

No audio is kept. No listener-trained model bundle is deployed yet, so every
axis abstains and the response carries the evidence layer instead.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import os
import sys
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")

_ROOT = Path(__file__).resolve().parent.parent
if (_ROOT / "src").is_dir() and str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

import numpy as np  # noqa: E402
from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse  # noqa: E402

from asterisk_complexity import MODEL_VERSION, __version__  # noqa: E402

BLOB_API = "https://vercel.com/api/blob"
BLOB_API_VERSION = "13"
MAX_UPLOAD_BYTES = 80 * 1024 * 1024  # 12 min of 22.05 kHz stereo 16-bit WAV is ~64 MB
DIRECT_MAX_BYTES = 4_400_000
TOKEN_TTL_S = 600

app = FastAPI(title="ASTERISK synesthesia", version=__version__, docs_url="/api/docs", openapi_url="/api/openapi.json")
_INDEX = (Path(__file__).parent / "index.html").read_text(encoding="utf-8")


# --------------------------------------------------------------------------- blob helpers


def _rw_token() -> str | None:
    return os.environ.get("BLOB_READ_WRITE_TOKEN") or None


def _store_id(rw: str) -> str:
    parts = rw.split("_")
    if len(parts) < 4 or not parts[3]:
        raise HTTPException(500, "blob store misconfigured")
    return parts[3]


def client_token(rw: str, pathname: str, *, max_bytes: int = MAX_UPLOAD_BYTES, ttl_s: int = TOKEN_TTL_S,
                 now_ms: int | None = None) -> str:
    """Scoped upload token in the format of ``@vercel/blob`` client uploads.

    The payload is base64 JSON signed with HMAC-SHA256 under the read-write
    token; the store verifies the signature and enforces the limits inside.
    """
    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    payload = {
        "pathname": pathname,
        "maximumSizeInBytes": max_bytes,
        "allowedContentTypes": ["audio/wav", "audio/x-wav"],
        "addRandomSuffix": True,
        "validUntil": now_ms + ttl_s * 1000,
    }
    p64 = base64.b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode()
    sig = hmac.new(rw.encode(), p64.encode(), hashlib.sha256).hexdigest()
    return f"vercel_blob_client_{_store_id(rw)}_" + base64.b64encode(f"{sig}.{p64}".encode()).decode()


def _check_blob_url(url: str, rw: str) -> None:
    u = urllib.parse.urlparse(url)
    host = (u.hostname or "").lower()
    store = _store_id(rw).lower()
    ok_hosts = {f"{store}.private.blob.vercel-storage.com", f"{store}.public.blob.vercel-storage.com"}
    if u.scheme != "https" or host not in ok_hosts or not u.path.startswith("/uploads/"):
        raise HTTPException(400, "url is not an upload in this store")


def _blob_get(url: str, rw: str) -> bytes:
    req = urllib.request.Request(url, headers={"authorization": f"Bearer {rw}"})
    with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 (host checked above)
        data = r.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "file too large")
    return data


def _blob_delete(url: str, rw: str) -> None:
    body = json.dumps({"urls": [url]}).encode()
    req = urllib.request.Request(f"{BLOB_API}/delete", data=body, method="POST", headers={
        "authorization": f"Bearer {rw}", "content-type": "application/json",
        "x-api-version": BLOB_API_VERSION, "x-vercel-blob-store-id": _store_id(rw)})
    try:
        urllib.request.urlopen(req, timeout=20).read()  # noqa: S310
    except Exception:  # noqa: BLE001 — deletion failure must not hide the result
        pass


# --------------------------------------------------------------------------- analysis


def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if obj is None or isinstance(obj, (str, int, bool)):
        return obj
    return str(obj)


def run_analysis(wav: bytes, *, full_track: bool, rights_confirmed: bool) -> dict:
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
    t0 = time.time()
    out = analyze(audio, asset_id, kind=AssetKind.FULL_MASTER, rights=reg, bundle=None, policy=load_policy(),
                  full_track=full_track, include_features=True)
    out["input"] = {"full_track": full_track, "duration_s": round(audio.duration_s, 2), "channels": int(data.shape[1]),
                    "received_sr": int(sr), "analysis_seconds": round(time.time() - t0, 2)}
    return _clean(out)


# --------------------------------------------------------------------------- routes


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return _INDEX


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "package": __version__, "model_version": MODEL_VERSION,
            "full_track_uploads": _rw_token() is not None, "direct_max_bytes": DIRECT_MAX_BYTES}


@app.post("/api/upload-token")
async def upload_token(request: Request) -> JSONResponse:
    rw = _rw_token()
    if rw is None:
        raise HTTPException(503, "full-track uploads are not configured")
    body = await request.json()
    if body.get("type") != "blob.generate-client-token":
        raise HTTPException(400, "unsupported event")
    pathname = f"uploads/{uuid.uuid4().hex}.wav"
    return JSONResponse({"type": "blob.generate-client-token", "clientToken": client_token(rw, pathname),
                         "pathname": pathname, "storeId": _store_id(rw)})


@app.post("/api/analyze")
async def analyze_uploaded(request: Request) -> JSONResponse:
    rw = _rw_token()
    if rw is None:
        raise HTTPException(503, "full-track uploads are not configured")
    body = await request.json()
    url = str(body.get("url", ""))
    _check_blob_url(url, rw)
    try:
        wav = _blob_get(url, rw)
    finally:
        _blob_delete(url, rw)
    return JSONResponse(run_analysis(wav, full_track=bool(body.get("full_track", True)),
                                     rights_confirmed=bool(body.get("rights_confirmed"))))


@app.post("/api/analyze-direct")
async def analyze_direct(request: Request) -> JSONResponse:
    wav = await request.body()
    if len(wav) > DIRECT_MAX_BYTES:
        raise HTTPException(413, "excerpt too large for direct upload")
    rights = request.query_params.get("rights_confirmed") == "1"
    return JSONResponse(run_analysis(wav, full_track=False, rights_confirmed=rights))
