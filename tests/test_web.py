import base64
import hashlib
import hmac
import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

_spec = importlib.util.spec_from_file_location("web_app", Path(__file__).parent.parent / "web" / "app.py")
web = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(web)

RW = "vercel_blob_rw_AbC123store_secretpart"


def test_client_token_is_signed_and_scoped():
    tok = web.client_token(RW, "uploads/x.wav", now_ms=1_000)
    prefix = "vercel_blob_client_AbC123store_"
    assert tok.startswith(prefix)
    sig, p64 = base64.b64decode(tok[len(prefix):]).decode().split(".", 1)
    assert hmac.compare_digest(sig, hmac.new(RW.encode(), p64.encode(), hashlib.sha256).hexdigest())
    payload = json.loads(base64.b64decode(p64))
    assert payload["pathname"] == "uploads/x.wav"
    assert payload["validUntil"] == 1_000 + web.TOKEN_TTL_S * 1000
    assert payload["maximumSizeInBytes"] == web.MAX_UPLOAD_BYTES


def test_blob_url_must_belong_to_store():
    web._check_blob_url("https://abc123store.private.blob.vercel-storage.com/uploads/a-x.wav", RW)
    for bad in ["https://evil.example.com/uploads/a.wav",
                "http://abc123store.private.blob.vercel-storage.com/uploads/a.wav",
                "https://abc123store.private.blob.vercel-storage.com/other/a.wav"]:
        with pytest.raises(web.HTTPException):
            web._check_blob_url(bad, RW)


def test_routes_without_blob_store(monkeypatch):
    monkeypatch.delenv("BLOB_READ_WRITE_TOKEN", raising=False)
    c = TestClient(web.app)
    assert "ASTERISK" in c.get("/").text
    h = c.get("/api/health").json()
    assert h["ok"] and h["full_track_uploads"] is False
    assert c.post("/api/upload-token", json={"type": "blob.generate-client-token"}).status_code == 503


def test_direct_upload_short_clip_is_rejected_not_scored():
    import soundfile as sf

    sr = 22050
    t = np.arange(sr * 5) / sr
    buf = io.BytesIO()
    sf.write(buf, (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr, format="WAV", subtype="PCM_16")
    r = TestClient(web.app).post("/api/analyze-direct?rights_confirmed=1", content=buf.getvalue())
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "rejected" and j["overall_score"] is None
    assert "too_short" in j["admission"]["reasons"]
    assert j["input"]["full_track"] is False
