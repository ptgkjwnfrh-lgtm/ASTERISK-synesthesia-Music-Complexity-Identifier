import base64
import hashlib
import hmac
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import web.app as web  # noqa: E402
from web import storage as st  # noqa: E402

RW = "vercel_blob_rw_AbC123store_secretpart"


def test_client_token_is_signed_and_scoped():
    tok = st.client_token(RW, "uploads/x.wav", max_bytes=web.MAX_UPLOAD_BYTES, content_types=["audio/wav"],
                          ttl_s=web.TOKEN_TTL_S, now_ms=1_000)
    prefix = "vercel_blob_client_AbC123store_"
    assert tok.startswith(prefix)
    sig, p64 = base64.b64decode(tok[len(prefix):]).decode().split(".", 1)
    assert hmac.compare_digest(sig, hmac.new(RW.encode(), p64.encode(), hashlib.sha256).hexdigest())
    payload = json.loads(base64.b64decode(p64))
    assert payload["pathname"] == "uploads/x.wav"
    assert payload["validUntil"] == 1_000 + web.TOKEN_TTL_S * 1000
    assert payload["maximumSizeInBytes"] == web.MAX_UPLOAD_BYTES
    assert "allowOverwrite" not in payload
    tok2 = st.BlobStorage(RW).client_token("library/x/play.mp3", max_bytes=10, content_types=["audio/mpeg"])
    p2 = json.loads(base64.b64decode(base64.b64decode(tok2[len(prefix):]).decode().split(".", 1)[1]))
    assert p2["allowOverwrite"] is True and p2["addRandomSuffix"] is False


def test_upload_url_must_belong_to_store():
    s = st.BlobStorage(RW)
    assert web._check_upload_path("https://abc123store.private.blob.vercel-storage.com/uploads/a-x.wav", s) == "uploads/a-x.wav"
    for bad in ["https://evil.example.com/uploads/a.wav",
                "http://abc123store.private.blob.vercel-storage.com/uploads/a.wav",
                "https://abc123store.private.blob.vercel-storage.com/library/a.wav"]:
        with pytest.raises(web.HTTPException):
            web._check_upload_path(bad, s)


def test_routes_without_blob_store(monkeypatch):
    monkeypatch.delenv("BLOB_READ_WRITE_TOKEN", raising=False)
    monkeypatch.delenv("ASTERISK_DATA_DIR", raising=False)
    c = TestClient(web.app)
    assert "ASTERISK" in c.get("/").text
    assert "Studio" in c.get("/studio").text
    h = c.get("/api/health").json()
    assert h["ok"] and h["full_track_uploads"] is False
    assert c.post("/api/upload-token", json={"type": "blob.generate-client-token"}).status_code == 503
    assert c.get("/api/studio/config").json()["enabled"] is False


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
