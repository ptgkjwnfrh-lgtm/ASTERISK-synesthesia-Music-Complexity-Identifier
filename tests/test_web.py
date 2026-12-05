import io
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import web.app as web  # noqa: E402
from web import db as dbm  # noqa: E402
from web import game  # noqa: E402


@pytest.fixture
def no_db(monkeypatch):
    for k in ("SUPABASE_URL", "SUPABASE_SECRET_KEY", "SUPABASE_SERVICE_ROLE_KEY", "ASTERISK_DATA_DIR"):
        monkeypatch.delenv(k, raising=False)
    dbm.reset(); game._cache.clear()
    yield TestClient(web.app)
    dbm.reset(); game._cache.clear()


@pytest.fixture
def local(tmp_path, monkeypatch):
    for k in ("SUPABASE_URL", "SUPABASE_SECRET_KEY", "SUPABASE_SERVICE_ROLE_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ASTERISK_DATA_DIR", str(tmp_path))
    dbm.reset(); game._cache.clear()
    yield TestClient(web.app)
    dbm.reset(); game._cache.clear()


def _wav(seconds: float, music: bool = False) -> bytes:
    import soundfile as sf

    sr = 22050
    t = np.arange(int(sr * seconds)) / sr
    if music:
        rng = np.random.default_rng(0)
        beat = (np.sin(2 * np.pi * 2 * t) > 0.95) * rng.normal(0, 0.4, t.size)
        chord = sum(0.12 * np.sin(2 * np.pi * f * t * (1 + 0.002 * np.sin(t))) for f in (220, 277.2, 329.6))
        y = np.stack([beat + chord, beat + 0.9 * chord]).T.astype(np.float32)
    else:
        y = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_pages_and_health_without_database(no_db):
    assert "How to play" in no_db.get("/").text
    assert "Pick a song" in no_db.get("/try").text
    h = no_db.get("/api/health").json()
    assert h["ok"] and h["database"] is None and h["full_track_uploads"] is False
    assert no_db.post("/api/upload-target").status_code == 503
    assert no_db.get("/api/game/songs").status_code == 503


def test_direct_upload_short_clip_is_rejected_not_scored(no_db):
    r = no_db.post("/api/analyze-direct?rights_confirmed=1", content=_wav(5))
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "rejected" and j["overall_score"] is None
    assert "too_short" in j["admission"]["reasons"]
    assert j["input"]["full_track"] is False


def test_full_song_upload_goes_through_the_database(local):
    assert local.get("/api/health").json()["database"] == "local"
    t = local.post("/api/upload-target").json()
    assert t["method"] == "PUT" and t["url"].startswith("/api/local-upload/check/")
    assert local.put(t["url"], content=_wav(5)).status_code == 200
    r = local.post("/api/analyze", json={"path": t["path"], "rights_confirmed": True, "full_track": True})
    assert r.status_code == 200 and r.json()["status"] == "rejected"
    # read once, then gone
    assert local.post("/api/analyze", json={"path": t["path"]}).status_code == 400
    assert local.post("/api/analyze", json={"path": "../game.sqlite"}).status_code == 400
    assert local.put("/api/local-upload/elsewhere/x.wav", content=b"x").status_code == 404
