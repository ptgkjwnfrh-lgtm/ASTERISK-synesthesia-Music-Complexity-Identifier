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
from web import studio_routes  # noqa: E402
from web.storage import LocalStorage, _slice  # noqa: E402

OWNER, LISTENER = "owner-code-1", "listen-code-1"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("BLOB_READ_WRITE_TOKEN", raising=False)
    monkeypatch.setenv("ASTERISK_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("STUDIO_CODE", LISTENER)
    monkeypatch.setenv("OWNER_CODE", OWNER)
    studio_routes._cache.clear()
    yield TestClient(web.app)
    studio_routes._cache.clear()


def _h(code):
    return {"x-studio-code": code}


def _seed_tracks(root: Path, n: int = 6):
    s = LocalStorage(root)
    idx = {"tracks": {}}
    for i in range(n):
        tid = f"{i:016x}"
        s.put(f"library/{tid}/play.wav", b"RIFF" + bytes(100), "audio/wav")
        s.put_json(f"library/{tid}/features.json", {"features": {"x": float(i)}})
        idx["tracks"][tid] = {"id": tid, "title": f"t{i}", "family": tid, "split": "train", "duration_s": 120.0,
                              "play": f"library/{tid}/play.wav", "play_type": "audio/wav", "added": i,
                              "valid_features": 1}
    s.put_json("library/index.json", idx)
    return list(idx["tracks"])


def test_codes_and_roles(client):
    assert client.get("/api/studio/config").json()["enabled"] is True
    assert client.post("/api/studio/login", json={"code": "nope"}).status_code == 401
    assert client.post("/api/studio/login", json={"code": LISTENER}).json()["role"] == "listener"
    assert client.post("/api/studio/login", json={"code": OWNER}).json()["role"] == "owner"
    assert client.get("/api/studio/tracks").status_code == 401
    assert client.get("/api/studio/library", headers=_h(LISTENER)).status_code == 403
    assert client.get("/api/studio/library", headers=_h(OWNER)).status_code == 200


def test_listening_and_judgements(client, tmp_path):
    ids = _seed_tracks(tmp_path)
    tr = client.get("/api/studio/tracks", headers=_h(LISTENER)).json()["tracks"]
    assert {t["id"] for t in tr} == set(ids) and "title" not in tr[0]
    r = client.get(f"/api/studio/audio/{ids[0]}?k={LISTENER}", headers={"range": "bytes=0-9"})
    assert r.status_code == 206 and len(r.content) == 10
    item = {"axis": "rhythm_meter", "a": ids[0], "b": ids[1], "outcome": "a_more", "rt_ms": 9000}
    r = client.post("/api/studio/judgements", headers=_h(LISTENER), json={"rater": "Ada", "items": [item] * 3})
    assert r.json() == {"saved": 3}
    for bad in [{**item, "outcome": "maybe"}, {**item, "b": ids[0]}, {**item, "axis": "vibes"}, {**item, "a": "../x"}]:
        assert client.post("/api/studio/judgements", headers=_h(LISTENER),
                           json={"rater": "Ada", "items": [bad]}).status_code == 400
    assert client.post("/api/studio/judgements", headers=_h(LISTENER),
                       json={"rater": "<script>", "items": [item]}).status_code == 400
    assert len(studio_routes._load_judgements(LocalStorage(tmp_path))) == 3


def test_training_with_too_little_data_explains_what_is_missing(client, tmp_path):
    ids = _seed_tracks(tmp_path)
    client.post("/api/studio/judgements", headers=_h(LISTENER),
                json={"rater": "Ada", "items": [{"axis": "rhythm_meter", "a": ids[0], "b": ids[1], "outcome": "b_more"}]})
    r = client.post("/api/studio/train", headers=_h(OWNER), json={})
    assert r.status_code == 200
    j = r.json()
    assert j["bundle_saved"] is False and j["judgements_total"] == 1
    rhythm = j["axes"]["rhythm_meter"]
    assert rhythm["trained"] is False and rhythm["need"]
    assert client.get("/api/studio/report", headers=_h(LISTENER)).json()["trained_at"] == j["trained_at"]


def test_upload_flow_local(client):
    import soundfile as sf

    sr = 22050
    t = np.arange(sr * 70) / sr
    rng = np.random.default_rng(0)
    beat = (np.sin(2 * np.pi * 2 * t) > 0.95) * rng.normal(0, 0.4, t.size)
    chord = sum(0.12 * np.sin(2 * np.pi * f * t * (1 + 0.002 * np.sin(t))) for f in (220, 277.2, 329.6))
    y = np.stack([beat + chord, beat + 0.9 * chord]).T.astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    wav = buf.getvalue()
    import hashlib

    sha = hashlib.sha256(wav).hexdigest()
    assert client.post("/api/studio/track/begin", headers=_h(OWNER),
                       json={"sha256": sha, "rights": False, "ext": "wav"}).status_code == 400
    b = client.post("/api/studio/track/begin", headers=_h(OWNER), json={"sha256": sha, "rights": True, "ext": "wav"}).json()
    assert b["mode"] == "local" and not b["exists"]
    for kind in ("play", "wav"):
        assert client.put(f"/api/studio/track/{b['id']}/local/{kind}?ext=wav", headers=_h(OWNER), content=wav).status_code == 200
    r = client.post(f"/api/studio/track/{b['id']}/finish", headers=_h(OWNER), json={"title": "Test", "ext": "wav"})
    assert r.status_code == 200, r.text
    j = r.json()
    lib = client.get("/api/studio/library", headers=_h(OWNER)).json()
    if j["admitted"]:
        assert lib["tracks"][0]["id"] == b["id"] and j["valid_features"] > 0
        again = client.post("/api/studio/track/begin", headers=_h(OWNER), json={"sha256": sha, "rights": True, "ext": "wav"})
        assert again.json()["exists"] is True
        assert client.post(f"/api/studio/track/{b['id']}/delete", headers=_h(OWNER)).json()["deleted"] is True
    else:
        assert lib["rejected"] and j["reasons"]


def test_range_slicing():
    data = bytes(range(100))
    status, h, body = _slice(data, "bytes=10-19")
    assert status == 206 and b"".join(body) == data[10:20] and h["content-range"] == "bytes 10-19/100"
    status, h, body = _slice(data, "bytes=-5")
    assert b"".join(body) == data[-5:]
    status, _, body = _slice(data, None)
    assert status == 200 and b"".join(body) == data


def test_plan_runs(client):
    r = client.post("/api/studio/plan", headers=_h(OWNER), json={"tracks": 60, "listeners": 3, "judgements_per_track": 8})
    assert r.status_code == 200
    j = r.json()
    assert j["total_judgements"] > 0 and j["listening_hours"] > 0 and j["checks"]
