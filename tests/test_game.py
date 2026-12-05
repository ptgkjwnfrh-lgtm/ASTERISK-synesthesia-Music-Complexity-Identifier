import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import web.app as web  # noqa: E402
from web import db as dbm  # noqa: E402
from web import game  # noqa: E402

from test_web import _wav  # noqa: E402

PLAYER = "0b7f4c1e-2a9d-4e1b-9c3f-5d6e7f8a9b0c"


@pytest.fixture
def client(tmp_path, monkeypatch):
    for k in ("SUPABASE_URL", "SUPABASE_SECRET_KEY", "SUPABASE_SERVICE_ROLE_KEY", "JAMENDO_CLIENT_ID"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ASTERISK_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("CRON_SECRET", "s" * 24)
    dbm.reset(); game._cache.clear()
    yield TestClient(web.app)
    dbm.reset(); game._cache.clear()


def _seed(n: int = 6) -> list[str]:
    d = dbm.from_env()
    ids = [f"jamendo-{100 + i}" for i in range(n)]
    for i, sid in enumerate(ids):
        d.upsert_song({"id": sid, "source": "jamendo", "source_id": str(100 + i), "title": f"t{i}", "artist": "a",
                       "license_url": "https://creativecommons.org/licenses/by/4.0/", "audio_url": f"https://x.jamendo.com/{i}.mp3",
                       "status": "ready", "family": sid, "split": "train", "duration_s": 120.0,
                       "features": {"x": float(i)}, "valid_features": 1, "added_at": float(i)})
    return ids


def test_songs_taps_and_progress(client):
    ids = _seed()
    songs = client.get("/api/game/songs").json()["songs"]
    assert {s["id"] for s in songs} == set(ids) and songs[0]["license_url"]
    item = {"axis": "rhythm_meter", "a": ids[0], "b": ids[1], "outcome": "a_more", "rt_ms": 9000}
    r = client.post("/api/game/taps", json={"player": PLAYER, "items": [{**item, "client_id": f"c{i}"} for i in range(3)]})
    assert r.json() == {"saved": 3}
    # the same tap sent twice is kept once
    client.post("/api/game/taps", json={"player": PLAYER, "items": [{**item, "client_id": "c0"}]})
    for bad in [{**item, "outcome": "maybe"}, {**item, "b": ids[0]}, {**item, "axis": "vibes"}, {**item, "a": "../x"}]:
        assert client.post("/api/game/taps", json={"player": PLAYER, "items": [bad]}).status_code == 400
    assert client.post("/api/game/taps", json={"player": "<script>", "items": [item]}).status_code == 400
    assert client.post("/api/game/taps", json={"player": PLAYER, "items": []}).status_code == 400
    p = client.get("/api/game/progress").json()
    assert p["songs"] == 6 and p["taps"] == {"rhythm_meter": 3} and p["ready"] == []


def test_training_with_too_little_data_explains_what_is_missing(client):
    ids = _seed()
    client.post("/api/game/taps", json={"player": PLAYER, "items": [{"axis": "rhythm_meter", "a": ids[0], "b": ids[1],
                                                                       "outcome": "b_more"}]})
    assert client.get("/api/cron/train").status_code == 401
    assert client.get("/api/cron/train", headers={"authorization": "Bearer wrong"}).status_code == 401
    r = client.get("/api/cron/train", headers={"authorization": "Bearer " + "s" * 24})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["model_saved"] is False and j["taps"] == 1
    rhythm = j["axes"]["rhythm_meter"]
    assert rhythm["trained"] is False and rhythm["need"]
    assert dbm.from_env().latest_model()["report"]["judgements_total"] == 1


def test_grow_needs_a_catalog_key(client):
    r = client.get("/api/cron/grow", headers={"authorization": "Bearer " + "s" * 24})
    assert r.status_code == 200 and r.json()["added"] == [] and "JAMENDO_CLIENT_ID" in r.json()["note"]


def test_ingest_measures_and_admits_a_song(client):
    d = dbm.from_env()
    meta = {"id": "jamendo-1", "source": "jamendo", "source_id": "1", "title": "T", "artist": "A",
            "license_url": "https://creativecommons.org/licenses/by/4.0/", "page_url": "", "audio_url": ""}
    out = game.ingest(d, meta, audio=_wav(70, music=True))
    row = {s["id"]: s for s in d.songs(None)}["jamendo-1"]
    assert row["status"] == out["status"]
    if out["status"] == "ready":
        assert row["valid_features"] > 0 and row["split"] and row["family"] == "jamendo-1"
    else:
        assert row["reasons"]
    bad = game.ingest(d, {**meta, "id": "jamendo-2"}, audio=b"not audio")
    assert bad["status"] == "rejected" and bad["reasons"][0].startswith("error:")
