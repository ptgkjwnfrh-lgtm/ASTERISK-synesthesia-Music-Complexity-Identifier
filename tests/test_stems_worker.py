"""ASTERISK's built-in stem splitter: song checks go through the stems worker
and come back scored with stem evidence."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import web.app as web  # noqa: E402
from web import db as dbm  # noqa: E402
from web import game  # noqa: E402
from worker import stems_worker  # noqa: E402

from asterisk_complexity.axes import Axis  # noqa: E402
from asterisk_complexity.explain import literal_evidence, phrase  # noqa: E402
from asterisk_complexity.features import AXIS_FEATURES  # noqa: E402
from asterisk_complexity.stems import stem_feature_names  # noqa: E402

from test_web import _wav  # noqa: E402


class SplitInHalf:
    """Stand-in for Demucs: drums and other get half the mix each."""
    name = "fake"

    def separate(self, audio):
        x = audio.stereo
        z = np.zeros_like(x)
        return {"drums": 0.5 * x, "bass": z, "other": 0.5 * x, "vocals": z}


@pytest.fixture
def local(tmp_path, monkeypatch):
    for k in ("SUPABASE_URL", "SUPABASE_SECRET_KEY", "SUPABASE_SERVICE_ROLE_KEY", "ASTERISK_STEMS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ASTERISK_DATA_DIR", str(tmp_path))
    dbm.reset(); game._cache.clear()
    dbm.from_env().beat("stems")  # the worker is up
    yield TestClient(web.app), tmp_path
    dbm.reset(); game._cache.clear()


def _upload(client, seconds=60.0):
    t = client.post("/api/upload-target").json()
    assert client.put(t["url"], content=_wav(seconds, music=True)).status_code == 200
    return t["path"]


def test_a_song_check_is_scored_again_with_stems(local):
    client, root = local
    path = _upload(client)
    r = client.post("/api/analyze", json={"path": path, "rights_confirmed": True, "full_track": True}).json()
    assert r["status"] != "rejected" and r["stems_used"] is False
    cid = r["stems"]["id"]
    assert client.get(f"/api/check/{cid}").json()["status"] == "waiting"
    assert (root / "uploads" / path).is_file()  # kept for the worker

    d = dbm.from_env()
    assert stems_worker.step(d, SplitInHalf()) == {"id": cid, "status": "done"}
    j = client.get(f"/api/check/{cid}").json()
    assert j["status"] == "done" and j["result"]["stems_used"] is True
    assert "drums" in j["result"]["stems"]["passed"] and "vocals" not in j["result"]["stems"]["passed"]
    assert any(k.startswith("stem_drums.") for k in j["result"]["stem_features"])
    assert not (root / "uploads" / path).exists()  # audio gone once measured
    assert stems_worker.step(d, SplitInHalf()) is None  # nothing left to do


def test_a_failed_split_is_reported_and_the_audio_deleted(local):
    client, root = local
    path = _upload(client)
    cid = client.post("/api/analyze", json={"path": path, "rights_confirmed": True}).json()["stems"]["id"]

    class Broken:
        name = "broken"

        def separate(self, audio):
            raise MemoryError

    assert stems_worker.step(dbm.from_env(), Broken())["status"] == "failed"
    j = client.get(f"/api/check/{cid}").json()
    assert j["status"] == "failed" and j["error"] == "MemoryError"
    assert not (root / "uploads" / path).exists()


def test_rejected_songs_and_stems_off_keep_nothing(local, monkeypatch):
    client, root = local
    t = client.post("/api/upload-target").json()
    client.put(t["url"], content=_wav(5))
    r = client.post("/api/analyze", json={"path": t["path"], "rights_confirmed": True}).json()
    assert r["status"] == "rejected" and "stems" not in r and not (root / "uploads" / t["path"]).exists()

    monkeypatch.setenv("ASTERISK_STEMS", "0")
    path = _upload(client)
    r = client.post("/api/analyze", json={"path": path, "rights_confirmed": True}).json()
    assert "stems" not in r and not (root / "uploads" / path).exists()
    assert client.get("/api/check/" + "0" * 32).status_code == 404
    assert client.get("/api/check/../x").status_code == 404


def test_no_worker_no_waiting(local, monkeypatch):
    client, root = local
    assert client.get("/api/health").json()["stems_worker"] is True
    monkeypatch.setattr(web, "WORKER_FRESH_S", -1)  # last seen too long ago
    assert client.get("/api/health").json()["stems_worker"] is False
    path = _upload(client)
    r = client.post("/api/analyze", json={"path": path, "rights_confirmed": True}).json()
    assert "stems" not in r and not (root / "uploads" / path).exists()


def test_unfinished_checks_expire(local, monkeypatch):
    client, root = local
    path = _upload(client)
    cid = client.post("/api/analyze", json={"path": path, "rights_confirmed": True}).json()["stems"]["id"]
    d = dbm.from_env()
    assert game.expire_checks(d) == 0
    monkeypatch.setattr(game, "CHECK_MAX_AGE_S", -1)
    assert game.expire_checks(d) == 1
    assert client.get(f"/api/check/{cid}").json() == {"id": cid, "status": "failed", "result": None, "error": "timed_out"}
    assert not (root / "uploads" / path).exists()


def test_stem_evidence_reads_in_plain_words():
    name = stem_feature_names(Axis.RHYTHM_METER)[0]
    assert phrase(name)[0].endswith("in the drums")
    base = AXIS_FEATURES[Axis.RHYTHM_METER][0]
    assert literal_evidence({name: 2.0, base: 0.1}, {name, base}, k=1) == [phrase(name)[0]]
    assert phrase("not_a_feature") is None


def test_the_model_reads_stem_features_when_given():
    from asterisk_complexity.features import FeatureSet
    from asterisk_complexity.profile import feature_vector

    fs = FeatureSet()
    names = list(AXIS_FEATURES[Axis.RHYTHM_METER][:1]) + [stem_feature_names(Axis.RHYTHM_METER)[0]]
    assert np.isnan(feature_vector(fs, Axis.RHYTHM_METER, names)).all()
    x = feature_vector(fs, Axis.RHYTHM_METER, names, {names[1]: 0.7})
    assert np.isnan(x[0]) and x[1] == 0.7


def test_a_batch_run_does_the_work_then_stops_when_idle(local, monkeypatch):
    client, root = local
    path = _upload(client)
    cid = client.post("/api/analyze", json={"path": path, "rights_confirmed": True}).json()["stems"]["id"]
    import asterisk_complexity.stems as stems_mod

    monkeypatch.setattr(stems_mod, "DemucsSeparator", lambda model: SplitInHalf())
    monkeypatch.setattr(sys, "argv", ["stems_worker", "--budget", "600", "--linger", "0", "--idle", "0"])
    stems_worker.main()  # returns once there is nothing left to do
    assert client.get(f"/api/check/{cid}").json()["status"] == "done"
    assert dbm.from_env().last_beat("stems") is not None
