"""The game's one database: songs, taps and trained models, plus a private
bucket for songs people analyse.

Production is a Supabase project (PostgREST and Storage over HTTPS with the
server's secret key; schema in ``supabase/migrations``). Development and
tests use SQLite and a folder with the same tables and calls.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SONG_COLUMNS = ("id", "source", "source_id", "title", "artist", "license_url", "page_url", "audio_url", "image_url", "duration_s",
                "family", "split", "fingerprint", "features", "valid_features", "status", "reasons", "added_at")
TAP_COLUMNS = ("player", "axis", "a", "b", "outcome", "pair_type", "rubric_version", "rt_ms", "play_a_s", "play_b_s",
               "knew_a", "knew_b", "client_id", "note", "extra")
BUCKET = "uploads"


class NotFound(Exception):
    pass


class DB:
    kind = "abstract"

    # songs
    def songs(self, status: str | tuple[str, ...] | None = "ready", columns: tuple[str, ...] = SONG_COLUMNS) -> list[dict]: ...
    def song_ids(self) -> set[str]: ...
    def upsert_song(self, row: dict) -> None: ...
    def delete_song(self, song_id: str) -> None: ...
    # taps
    def add_taps(self, rows: list[dict]) -> int: ...
    def taps(self) -> list[dict]: ...
    def tap_counts(self) -> dict[str, int]: ...
    # stem evidence (measurements only)
    def stems(self) -> list[dict]: ...
    def upsert_stems(self, row: dict) -> None: ...
    # models
    def save_model(self, bundle: dict | None, report: dict) -> None: ...
    def latest_model(self) -> dict | None: ...
    # uploads (analysis only; deleted once read)
    def upload_target(self, path: str) -> dict: ...
    def take_upload(self, path: str) -> bytes: ...


# --------------------------------------------------------------------------- Supabase


class SupabaseDB(DB):
    kind = "supabase"

    def __init__(self, url: str, key: str):
        self.url = url.rstrip("/")
        self.key = key
        self.host = urllib.parse.urlparse(self.url).hostname

    def _headers(self, extra: dict | None = None) -> dict:
        h = {"apikey": self.key}
        if self.key.startswith("eyJ"):  # legacy service_role JWT; new secret keys go in apikey alone
            h["authorization"] = f"Bearer {self.key}"
        h.update(extra or {})
        return h

    def _call(self, method: str, path: str, body=None, headers: dict | None = None, raw: bool = False):
        data = body if isinstance(body, (bytes, type(None))) else json.dumps(body, separators=(",", ":"), default=str).encode()
        h = self._headers(headers)
        if data is not None and not isinstance(body, bytes):
            h.setdefault("content-type", "application/json")
        req = urllib.request.Request(self.url + path, data=data, method=method, headers=h)
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 (fixed host)
                    out = r.read()
                if raw:
                    return out
                return json.loads(out) if out else None
            except urllib.error.HTTPError as e:
                if e.code == 404 or (e.code == 400 and "/storage/" in path and b"not_found" in (e.read() or b"")):
                    raise NotFound(path) from e
                if e.code < 500 or attempt == 2:
                    raise
            time.sleep(0.5 * (attempt + 1))
        return None

    def _select(self, table: str, query: dict) -> list[dict]:
        out, offset = [], 0
        while True:
            q = dict(query, limit="1000", offset=str(offset))
            rows = self._call("GET", f"/rest/v1/{table}?" + urllib.parse.urlencode(q)) or []
            out += rows
            if len(rows) < 1000:
                return out
            offset += 1000

    def songs(self, status="ready", columns=SONG_COLUMNS):
        q = {"select": ",".join(columns), "order": "added_at.asc"}
        if isinstance(status, (tuple, list)):
            q["status"] = f"in.({','.join(status)})"
        elif status:
            q["status"] = f"eq.{status}"
        return self._select("songs", q)

    def song_ids(self):
        return {r["id"] for r in self._select("songs", {"select": "id"})}

    def upsert_song(self, row):
        self._call("POST", "/rest/v1/songs?on_conflict=id", [row],
                   {"prefer": "resolution=merge-duplicates,return=minimal"})

    def delete_song(self, song_id):
        self._call("DELETE", "/rest/v1/songs?" + urllib.parse.urlencode({"id": f"eq.{song_id}"}))

    def add_taps(self, rows):
        if rows:
            self._call("POST", "/rest/v1/taps?on_conflict=client_id", rows,
                       {"prefer": "resolution=ignore-duplicates,return=minimal"})
        return len(rows)

    def taps(self):
        return self._select("taps", {"select": "player,axis,a,b,outcome,pair_type,note,extra,created_at", "order": "id.asc"})

    def tap_counts(self):
        rows = self._select("taps", {"select": "axis"})
        out: dict[str, int] = {}
        for r in rows:
            out[r["axis"]] = out.get(r["axis"], 0) + 1
        return out

    def stems(self):
        return self._select("stems", {"select": "song_id,model,version,passed,features,measured_at"})

    def upsert_stems(self, row):
        self._call("POST", "/rest/v1/stems?on_conflict=song_id", [row],
                   {"prefer": "resolution=merge-duplicates,return=minimal"})

    def save_model(self, bundle, report):
        self._call("POST", "/rest/v1/models", [{"bundle": bundle, "report": report}], {"prefer": "return=minimal"})

    def latest_model(self):
        rows = self._call("GET", "/rest/v1/models?select=trained_at,bundle,report&order=trained_at.desc&limit=1") or []
        return rows[0] if rows else None

    def upload_target(self, path):
        r = self._call("POST", f"/storage/v1/object/upload/sign/{BUCKET}/{urllib.parse.quote(path)}", {})
        return {"method": "PUT", "url": f"{self.url}/storage/v1{r['url']}", "headers": {"x-upsert": "true"}}

    def take_upload(self, path):
        try:
            return self._call("GET", f"/storage/v1/object/{BUCKET}/{urllib.parse.quote(path)}", raw=True)
        finally:
            try:
                self._call("DELETE", f"/storage/v1/object/{BUCKET}", {"prefixes": [path]})
            except Exception:  # noqa: BLE001 — a failed cleanup must not lose the analysis
                pass


# --------------------------------------------------------------------------- SQLite (development, tests)


class LocalDB(DB):
    kind = "local"

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.con = sqlite3.connect(self.root / "game.sqlite", check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        self.con.executescript("""
          create table if not exists songs (id text primary key, source text, source_id text, title text default '',
            artist text default '', license_url text default '', page_url text default '', audio_url text default '',
            image_url text default '',
            duration_s real, family text, split text, fingerprint text, features text, valid_features int,
            status text default 'pending', reasons text default '[]', added_at real);
          create table if not exists taps (id integer primary key autoincrement, player text, axis text, a text, b text,
            outcome text, pair_type text, rubric_version text, rt_ms real, play_a_s real, play_b_s real,
            knew_a int, knew_b int, client_id text unique, note text, extra text default '{}',
            created_at real);
          create table if not exists stems (song_id text primary key, model text, version text, checks text,
            passed text, features text, seconds real, measured_at real);
          create table if not exists models (id integer primary key autoincrement, trained_at real, bundle text, report text);
        """)

    def _row(self, r: sqlite3.Row) -> dict:
        d = dict(r)
        for k in ("features", "reasons", "bundle", "report", "extra", "checks", "passed"):
            if k in d and isinstance(d[k], str):
                d[k] = json.loads(d[k])
        return d

    def songs(self, status="ready", columns=SONG_COLUMNS):
        st = [] if not status else [status] if isinstance(status, str) else list(status)
        q = f"select {','.join(columns)} from songs" + (f" where status in ({','.join('?' * len(st))})" if st else "") \
            + " order by added_at"
        with self._lock:
            return [self._row(r) for r in self.con.execute(q, st)]

    def song_ids(self):
        with self._lock:
            return {r[0] for r in self.con.execute("select id from songs")}

    def upsert_song(self, row):
        row = dict(row)
        row.setdefault("added_at", time.time())
        for k in ("features", "reasons"):
            if k in row and not isinstance(row[k], str):
                row[k] = json.dumps(row[k])
        cols = [c for c in SONG_COLUMNS if c in row]
        sets = ",".join(f"{c}=excluded.{c}" for c in cols if c != "id")
        with self._lock, self.con:
            self.con.execute(f"insert into songs ({','.join(cols)}) values ({','.join('?' * len(cols))}) "
                             f"on conflict(id) do update set {sets}", [row[c] for c in cols])

    def delete_song(self, song_id):
        with self._lock, self.con:
            self.con.execute("delete from taps where a = ? or b = ?", (song_id, song_id))
            self.con.execute("delete from songs where id = ?", (song_id,))

    def add_taps(self, rows):
        with self._lock, self.con:
            for r in rows:
                self.con.execute(f"insert or ignore into taps ({','.join(TAP_COLUMNS)}, created_at) "
                                 f"values ({','.join('?' * (len(TAP_COLUMNS) + 1))})",
                                 [json.dumps(r.get(c) or {}) if c == "extra" else r.get(c) for c in TAP_COLUMNS]
                                 + [time.time()])
        return len(rows)

    def taps(self):
        with self._lock:
            return [self._row(r) for r in self.con.execute(
                "select player,axis,a,b,outcome,pair_type,note,extra,created_at from taps order by id")]

    def tap_counts(self):
        with self._lock:
            return {r[0]: r[1] for r in self.con.execute("select axis, count(*) from taps group by axis")}

    def stems(self):
        with self._lock:
            return [self._row(r) for r in self.con.execute(
                "select song_id,model,version,passed,features,measured_at from stems")]

    def upsert_stems(self, row):
        r = {**row, "measured_at": time.time()}
        for k in ("checks", "passed", "features"):
            r[k] = json.dumps(r.get(k))
        cols = ("song_id", "model", "version", "checks", "passed", "features", "seconds", "measured_at")
        with self._lock, self.con:
            self.con.execute(f"insert or replace into stems ({','.join(cols)}) values ({','.join('?' * len(cols))})",
                             [r.get(c) for c in cols])

    def save_model(self, bundle, report):
        with self._lock, self.con:
            self.con.execute("insert into models (trained_at, bundle, report) values (?,?,?)",
                             (time.time(), json.dumps(bundle) if bundle is not None else None, json.dumps(report)))

    def latest_model(self):
        with self._lock:
            r = self.con.execute("select trained_at,bundle,report from models order by id desc limit 1").fetchone()
        return self._row(r) if r else None

    def _upload_path(self, path: str) -> Path:
        p = (self.root / BUCKET / path).resolve()
        if (self.root / BUCKET).resolve() not in p.parents:
            raise ValueError("bad upload path")
        return p

    def upload_target(self, path):
        return {"method": "PUT", "url": f"/api/local-upload/{path}", "headers": {}}

    def put_upload(self, path: str, data: bytes) -> None:
        p = self._upload_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    def take_upload(self, path):
        p = self._upload_path(path)
        if not p.is_file():
            raise NotFound(path)
        try:
            return p.read_bytes()
        finally:
            p.unlink(missing_ok=True)


_db: list = []


def from_env() -> DB | None:
    """Supabase when ``SUPABASE_URL`` and ``SUPABASE_SECRET_KEY`` are set;
    SQLite in ``ASTERISK_DATA_DIR`` for development; otherwise none."""
    if _db:
        return _db[0]
    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_SECRET_KEY") or os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    d = os.environ.get("ASTERISK_DATA_DIR")
    db = SupabaseDB(url, key) if url and key else LocalDB(d) if d else None
    if db is not None:
        _db.append(db)
    return db


def reset() -> None:
    _db.clear()
