"""Object storage for the studio: a private Vercel Blob store in production,
a local directory for development and tests.

Everything is addressed by pathname. Blob REST calls follow the protocol of
the ``@vercel/blob`` client (API version 13).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

BLOB_API = "https://vercel.com/api/blob"
BLOB_API_VERSION = "13"


class NotFound(Exception):
    pass


class Storage:
    kind = "abstract"
    persistent = False

    def put(self, pathname: str, data: bytes, content_type: str) -> None: ...
    def get(self, pathname: str) -> bytes: ...
    def list(self, prefix: str) -> list[str]: ...
    def delete(self, pathnames: list[str]) -> None: ...
    def open_range(self, pathname: str, range_header: str | None): ...

    def put_json(self, pathname: str, obj) -> None:
        self.put(pathname, json.dumps(obj, separators=(",", ":"), default=str).encode(), "application/json")

    def get_json(self, pathname: str, default=None):
        try:
            return json.loads(self.get(pathname))
        except NotFound:
            return default

    def get_many_json(self, pathnames: list[str], workers: int = 16) -> list:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(lambda p: self.get_json(p), pathnames))

    def exists(self, pathname: str) -> bool:
        try:
            self.get(pathname)
            return True
        except NotFound:
            return False


class LocalStorage(Storage):
    kind = "local"

    def __init__(self, root: str | Path, persistent: bool = True):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.persistent = persistent

    def _p(self, pathname: str) -> Path:
        p = (self.root / pathname).resolve()
        if self.root.resolve() not in p.parents:
            raise ValueError("path escapes storage root")
        return p

    def put(self, pathname, data, content_type):
        p = self._p(pathname)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(p)

    def get(self, pathname):
        p = self._p(pathname)
        if not p.is_file():
            raise NotFound(pathname)
        return p.read_bytes()

    def list(self, prefix):
        base = self.root
        return sorted(str(p.relative_to(base)).replace(os.sep, "/") for p in base.rglob("*")
                      if p.is_file() and not p.name.endswith(".tmp")
                      and str(p.relative_to(base)).replace(os.sep, "/").startswith(prefix))

    def delete(self, pathnames):
        for n in pathnames:
            try:
                self._p(n).unlink()
            except FileNotFoundError:
                pass

    def open_range(self, pathname, range_header):
        data = self.get(pathname)
        return _slice(data, range_header)


def _slice(data: bytes, range_header: str | None):
    size = len(data)
    if range_header and range_header.startswith("bytes="):
        a, _, b = range_header[6:].split(",")[0].partition("-")
        start = int(a) if a else max(0, size - int(b))
        end = min(int(b), size - 1) if (a and b) else size - 1
        return 206, {"content-range": f"bytes {start}-{end}/{size}", "content-length": str(end - start + 1),
                     "accept-ranges": "bytes"}, iter([data[start:end + 1]])
    return 200, {"content-length": str(size), "accept-ranges": "bytes"}, iter([data])


class BlobStorage(Storage):
    kind = "blob"
    persistent = True

    def __init__(self, rw_token: str):
        parts = rw_token.split("_")
        if len(parts) < 5 or not parts[3]:
            raise ValueError("BLOB_READ_WRITE_TOKEN is not a read-write token")
        self.token = rw_token
        self.store_id = parts[3]
        self.base = f"https://{self.store_id.lower()}.private.blob.vercel-storage.com"

    def _api(self, method: str, path: str, body: bytes | None = None, headers: dict | None = None):
        h = {"authorization": f"Bearer {self.token}", "x-api-version": BLOB_API_VERSION,
             "x-vercel-blob-store-id": self.store_id}
        h.update(headers or {})
        req = urllib.request.Request(BLOB_API + path, data=body, method=method, headers=h)
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 (fixed host)
                    raw = r.read()
                return json.loads(raw) if raw else {}
            except urllib.error.HTTPError as e:
                if e.code < 500 or attempt == 2:
                    raise
            time.sleep(0.5 * (attempt + 1))
        return {}

    def url(self, pathname: str) -> str:
        return f"{self.base}/{urllib.parse.quote(pathname)}"

    def put(self, pathname, data, content_type):
        self._api("PUT", "/?" + urllib.parse.urlencode({"pathname": pathname}), data, {
            "x-vercel-blob-access": "private", "x-content-type": content_type, "x-add-random-suffix": "0",
            "x-allow-overwrite": "1", "x-cache-control-max-age": "60", "x-content-length": str(len(data))})

    def get(self, pathname):
        req = urllib.request.Request(self.url(pathname) + "?cache=0", headers={"authorization": f"Bearer {self.token}"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise NotFound(pathname) from e
            raise

    def list(self, prefix):
        out, cursor = [], None
        while True:
            q = {"prefix": prefix, "limit": "1000"}
            if cursor:
                q["cursor"] = cursor
            r = self._api("GET", "?" + urllib.parse.urlencode(q))
            out += [b["pathname"] for b in r.get("blobs", [])]
            cursor = r.get("cursor")
            if not r.get("hasMore") or not cursor:
                return sorted(out)

    def delete(self, pathnames):
        for k in range(0, len(pathnames), 100):
            urls = [self.url(p) for p in pathnames[k:k + 100]]
            if urls:
                self._api("POST", "/delete", json.dumps({"urls": urls}).encode(), {"content-type": "application/json"})

    def open_range(self, pathname, range_header):
        h = {"authorization": f"Bearer {self.token}"}
        if range_header:
            h["range"] = range_header
        req = urllib.request.Request(self.url(pathname), headers=h)
        try:
            r = urllib.request.urlopen(req, timeout=60)  # noqa: S310
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise NotFound(pathname) from e
            raise
        keep = {k.lower(): v for k, v in r.headers.items()
                if k.lower() in ("content-range", "content-length", "accept-ranges", "etag")}

        def body() -> Iterator[bytes]:
            try:
                while chunk := r.read(256 * 1024):
                    yield chunk
            finally:
                r.close()

        return r.status, keep, body()

    def client_token(self, pathname: str, *, max_bytes: int, content_types: list[str], ttl_s: int = 900,
                     random_suffix: bool = False, allow_overwrite: bool = True, now_ms: int | None = None) -> str:
        return client_token(self.token, pathname, max_bytes=max_bytes, content_types=content_types, ttl_s=ttl_s,
                            random_suffix=random_suffix, allow_overwrite=allow_overwrite, now_ms=now_ms)


def client_token(rw: str, pathname: str, *, max_bytes: int, content_types: list[str], ttl_s: int = 600,
                 random_suffix: bool = True, allow_overwrite: bool = False, now_ms: int | None = None) -> str:
    """Scoped upload token in the format of ``@vercel/blob`` client uploads:
    base64 JSON payload signed with HMAC-SHA256 under the read-write token."""
    parts = rw.split("_")
    if len(parts) < 4 or not parts[3]:
        raise ValueError("BLOB_READ_WRITE_TOKEN is not a read-write token")
    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    payload = {"pathname": pathname, "maximumSizeInBytes": max_bytes, "allowedContentTypes": content_types,
               "addRandomSuffix": random_suffix, "validUntil": now_ms + ttl_s * 1000}
    if allow_overwrite:
        payload["allowOverwrite"] = True
    p64 = base64.b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode()
    sig = hmac.new(rw.encode(), p64.encode(), hashlib.sha256).hexdigest()
    return f"vercel_blob_client_{parts[3]}_" + base64.b64encode(f"{sig}.{p64}".encode()).decode()


def from_env() -> Storage | None:
    """Blob store when configured; a local directory when ``ASTERISK_DATA_DIR``
    is set (development); otherwise none (the studio is then unavailable)."""
    rw = os.environ.get("BLOB_READ_WRITE_TOKEN")
    if rw:
        return BlobStorage(rw)
    d = os.environ.get("ASTERISK_DATA_DIR")
    if d:
        return LocalStorage(d)
    return None
