"""Songs for the game, from Jamendo's free Creative Commons catalog.

Every track carries its own licence (``license_ccurl``); the licence and the
artist are stored with the song and shown to the player. Needs
``JAMENDO_CLIENT_ID`` (free, from devportal.jamendo.com).
"""

from __future__ import annotations

import json
import os
import random
import urllib.parse
import urllib.request

API = "https://api.jamendo.com/v3.0/tracks/"
# a spread of styles, so the pool is not one genre
TAGS = ("rock", "electronic", "jazz", "classical", "hiphop", "pop", "ambient", "metal", "folk", "world",
        "soundtrack", "experimental", "reggae", "blues", "latin", "punk", "funk", "rnb", "country", "techno",
        "house", "trance", "dubstep", "drumnbass", "lounge", "chillout", "indie", "alternative", "acoustic",
        "piano", "orchestral", "soul", "disco", "trap", "lofi", "newage", "celtic", "african", "gospel", "swing")
MIN_S, MAX_S = 60, 600


def client_id() -> str | None:
    return os.environ.get("JAMENDO_CLIENT_ID") or None


def _get(params: dict) -> list[dict]:
    cid = client_id()
    if not cid:
        return []
    q = {"client_id": cid, "format": "json", "include": "licenses", "audioformat": "mp32", "imagesize": "200",
         "durationbetween": f"{MIN_S}_{MAX_S}", **params}
    with urllib.request.urlopen(API + "?" + urllib.parse.urlencode(q), timeout=30) as r:  # noqa: S310 (fixed host)
        data = json.loads(r.read())
    return [_track(t) for t in data.get("results", []) if t.get("audio") and t.get("license_ccurl")]


def _track(t: dict) -> dict:
    return {"id": f"jamendo-{t.get('id')}", "source": "jamendo", "source_id": str(t.get("id")),
            "title": t.get("name", ""), "artist": t.get("artist_name", ""), "license_url": t["license_ccurl"],
            "page_url": t.get("shareurl", ""), "audio_url": t["audio"],
            "image_url": t.get("image") or t.get("album_image") or ""}


def top(n: int = 100) -> list[dict]:
    """The catalog's most played songs."""
    return _get({"limit": str(min(n, 200)), "order": "popularity_total"})


def search(text: str, n: int = 40) -> list[dict]:
    """Songs whose title, artist or album match; free-text search as a fallback."""
    text = text.strip()[:80]
    if not text:
        return []
    return _get({"limit": str(n), "namesearch": text}) or _get({"limit": str(n), "search": text})


def by_ids(source_ids: list[str]) -> list[dict]:
    ids = [s for s in source_ids if s.isdigit()][:20]
    return _get({"limit": str(len(ids)), "id": " ".join(ids)}) if ids else []


def candidates(n: int = 20, *, seen: set[str] = frozenset(), rng: random.Random | None = None) -> list[dict]:
    """Up to ``n`` tracks not already in the pool, from a random style."""
    rng = rng or random.Random()
    tag = rng.choice(TAGS)
    out = [t for t in _get({"limit": "50", "offset": str(rng.randrange(0, 400)), "tags": tag,
                             "order": "popularity_total"}) if t["id"] not in seen]
    return out[:n]


def mix(n: int = 200, *, rng: random.Random | None = None) -> list[dict]:
    """A random spread of the catalog: two random styles, from a random depth in each."""
    rng = rng or random.Random()
    out: dict[str, dict] = {}
    for tag in rng.sample(TAGS, 2):
        rows = _get({"limit": str(min(n // 2, 200)), "offset": str(rng.randrange(0, 1000)), "tags": tag,
                     "order": "popularity_total"}) or _get({"limit": str(min(n // 2, 200)), "tags": tag})
        for t in rows:
            out.setdefault(t["id"], t)
    rows = list(out.values())
    rng.shuffle(rows)
    return rows


def fetch_audio(url: str, max_bytes: int = 40 * 1024 * 1024) -> bytes:
    host = urllib.parse.urlparse(url).hostname or ""
    if not (host == "jamendo.com" or host.endswith(".jamendo.com")):
        raise ValueError("audio must come from the catalog")
    with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 (catalog host checked above)
        data = r.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("audio too large")
    return data
