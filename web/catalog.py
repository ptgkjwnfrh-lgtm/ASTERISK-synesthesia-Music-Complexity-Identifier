"""Songs for the game, from Jamendo's free Creative Commons catalog.

Every track carries its own licence (``license_ccurl``); the licence and the
artist are stored with the song and shown to the player after each round.
Needs ``JAMENDO_CLIENT_ID`` (free, from devportal.jamendo.com).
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
        "soundtrack", "experimental", "reggae", "blues", "latin", "punk", "funk", "rnb", "country", "techno")
MIN_S, MAX_S = 60, 600


def client_id() -> str | None:
    return os.environ.get("JAMENDO_CLIENT_ID") or None


def candidates(n: int = 20, *, seen: set[str] = frozenset(), rng: random.Random | None = None) -> list[dict]:
    """Up to ``n`` tracks not already in the pool, from a random style."""
    cid = client_id()
    if not cid:
        return []
    rng = rng or random.Random()
    tag = rng.choice(TAGS)
    q = {"client_id": cid, "format": "json", "limit": "50", "offset": str(rng.randrange(0, 400)),
         "tags": tag, "order": "popularity_total", "include": "licenses", "audioformat": "mp32",
         "durationbetween": f"{MIN_S}_{MAX_S}"}
    with urllib.request.urlopen(API + "?" + urllib.parse.urlencode(q), timeout=30) as r:  # noqa: S310 (fixed host)
        data = json.loads(r.read())
    out = []
    for t in data.get("results", []):
        sid = f"jamendo-{t.get('id')}"
        if sid in seen or not t.get("audio") or not t.get("license_ccurl"):
            continue
        out.append({"id": sid, "source": "jamendo", "source_id": str(t["id"]), "title": t.get("name", ""),
                    "artist": t.get("artist_name", ""), "license_url": t["license_ccurl"],
                    "page_url": t.get("shareurl", ""), "audio_url": t["audio"], "tag": tag})
        if len(out) >= n:
            break
    return out


def fetch_audio(url: str, max_bytes: int = 40 * 1024 * 1024) -> bytes:
    host = urllib.parse.urlparse(url).hostname or ""
    if not (host == "jamendo.com" or host.endswith(".jamendo.com")):
        raise ValueError("audio must come from the catalog")
    with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 (catalog host checked above)
        data = r.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("audio too large")
    return data
