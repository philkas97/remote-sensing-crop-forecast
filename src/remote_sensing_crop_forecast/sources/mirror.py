"""A European mirror for Collection-1 scenes that are the very same product.

Collection 1 is served from AWS us-west-2. From Austria that bucket delivered ~12 kB/s
per connection (measured 2026-12-12, against 3.3 MB/s to other hosts on the same
line), and a whole-field read downloads whole 1024 x 1024 tiles, ~10 MB per scene: a
field took 35-55 minutes and lost scenes to timeouts. The Planetary Computer serves
the ESA L2A products from West Europe at ~2 MB/s, in 512 x 512 tiles.

It is **not** Collection 1: for 2018-2021 it holds the original processing (baseline
02.xx-03.00, no offset, other corrections), and some later scenes were regenerated.
So a scene is mirrored only where the Planetary Computer holds *the identical
product*: the same `s2:product_uri`, which names the processing baseline and the
generation time. Such pixels were bit-identical in every scene compared; every other
scene stays on Collection 1, so the time series keeps the radiometry
`config.Settings.s2_collection` insists on.

Reads are anonymous; the Planetary Computer only wants a short-lived SAS token on
each URL, from a public endpoint.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.request
from collections.abc import Callable, Sequence
from datetime import date
from typing import Any

logger = logging.getLogger(__name__)

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-2-l2a"
TOKEN_URL = f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{COLLECTION}"
#: A token is renewed when less than this is left of it.
TOKEN_MARGIN_S = 300.0
#: After a token could not be fetched, signing fails at once for this long: an outage
#: then costs one token timeout, not one per band of every scene left (P9c).
TOKEN_RETRY_S = 60.0
#: The mirror's asset key for each band code `FieldExtractor` reads, and for the
#: scene classification (`scl`).
_BANDS = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12")
ASSET_KEYS = {"scl": "SCL", **{band: band for band in _BANDS}}

Search = Callable[[tuple[float, float, float, float], date, date], Sequence[dict[str, Any]]]
Token = Callable[[], tuple[str, float]]


class PlanetaryMirror:
    """Which Collection-1 scenes to read from the Planetary Computer, and how."""

    def __init__(
        self,
        search: Search | None = None,
        token: Token | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._search = search or _stac_search
        self._token_source = token or _fetch_token
        self._clock = clock
        self._token: tuple[str, float] | None = None
        self._token_failed_at: float | None = None

    def match(
        self,
        items: Sequence[dict[str, Any]],
        bounds: tuple[float, float, float, float],
        start: date,
        end: date,
    ) -> dict[str, dict[str, str]]:
        """Collection-1 item id -> {band: mirror href}, for identical products only.

        Empty when the mirror cannot be searched: the read then simply stays on
        Collection 1.
        """
        try:
            found = self.search(bounds, start, end)
        except Exception as exc:  # a mirror outage must cost speed, never data
            logger.warning("mirror search failed, reading Collection 1 only: %s", exc)
            return {}
        return pair(items, found)

    def search(
        self, bounds: tuple[float, float, float, float], start: date, end: date
    ) -> list[dict[str, Any]]:
        """The mirror's scenes over `bounds`, each cut to what `pair` reads: its
        product and the hrefs of the bands. Raises when the mirror cannot be searched."""
        return [_twin(m) for m in self._search(bounds, start, end)]

    def sign(self, href: str) -> str:
        """`href` with a SAS token that is valid for at least `TOKEN_MARGIN_S` more.

        Raises when no token can be had, and for `TOKEN_RETRY_S` after a failed fetch
        without asking again; the caller then reads Collection 1.
        """
        now = self._clock()
        if self._token is None or self._token[1] - now < TOKEN_MARGIN_S:
            if self._token_failed_at is not None and now - self._token_failed_at < TOKEN_RETRY_S:
                raise OSError("mirror token unavailable, not asked again yet")
            try:
                self._token = self._token_source()
            except Exception:
                self._token_failed_at = now
                raise
            self._token_failed_at = None
        separator = "&" if "?" in href else "?"
        return f"{href}{separator}{self._token[0]}"


def pair(
    items: Sequence[dict[str, Any]], found: Sequence[dict[str, Any]]
) -> dict[str, dict[str, str]]:
    """Collection-1 item id -> {band: mirror href}, where `found` (`search`) holds the
    identical product."""
    by_product = {
        str(m["properties"].get("s2:product_uri")): m
        for m in found
        if m.get("properties", {}).get("s2:product_uri")
    }
    out: dict[str, dict[str, str]] = {}
    for item in items:
        product = item.get("properties", {}).get("s2:product_uri")
        twin = by_product.get(str(product)) if product else None
        if twin is None:
            continue
        assets = twin.get("assets", {})
        hrefs = {band: assets[key]["href"] for band, key in ASSET_KEYS.items() if key in assets}
        if "scl" in hrefs:
            out[item["id"]] = hrefs
    return out


def _twin(item: dict[str, Any]) -> dict[str, Any]:
    """A mirror item cut to its product and band hrefs: a few hundred bytes to keep
    instead of the whole STAC item."""
    assets = item.get("assets", {})
    keys = set(ASSET_KEYS.values())
    return {
        "properties": {"s2:product_uri": item.get("properties", {}).get("s2:product_uri")},
        "assets": {k: {"href": a["href"]} for k, a in assets.items() if k in keys and "href" in a},
    }


def _stac_search(
    bounds: tuple[float, float, float, float], start: date, end: date
) -> list[dict[str, Any]]:
    import warnings

    from pystac_client import Client

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        client = Client.open(STAC_URL)
        search = client.search(
            collections=[COLLECTION],
            bbox=list(bounds),
            datetime=f"{start.isoformat()}/{end.isoformat()}",
        )
        return [item.to_dict() for item in search.items()]


def _fetch_token() -> tuple[str, float]:
    from datetime import datetime

    with urllib.request.urlopen(TOKEN_URL, timeout=30) as response:
        payload = json.load(response)
    expiry = datetime.fromisoformat(str(payload["msft:expiry"]).replace("Z", "+00:00"))
    return str(payload["token"]), expiry.timestamp()
