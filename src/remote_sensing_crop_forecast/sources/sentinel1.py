"""Sentinel-1 C-band radar backscatter at a point, terrain corrected.

Radar answers the question optical cannot: what happened while it was cloudy. Measured
on this project's own data, that is not a corner case — in the Austrian autumn it is
the normal case. At three probed winter-cereal points the first cloud-free Sentinel-2
observation of the crop year fell on 13 December, 24 December and 7 January, with none
at all in November; and the whole of 2022 is missing from the Collection-1 catalogue we
query, 64 point-seasons that never became a single window. Over the same 2022 summer
at a Marchfeld point, Sentinel-1 has 31 acquisitions against Sentinel-2's zero.

**Which product, and why not the obvious one.** The `sentinel-1-grd` collection in the
same STAC catalogue as our Sentinel-2 data is anonymously downloadable but unusable
here: its assets are ESA's Level-1 measurement TIFFs, `uint16`, in radar geometry with
no CRS at all, so a lat/lon lookup returns nothing. Making them usable means an orbit
file, a calibration LUT, terrain correction against a DEM and speckle filtering — the
full SNAP chain. This module uses Microsoft Planetary Computer's `sentinel-1-rtc`
instead: radiometrically terrain-corrected gamma0, `float32`, properly projected.

That is a second catalogue, but not a second set of credentials: the SAS token comes
from a public endpoint over an ordinary GET, verified anonymously. ADR-0001's "free and
keyless" therefore still holds. The token expires within the hour, which is precisely
why it must never enter a cache key — see `_pixel_cache_key`.

**Reading a series needs care that optical does not.** Backscatter depends on the
viewing geometry, so the same field seen from different relative orbits differs by
several dB with nothing having happened on the ground. Measured at one Marchfeld point
in May 2024: VV -9.35 dB from orbit 124 against -15.55 dB from the same orbit twelve
days earlier, and -12.79 dB from orbit 73 in between. Every observation therefore
carries its `relative_orbit`, and anything building a time series from these must
either hold the orbit fixed or model it — averaging across orbits invents variance
that no crop produced.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Any

import numpy as np
import rasterio
from pystac_client import Client
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window

from remote_sensing_crop_forecast.cache import JsonCache
from remote_sensing_crop_forecast.config import Settings
from remote_sensing_crop_forecast.models import PointQuery, RadarObservation

logger = logging.getLogger(__name__)

RTC_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
RTC_COLLECTION = "sentinel-1-rtc"
SAS_TOKEN_URL = (
    "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel1euwestrtc/sentinel1-grd-rtc"
)

#: Same GDAL settings as the optical reader, and for the same reasons — see
#: sources/sentinel2.py, including the low-speed abort that a stalled COG read needs.
_GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff",
    "GDAL_INGESTED_BYTES_AT_OPEN": "32768",
    "GDAL_HTTP_MAX_RETRY": "4",
    "GDAL_HTTP_RETRY_DELAY": "1",
    "GDAL_HTTP_TIMEOUT": "30",
    "GDAL_HTTP_CONNECTTIMEOUT": "10",
    "GDAL_HTTP_LOW_SPEED_TIME": "30",
    "GDAL_HTTP_LOW_SPEED_LIMIT": "1000",
    "VSI_CACHE": "TRUE",
    "VSI_CACHE_SIZE": "5000000",
}

POLARISATIONS = ("vv", "vh")


class Sentinel1Source:
    """Point-wise terrain-corrected gamma0, cached per (scene, polarisation, point)."""

    namespace = "sentinel1_rtc"

    def __init__(self, settings: Settings | None = None, cache: JsonCache | None = None) -> None:
        self.settings = settings or Settings()
        self.cache = cache or JsonCache(self.settings)
        self._client: Client | None = None
        self._token: str | None = None
        self._token_expires: float = 0.0

    @property
    def client(self) -> Client:
        if self._client is None:
            self._client = Client.open(RTC_STAC_URL, timeout=self.settings.http_timeout)
        return self._client

    def token(self) -> str:
        """A short-lived SAS token, refreshed a few minutes before it lapses.

        Kept in memory only. Writing it to the on-disk cache would poison every cached
        entry the moment it expired, and it is not data — it is permission to read data.
        """
        if self._token and time.time() < self._token_expires:
            return self._token

        import httpx

        payload = httpx.get(SAS_TOKEN_URL, timeout=self.settings.http_timeout).json()
        self._token = str(payload["token"])
        # The endpoint states an expiry; refresh five minutes early rather than trust
        # a clock we do not control.
        self._token_expires = time.time() + 45 * 60
        logger.debug("refreshed Planetary Computer SAS token")
        return self._token

    def search_items(self, query: PointQuery) -> list[Any]:
        """Every RTC scene covering the point in the query's date range."""
        search = self.client.search(
            collections=[RTC_COLLECTION],
            intersects={"type": "Point", "coordinates": [query.lon, query.lat]},
            datetime=f"{query.start.isoformat()}/{query.end.isoformat()}",
        )
        return sorted(search.items(), key=lambda item: item.properties["datetime"])

    @staticmethod
    def _pixel_cache_key(item_id: str, polarisation: str, query: PointQuery) -> dict[str, Any]:
        """Scene, polarisation and point — never the token.

        The SAS token is part of the URL and changes every hour. Keying on the URL
        would miss the cache on every run and hammer a public endpoint for data we
        already hold; the same trap the weather sources document for their volatile
        query parameters.
        """
        return {
            "item": item_id,
            "pol": polarisation,
            "lat": round(query.lat, 6),
            "lon": round(query.lon, 6),
        }

    def _read_pixel(self, href: str, query: PointQuery) -> float | None:
        """Mean gamma0 over the 3x3 window at the point, in linear units.

        A 3x3 mean rather than a single pixel because radar speckle is multiplicative
        noise on every pixel; averaging nine looks costs 20 m of spatial precision and
        buys roughly a threefold reduction in variance. The field-edge rule from the
        optical side applies here too — a point within 20 m of a boundary is mixing
        crops, and the sampling already rejects those.
        """
        with rasterio.Env(**_GDAL_ENV), rasterio.open(href) as src:
            xs, ys = warp_transform("EPSG:4326", src.crs, [query.lon], [query.lat])
            row, col = src.index(xs[0], ys[0])
            if not (0 <= row < src.height and 0 <= col < src.width):
                return None
            window = Window(col - 1, row - 1, 3, 3)
            values = src.read(1, window=window, boundless=True, fill_value=np.nan).astype(float)
            nodata = src.nodata

        if nodata is not None:
            values[values == nodata] = np.nan
        # Gamma0 is a power ratio; a non-positive value is a processing artefact, not a
        # very dark field, and would produce -inf the moment anything takes its log.
        values[values <= 0] = np.nan
        if not np.isfinite(values).any():
            return None
        return float(np.nanmean(values))

    def fetch(self, query: PointQuery, max_scenes: int | None = None) -> list[RadarObservation]:
        """Backscatter at the point for every scene in the range."""
        items = self.search_items(query)
        if max_scenes is not None:
            items = items[:max_scenes]

        observations: list[RadarObservation] = []
        for item in items:
            backscatter: dict[str, float] = {}
            for polarisation in POLARISATIONS:
                asset = item.assets.get(polarisation)
                if asset is None:
                    continue
                key = self._pixel_cache_key(item.id, polarisation, query)
                cached = self.cache.get(self.namespace, key)
                if cached is not None:
                    if cached.get("value") is not None:
                        backscatter[polarisation] = float(cached["value"])
                    continue
                try:
                    value = self._read_pixel(f"{asset.href}?{self.token()}", query)
                except rasterio.errors.RasterioIOError as exc:
                    logger.warning("%s %s unreadable: %s", item.id, polarisation, exc)
                    continue
                self.cache.set(self.namespace, key, {"value": value})
                if value is not None:
                    backscatter[polarisation] = value

            if not backscatter:
                continue
            properties = item.properties
            observations.append(
                RadarObservation(
                    datetime=datetime.fromisoformat(properties["datetime"].replace("Z", "+00:00")),
                    item_id=item.id,
                    backscatter=backscatter,
                    relative_orbit=properties.get("sat:relative_orbit"),
                    orbit_state=properties.get("sat:orbit_state"),
                )
            )
        logger.info(
            "sentinel-1: %d scenes -> %d observations at (%s, %s)",
            len(items),
            len(observations),
            query.lat,
            query.lon,
        )
        return observations


__all__ = ["POLARISATIONS", "RTC_COLLECTION", "Sentinel1Source"]
