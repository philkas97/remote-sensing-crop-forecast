"""Sentinel-2 L2A point extraction via Earth Search STAC and COG range reads.

Strategy: search the STAC catalogue for items intersecting the point, then read a
1x1 pixel window out of each band's Cloud-Optimized GeoTIFF over HTTP. A windowed
COG read transfers a few kilobytes instead of the ~100 MB scene, which is what makes
per-point time series feasible without a cloud-compute backend.

Two traps this module exists to absorb:

* `eo:cloud_cover` describes the entire 110x110 km tile. It says nothing about our
  pixel. Scene-level filtering is therefore permissive, and the SCL band decides.
* L2A digital numbers need both a scale and (processing baseline 04.00+) an offset.
  Collection-1 applies this uniformly, which is why `s2_collection` defaults to it.
  The optional fill collection (`s2_fill_collection`, for the year Collection 1
  lacks) states per item whether its offset is already applied, and is converted
  per item accordingly (`offset_for`).
"""

from __future__ import annotations

import logging
import os
import time
import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from typing import Any, TypeVar

import numpy as np
import rasterio
from pystac_client import Client
from rasterio.errors import RasterioIOError
from rasterio.windows import Window, from_bounds

from remote_sensing_crop_forecast.biophysical import ViewingGeometry
from remote_sensing_crop_forecast.biophysical import compute_all as biophysical_all
from remote_sensing_crop_forecast.cache import JsonCache
from remote_sensing_crop_forecast.config import Settings
from remote_sensing_crop_forecast.config import settings as default_settings
from remote_sensing_crop_forecast.indices import compute_all
from remote_sensing_crop_forecast.models import Observation, PointQuery, SceneClass
from remote_sensing_crop_forecast.sources.base import SourceError

logger = logging.getLogger(__name__)
T = TypeVar("T")

#: Attempts per COG read before a network failure is given up on; seconds between them.
READ_ATTEMPTS = 3
READ_BACKOFF_S = 2.0


class TransientReadError(Exception):
    """A read failed on the network, not on the data: never cache it as "no pixel".

    Measured 2026-12-08: under a saturated connection 10 % of reads failed, and every
    failure had been cached as `{"v": null}` — the scene lost for that point for good,
    a resume or `--refetch` reading the same null back.
    """


def _with_retry(read: Callable[[], T], href: str) -> T:
    """`read()`, retried on network errors; `TransientReadError` once they persist."""
    for attempt in range(1, READ_ATTEMPTS + 1):
        try:
            return read()
        except (RasterioIOError, OSError) as exc:
            if attempt == READ_ATTEMPTS:
                logger.warning("failed reading %s after %d attempts: %s", href, attempt, exc)
                raise TransientReadError(href) from exc
            time.sleep(READ_BACKOFF_S * attempt)
    raise AssertionError("unreachable")


# Anonymous public S3 over HTTP; GDAL must not look for credentials, and we want it
# to make as few range requests as possible per open().
_GDAL_ENV = {
    "AWS_NO_SIGN_REQUEST": "YES",
    # Do not probe the "directory" — on object storage that is a wasted request per open.
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.TIF,.jp2",
    # Pull enough of the file on open to cover the header and IFDs in one request
    # instead of several small round trips.
    "GDAL_INGESTED_BYTES_AT_OPEN": "32768",
    "GDAL_HTTP_MAX_RETRY": "4",
    "GDAL_HTTP_RETRY_DELAY": "1",
    # Without explicit timeouts a stalled connection hangs until the OS gives up,
    # which is what turned transient S3 throttling into 40-minute runs.
    "GDAL_HTTP_TIMEOUT": "30",
    "GDAL_HTTP_CONNECTTIMEOUT": "10",
    # ...and GDAL_HTTP_TIMEOUT alone does not cover the case that actually bit:
    # a connection that stays ESTABLISHED and simply stops delivering bytes. That
    # hung one collect for 11h42m at 11.6s of CPU — no error, no progress, nothing
    # in the log. Aborting below 1 kB/s for 30s turns it into a normal failure that
    # GDAL_HTTP_MAX_RETRY then retries.
    "GDAL_HTTP_LOW_SPEED_TIME": "30",
    "GDAL_HTTP_LOW_SPEED_LIMIT": "1000",
    "VSI_CACHE": "TRUE",
    "VSI_CACHE_SIZE": "5000000",
}


class Sentinel2Source:
    """Point-wise Sentinel-2 surface reflectance and vegetation indices."""

    namespace = "sentinel2"

    def __init__(self, settings: Settings | None = None, cache: JsonCache | None = None) -> None:
        self.settings = settings or default_settings
        self.cache = cache if cache is not None else JsonCache(self.settings)
        self._client: Client | None = None
        #: `_GDAL_ENV` with this source's total read timeout (`s2_read_timeout_s`).
        self.gdal_env = {**_GDAL_ENV, "GDAL_HTTP_TIMEOUT": str(self.settings.s2_read_timeout_s)}

    @property
    def client(self) -> Client:
        if self._client is None:
            # pystac's storage extension warns on every asset because Earth Search
            # serves plain HTTPS hrefs rather than s3:// ones. We read over HTTPS on
            # purpose, so the warning is noise on every single search.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message="Could not parse bucket/account from href"
                )
                self._client = Client.open(
                    self.settings.stac_url, timeout=self.settings.http_timeout
                )
        return self._client

    # -- STAC search ---------------------------------------------------------------

    def search_items(self, query: PointQuery, limit: int | None = None) -> list[dict[str, Any]]:
        """STAC items intersecting the point within the query's date range."""
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Could not parse bucket/account from href")
            return self._search_items(query, limit)

    def _search_items(self, query: PointQuery, limit: int | None) -> list[dict[str, Any]]:
        items = self._search(self.settings.s2_collection, query.start, query.end, query, limit)
        fill = self.settings.s2_fill_collection
        if fill:
            for year in self.settings.s2_fill_years:
                start = max(query.start, date(year, 1, 1))
                end = min(query.end, date(year, 12, 31))
                if start <= end:
                    items += self._search(fill, start, end, query, limit)
        items.sort(key=lambda i: i["properties"]["datetime"])
        if fill:
            self.borrow_view_angles(items, query)
        return items[:limit] if limit else items

    def borrow_view_angles(self, items: list[dict[str, Any]], query: PointQuery) -> None:
        """Give fill items the view angles they lack, from Collection 1.

        The fill collection carries the sun's angles but not the view's, and the LAI
        network needs both. A pixel's view geometry is set by the satellite, its
        relative orbit and the tile — it repeats to a few hundredths of a degree on
        every pass — so it is taken from Collection 1 items with the same key on
        *other* dates, searched a year later if the request holds none. An item with
        no such reference keeps no view angles and gets no LAI, rather than a guess.
        """
        missing = [
            i
            for i in items
            if i.get("collection") != self.settings.s2_collection
            and "view:incidence_angle" not in i.get("properties", {})
        ]
        if not missing:
            return
        references = [i for i in items if i.get("collection") == self.settings.s2_collection]
        keys = {_viewing_key(i["properties"]) for i in missing} - {None}
        have = {_viewing_key(i["properties"]) for i in references}
        if keys - have:
            year = max(int(str(i["properties"]["datetime"])[:4]) for i in missing) + 1
            references += self._search(
                self.settings.s2_collection, date(year, 5, 1), date(year, 8, 31), query, None
            )
        table: dict[tuple[str, str, str], list[tuple[str, float, float]]] = {}
        for item in references:
            props = item["properties"]
            key = _viewing_key(props)
            if key is None or "view:incidence_angle" not in props or "view:azimuth" not in props:
                continue
            table.setdefault(key, []).append(
                (
                    str(props["datetime"])[:10],
                    float(props["view:incidence_angle"]),
                    float(props["view:azimuth"]),
                )
            )
        for item in missing:
            props = item["properties"]
            day = str(props["datetime"])[:10]
            found = [r for r in table.get(_viewing_key(props) or ("", "", ""), []) if r[0] != day]
            if not found:
                continue
            azimuths = np.radians([r[2] for r in found])
            props["view:incidence_angle"] = float(np.mean([r[1] for r in found]))
            props["view:azimuth"] = float(
                np.degrees(np.arctan2(np.sin(azimuths).mean(), np.cos(azimuths).mean())) % 360
            )
            props["rscf:view_angles_from"] = f"{self.settings.s2_collection}, same orbit"

    def _search(
        self, collection: str, start: date, end: date, query: PointQuery, limit: int | None
    ) -> list[dict[str, Any]]:
        search = self.client.search(
            collections=[collection],
            intersects={"type": "Point", "coordinates": [query.lon, query.lat]},
            datetime=f"{start.isoformat()}/{end.isoformat()}",
            query={"eo:cloud_cover": {"lt": self.settings.s2_max_scene_cloud_cover}},
            max_items=limit,
        )
        return [item.to_dict() for item in search.items()]

    def offset_for(self, item: dict[str, Any]) -> float:
        """The DN offset to apply to this item's reflectance bands.

        Collection 1 takes `s2_offset` throughout. An item of another collection says
        itself whether the processing-baseline offset is already in its numbers
        (`earthsearch:boa_offset_applied`); without that flag, baseline 04.00 or later
        means the offset is still to be applied.
        """
        props = item.get("properties", {})
        collection = item.get("collection", self.settings.s2_collection)
        if collection == self.settings.s2_collection:
            return self.settings.s2_offset
        if props.get("earthsearch:boa_offset_applied") is True:
            return 0.0
        baseline = str(props.get("s2:processing_baseline", "00.00"))
        try:
            late = float(baseline) >= 4.0
        except ValueError:
            late = False
        return self.settings.s2_offset if late else 0.0

    # -- Pixel extraction ----------------------------------------------------------

    def _read_pixel(
        self, href: str, lon: float, lat: float, cache_id: str | None = None
    ) -> float | None:
        """Read the single pixel covering (lon, lat) from a COG, with caching.

        Keyed per (item, band, point) rather than per observation, so a request for
        two bands reuses pixels a previous twelve-band request already fetched. A
        STAC item never changes, so these entries are valid indefinitely.
        """
        if cache_id is not None:
            key = {"pixel": cache_id, "lat": round(lat, 7), "lon": round(lon, 7)}
            cached = self.cache.get(self.namespace, key)
            if cached is not None:
                # `{}` is how we record "read succeeded, pixel has no data" — a real
                # answer worth caching, and distinct from a cache miss.
                return cached.get("v") if isinstance(cached, dict) else None
            try:
                value = self._read_pixel_uncached(href, lon, lat)
            except TransientReadError:
                return None  # not cached: the next run reads it again
            self.cache.set(self.namespace, key, {"v": value})
            return value
        try:
            return self._read_pixel_uncached(href, lon, lat)
        except TransientReadError:
            return None

    def read_window(
        self,
        href: str,
        bounds: tuple[float, float, float, float],
        out_shape: tuple[int, int] | None = None,
        cache_id: str | None = None,
        on_lost: Callable[[], None] | None = None,
    ) -> np.ndarray | None:
        """Read a rectangular block covering `bounds` (WGS84 lon/lat) from a COG.

        This is what makes whole-field extraction affordable. A windowed COG read
        costs one HTTP range request regardless of how many pixels it returns, so
        pulling a 40x40 block for an entire Feldstück costs about the same as pulling
        a single pixel. Extracting a field cell by cell would instead cost one request
        per cell per band per scene, which is thousands of requests for one field.

        `out_shape` resamples on read, which is how the 20 m bands are brought onto the
        10 m grid the biophysical networks and the display raster both want.

        `cache_id` caches the pixels. Caching at the *band* level rather than at the
        level of some computed product is what lets a client switch metric for free:
        NDVI and LAI read overlapping bands, so the second request is arithmetic on
        pixels that are already on disk. Caching the computed product instead would
        make every new metric combination a full re-read.

        Returns a masked-aware float array with nodata as NaN, or None when the read
        fails or the window falls outside the raster. `on_lost` is called when it was the
        network that failed, which the returned None does not tell apart.
        """
        if cache_id is not None:
            key = {
                "window": cache_id,
                "bounds": [round(v, 7) for v in bounds],
                "shape": list(out_shape) if out_shape else None,
            }
            cached = self.cache.get(self.namespace, key)
            if cached is not None:
                if cached.get("shape") is None:
                    return None
                return np.asarray(cached["values"], dtype=float).reshape(cached["shape"])

            try:
                array = self._read_window_uncached(href, bounds, out_shape)
            except TransientReadError:
                if on_lost is not None:
                    on_lost()
                return None  # not cached: the next run reads it again
            self.cache.set(
                self.namespace,
                key,
                {"shape": None}
                if array is None
                else {
                    "shape": list(array.shape),
                    # Five decimals is well below the sensor's own precision and
                    # roughly halves the cached payload.
                    "values": [
                        None if not np.isfinite(v) else round(float(v), 5) for v in array.ravel()
                    ],
                },
            )
            return array

        try:
            return self._read_window_uncached(href, bounds, out_shape)
        except TransientReadError:
            if on_lost is not None:
                on_lost()
            return None

    def _read_window_uncached(
        self,
        href: str,
        bounds: tuple[float, float, float, float],
        out_shape: tuple[int, int] | None = None,
    ) -> np.ndarray | None:
        return _with_retry(lambda: self._read_window_once(href, bounds, out_shape), href)

    def _read_window_once(
        self,
        href: str,
        bounds: tuple[float, float, float, float],
        out_shape: tuple[int, int] | None = None,
    ) -> np.ndarray | None:
        try:
            with rasterio.Env(**self.gdal_env), rasterio.open(href) as src:
                left, bottom, right, top = _bounds_to_dataset_crs(src, bounds)
                window = from_bounds(left, bottom, right, top, transform=src.transform)
                # Round outward so the requested extent is fully covered rather than
                # clipped by half a pixel on each side.
                window = window.round_offsets(op="floor").round_lengths(op="ceil")
                if window.width < 1 or window.height < 1:
                    return None

                data = src.read(
                    1,
                    window=window,
                    out_shape=out_shape,
                    boundless=True,
                    fill_value=src.nodata if src.nodata is not None else 0,
                    masked=True,
                )
                array = np.ma.filled(data.astype("float64"), np.nan)
                if src.nodata is not None:
                    array[array == src.nodata] = np.nan
                return array
        except ValueError as exc:
            logger.warning("failed windowed read of %s: %s", href, exc)
            return None

    def _read_pixel_uncached(self, href: str, lon: float, lat: float) -> float | None:
        return _with_retry(lambda: self._read_pixel_once(href, lon, lat), href)

    def _read_pixel_once(self, href: str, lon: float, lat: float) -> float | None:
        with rasterio.Env(**self.gdal_env), rasterio.open(href) as src:
            # rasterio's index() handles the WGS84 -> UTM transform via the
            # dataset CRS, so we never hardcode a UTM zone.
            row, col = src.index(*_to_dataset_crs(src, lon, lat))
            if not (0 <= row < src.height and 0 <= col < src.width):
                return None
            window = Window(col_off=col, row_off=row, width=1, height=1)
            data = src.read(1, window=window, masked=True)
            if data.size == 0 or np.ma.is_masked(data[0, 0]):
                return None
            if src.nodata is not None and float(data[0, 0]) == src.nodata:
                return None
            return float(data[0, 0])

    def _read_bands(
        self, hrefs: dict[str, str], query: PointQuery, item_id: str, offset: float | None = None
    ) -> dict[str, float]:
        """Read one pixel from each band, concurrently.

        Each `rasterio.open` on a remote COG costs two or three HTTP range requests,
        so reading 12 bands serially from Europe to us-west-2 takes several seconds
        per scene. Reading them in parallel collapses that to roughly one round
        trip, which is the difference between a usable and an unusable time-series
        build. The pool is bounded so a multi-year request does not open hundreds of
        concurrent connections against a public endpoint.
        """
        if not hrefs:
            return {}

        workers = min(self.settings.s2_band_workers, len(hrefs))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                band_id: pool.submit(
                    self._read_pixel,
                    href,
                    query.lon,
                    query.lat,
                    f"{item_id}/{band_id}",
                )
                for band_id, href in hrefs.items()
            }
            results = {band_id: future.result() for band_id, future in futures.items()}

        return {
            band_id: self._to_reflectance(raw, offset)
            for band_id, raw in results.items()
            if raw is not None
        }

    def _to_reflectance(self, digital_number: float, offset: float | None = None) -> float:
        """Convert an L2A digital number to surface reflectance in [0, 1]."""
        shift = self.settings.s2_offset if offset is None else offset
        return (digital_number + shift) / self.settings.s2_scale

    def observation_from_item(
        self, item: dict[str, Any], query: PointQuery, bands: list[str] | None = None
    ) -> Observation | None:
        """Reduce one STAC item to a single-pixel observation.

        Reads SCL first: if the pixel is cloud, shadow or snow, the reflectance reads
        are skipped entirely. That is the difference between ~2 range requests and
        ~13 for the majority of scenes over Austria.
        """
        assets = item.get("assets", {})
        props = item.get("properties", {})

        item_id = item["id"]
        scene_class: SceneClass | None = None
        if "scl" in assets:
            raw = self._read_pixel(
                assets["scl"]["href"], query.lon, query.lat, cache_id=f"{item_id}/scl"
            )
            if raw is not None:
                try:
                    scene_class = SceneClass(int(raw))
                except ValueError:
                    logger.warning("unknown SCL value %s in %s", raw, item.get("id"))

        reflectance: dict[str, float] = {}
        if scene_class is not None and scene_class.is_usable:
            wanted = self._wanted_assets(bands)
            hrefs = {
                band_id: assets[asset_name]["href"]
                for asset_name, band_id in wanted.items()
                if asset_name in assets
            }
            reflectance = self._read_bands(hrefs, query, item_id, self.offset_for(item))

        if scene_class is None and not reflectance:
            return None

        # The biophysical retrieval needs the scene-average sun and view angles,
        # which live on the STAC item rather than in the rasters.
        geometry = ViewingGeometry.from_stac_properties(props) if reflectance else None

        return Observation(
            datetime=_parse_datetime(props["datetime"]),
            collection=item.get("collection", self.settings.s2_collection),
            item_id=item["id"],
            reflectance=reflectance,
            scene_class=scene_class,
            scene_cloud_cover=props.get("eo:cloud_cover"),
            indices=compute_all(reflectance) if reflectance else {},
            biophysical=biophysical_all(reflectance, geometry) if reflectance else {},
        )

    def _wanted_assets(self, bands: list[str] | None) -> dict[str, str]:
        available = self.settings.s2_assets
        if bands is None:
            return dict(available)
        wanted = {name: band for name, band in available.items() if band in set(bands)}
        unknown = set(bands) - set(wanted.values())
        if unknown:
            raise SourceError(f"unknown Sentinel-2 bands: {sorted(unknown)}")
        return wanted

    # -- Public entry point --------------------------------------------------------

    def fetch(
        self,
        query: PointQuery,
        bands: list[str] | None = None,
        max_scenes: int | None = None,
        usable_only: bool = False,
        one_per_date: bool = True,
    ) -> list[Observation]:
        """All observations for the point in the query's date range, time-ordered.

        `usable_only` drops cloud/shadow/snow pixels. Keep them (the default) when
        building time series — knowing that a date was cloudy is information the
        forecasting model can use via an observation mask.

        `one_per_date` is the difference between a cheap time series and an expensive
        one. Sentinel-2 products are cut into MGRS tiles that overlap, and along a UTM
        zone boundary the same acquisition is published in both zones: a point there
        is covered by four tiles, so one date arrives as four items carrying the same
        pixel. Measured at such a point, a March-October season is 208 items on 61
        dates — three quarters of the reads are re-reads of the same measurement.
        """
        items = self.search_items(query, limit=max_scenes)
        if not items:
            return []

        groups = self._group_by_date(items) if one_per_date else [[item] for item in items]

        # Scenes are independent, so they overlap too. Total open connections are
        # bounded by s2_scene_workers * s2_band_workers; keep that product modest
        # against a shared public endpoint.
        workers = min(self.settings.s2_scene_workers, len(groups))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            candidates = list(
                pool.map(lambda group: self._first_readable(group, query, bands), groups)
            )

        observations = [o for o in candidates if o is not None]
        if usable_only:
            observations = [o for o in observations if o.is_usable]
        observations.sort(key=lambda o: o.datetime)
        return observations

    def _group_by_date(self, items: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        """Items grouped by acquisition date, least cloudy tile first within a date."""
        by_date: dict[str, list[dict[str, Any]]] = {}
        for item in items:
            date_key = str(item["properties"]["datetime"])[:10]
            by_date.setdefault(date_key, []).append(item)

        groups = []
        for date_key in sorted(by_date):
            # Tile cloud cover says nothing about our pixel — SCL decides that — but
            # it is a reasonable order in which to try the tiles covering the point,
            # and the id tie-break keeps the choice deterministic across runs.
            candidates = sorted(
                by_date[date_key],
                key=lambda i: (i["properties"].get("eo:cloud_cover") or 0.0, i["id"]),
            )
            groups.append(candidates)
        return groups

    def _first_readable(
        self, group: list[dict[str, Any]], query: PointQuery, bands: list[str] | None
    ) -> Observation | None:
        """The first tile of one date that actually covers the point.

        Overlapping tiles are not interchangeable at their edges: a point can fall in
        a granule's nodata margin, where the read returns nothing. Falling through to
        the next tile of the same date recovers the observation instead of leaving a
        hole in the series, and costs an extra read only in that case.
        """
        for item in group:
            observation = self.observation_from_item(item, query, bands=bands)
            if observation is not None and (
                observation.scene_class is not None or observation.reflectance
            ):
                return observation
        return None


def _to_dataset_crs(src: rasterio.DatasetReader, lon: float, lat: float) -> tuple[float, float]:
    from rasterio.warp import transform

    xs, ys = transform("EPSG:4326", src.crs, [lon], [lat])
    return xs[0], ys[0]


def _bounds_to_dataset_crs(
    src: rasterio.DatasetReader, bounds: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    """Reproject a WGS84 bbox into the dataset CRS.

    All four corners are transformed, not just two: UTM grid lines are not parallel to
    meridians, so a rectangle in lon/lat is a slightly rotated quadrilateral in UTM.
    Taking the extent of all four corners guarantees the requested area is covered.
    """
    from rasterio.warp import transform

    min_lon, min_lat, max_lon, max_lat = bounds
    lons = [min_lon, max_lon, max_lon, min_lon]
    lats = [min_lat, min_lat, max_lat, max_lat]
    xs, ys = transform("EPSG:4326", src.crs, lons, lats)
    return min(xs), min(ys), max(xs), max(ys)


def _viewing_key(properties: dict[str, Any]) -> tuple[str, str, str] | None:
    """(platform, relative orbit, tile) from the product name, e.g. S2A / R122 / T33UXP."""
    uri = str(properties.get("s2:product_uri") or "")
    parts = uri.split("_")
    orbit = next((p for p in parts if len(p) == 4 and p[0] == "R" and p[1:].isdigit()), None)
    tile = next((p for p in parts if len(p) == 6 and p[0] == "T"), None)
    if not parts[0] or orbit is None or tile is None:
        return None
    return parts[0], orbit, tile


def _parse_datetime(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _ensure_gdal_env() -> None:
    """Set the GDAL vars process-wide as a fallback for code paths outside our Env."""
    for key, value in _GDAL_ENV.items():
        os.environ.setdefault(key, value)


_ensure_gdal_env()


__all__ = ["Sentinel2Source"]
