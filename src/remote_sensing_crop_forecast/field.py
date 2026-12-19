"""Whole-field raster extraction on a regular grid.

The point-based API answers "what is happening here". This module answers "how does
it vary across this field", which is the question a farmer actually has: a field is
rarely uniform, and the interesting information is usually the pattern of where it is
doing badly.

The economics are what make this possible. A windowed COG read costs one HTTP range
request whatever its size, so one read per band per scene covers an entire Feldstück
at native 10 m resolution. Querying the same field cell by cell through the point API
would cost one request per cell per band per scene — for a 10x10 grid over 40 scenes
and 13 bands that is over fifty thousand requests instead of about five hundred.

Two resolutions are in play and should not be confused:

* the **pixel** grid, fixed by Sentinel-2 at 10 m, is what we read;
* the **cell** grid (10x10 by default) is a display and aggregation choice, and each
  cell averages whichever pixels fall inside both it and the field boundary.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from datetime import date, datetime
from typing import Any

import numpy as np

from remote_sensing_crop_forecast.biophysical import ViewingGeometry
from remote_sensing_crop_forecast.biophysical import compute_all_arrays as biophysical_arrays
from remote_sensing_crop_forecast.cache import JsonCache
from remote_sensing_crop_forecast.config import Settings
from remote_sensing_crop_forecast.config import settings as default_settings
from remote_sensing_crop_forecast.indices import compute_all_arrays as indices_arrays
from remote_sensing_crop_forecast.models import PointQuery, SceneClass
from remote_sensing_crop_forecast.sources.mirror import COLLECTION as MIRROR_COLLECTION
from remote_sensing_crop_forecast.sources.mirror import STAC_URL as MIRROR_STAC_URL
from remote_sensing_crop_forecast.sources.mirror import PlanetaryMirror
from remote_sensing_crop_forecast.sources.mirror import pair as mirror_pair
from remote_sensing_crop_forecast.sources.sentinel2 import Sentinel2Source

logger = logging.getLogger(__name__)

#: Sentinel-2's finest ground sampling distance, and the grid everything is read onto.
NATIVE_RESOLUTION_M = 10.0

#: Metrics that come from the biophysical networks rather than a band ratio.
BIOPHYSICAL_METRICS = frozenset({"lai", "fapar", "fcover"})

#: Longest side of a read window, in pixels. Guards against a polygon drawn over
#: half the country.
MAX_PIXELS_PER_SIDE = 512

#: Most display cells a single field request may produce. At 10 m this is a field of
#: roughly 80 ha, which is larger than almost any Austrian Feldstück.
MAX_CELLS = 8000

#: Cache namespace of the scene searches behind a field read (`FieldExtractor._scenes`).
SEARCH_NAMESPACE = "scene_search"

#: Coverage at or above which a cell counts as wholly inside the field and needs no
#: clipping. Not exactly 1.0: a pixel-centre test on a curved boundary leaves a
#: fraction of a percent uncovered on cells that are visually full.
FULLY_INSIDE = 0.995

#: Default width of the edge strip excluded from measurement, in metres.
#:
#: A field boundary in INVEKOS is the legal parcel edge, not the edge of the crop. The
#: first row of pixels inside it routinely contains the headland, the tramline, the
#: farm track, a hedge, or the shadow of the trees along it — a 10 m pixel only has to
#: be half covered by a poplar to read as vigorous canopy all season. One pixel width
#: is the smallest strip that can be removed at native resolution, and is enough for
#: the common cases.
DEFAULT_EDGE_BUFFER_M = 10.0

#: A cell is only reported when at least this share of it lies inside the field.
#: Edge cells that barely clip the boundary would otherwise be dominated by the
#: neighbouring field or the track beside it.
MIN_CELL_COVERAGE = 0.35


@dataclass
class GridCell:
    """One cell of the display grid, with its own time series per metric."""

    row: int
    col: int
    bounds: tuple[float, float, float, float]
    coverage: float
    pixel_count: int
    #: The cell rectangle intersected with the field boundary, as GeoJSON ring
    #: coordinates. An edge cell is partly outside the field, and painting its whole
    #: rectangle would colour the neighbouring field with this field's values — which
    #: looks like data and is not.
    polygon: list[list[list[float]]] = dataclass_field(default_factory=list)
    #: True when this cell lies in the discarded edge strip and its values were
    #: carried over from the nearest interior cell rather than measured. Inferred,
    #: not observed — the UI must be able to say so.
    extrapolated: bool = False
    metrics: dict[str, list[float | None]] = dataclass_field(default_factory=dict)

    def as_geojson(self) -> dict[str, Any]:
        return {
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": self.polygon or self._rectangle()},
            "properties": {
                "row": self.row,
                "col": self.col,
                "coverage": round(self.coverage, 3),
                "pixels": self.pixel_count,
                "extrapolated": self.extrapolated,
            },
        }

    def _rectangle(self) -> list[list[list[float]]]:
        min_lon, min_lat, max_lon, max_lat = self.bounds
        return [
            [
                [min_lon, min_lat],
                [max_lon, min_lat],
                [max_lon, max_lat],
                [min_lon, max_lat],
                [min_lon, min_lat],
            ]
        ]


@dataclass
class FieldGrid:
    """A field evaluated on a grid over a date range."""

    rows: int
    cols: int
    bounds: tuple[float, float, float, float]
    dates: list[date]
    cells: list[GridCell]
    metrics: list[str]
    scene_count: int
    usable_scene_count: int
    #: Width of the discarded edge strip, in metres. 0 means no edge correction.
    edge_buffer_m: float = 0.0
    #: Band reads the network lost while this grid was read. They are not cached, so a
    #: later read can fill them in: a result built on this grid is not worth keeping.
    #: Counted per extractor, so a read running beside this one may add its own.
    lost_reads: int = 0

    def cell(self, row: int, col: int) -> GridCell | None:
        for candidate in self.cells:
            if candidate.row == row and candidate.col == col:
                return candidate
        return None

    def field_mean(self, metric: str) -> list[float | None]:
        """The field-wide mean per date — the series to compare a cell against."""
        series: list[float | None] = []
        for index in range(len(self.dates)):
            values = [
                value
                for cell in self.cells
                if metric in cell.metrics
                for value in [cell.metrics[metric][index]]
                if value is not None
            ]
            series.append(round(sum(values) / len(values), 4) if values else None)
        return series


class FieldExtractor:
    """Evaluates a field polygon on a grid, one windowed read per band per scene."""

    namespace = "field"

    def __init__(
        self,
        settings: Settings | None = None,
        cache: JsonCache | None = None,
        mirror: PlanetaryMirror | None = None,
    ) -> None:
        self.settings = settings or default_settings
        self.cache = cache if cache is not None else JsonCache(self.settings)
        self.sentinel2 = Sentinel2Source(self.settings, cache=self.cache)
        #: Where identical Collection-1 products are read faster (`sources.mirror`).
        self.mirror = mirror
        self._lost_reads = 0
        self._lost_lock = threading.Lock()

    def extract(
        self,
        geometry: dict[str, Any],
        start: date,
        end: date,
        rows: int | None = None,
        cols: int | None = None,
        cell_size_m: float | None = None,
        metrics: list[str] | None = None,
        max_scenes: int | None = None,
        max_cells: int = MAX_CELLS,
        edge_buffer_m: float = DEFAULT_EDGE_BUFFER_M,
        progress: Callable[[int, int], None] | None = None,
        search_progress: Callable[[int, int], None] | None = None,
    ) -> FieldGrid:
        """Evaluate `geometry` (GeoJSON Polygon, WGS84) on a grid.

        Give either an explicit `rows`/`cols` count or a `cell_size_m`. The size is
        usually what you want: 10 m is Sentinel-2's own resolution, so one cell is one
        pixel and no averaging happens at all. Coarser sizes trade detail for a
        smaller payload and a less noisy picture.

        `edge_buffer_m` excludes a strip along the boundary from measurement, because
        the parcel edge is a legal line rather than the edge of the crop. Cells in that
        strip are still drawn, but their values are carried over from the nearest
        interior cell and flagged as extrapolated.

        `progress(done, total)` is called as each scene is read, from the reading
        threads: a multi-year read takes minutes on a cold cache, and a client waiting
        on it should see it move. `search_progress(done, total)` does the same for the
        scene search before it, one calendar year at a time (`_search`).
        """
        from shapely.geometry import shape

        polygon = shape(geometry)
        bounds = polygon.bounds  # (min_lon, min_lat, max_lon, max_lat)

        if cell_size_m is not None:
            rows, cols = self._grid_shape(bounds, cell_size_m, max_cells)
        elif rows is None or cols is None:
            rows, cols = 10, 10

        items = self._search(bounds, start, end, max_scenes, search_progress)
        logger.info("%d candidate scenes for the field", len(items))

        core, applied_buffer = _erode(polygon, edge_buffer_m, bounds)
        pixel_shape = self._pixel_shape(bounds)

        # Two assignments over the same grid: pixels are only *measured* inside the
        # eroded core, but a cell still belongs to the field if it lies inside the
        # original boundary. The difference between the two is the rim that gets
        # filled by extrapolation.
        cell_index, coverage, pixel_counts = self._cell_assignment(
            core, bounds, pixel_shape, rows, cols
        )
        _, field_coverage, _ = self._cell_assignment(polygon, bounds, pixel_shape, rows, cols)

        wanted = metrics or DEFAULT_FIELD_METRICS

        # Scenes are independent and every one is dominated by network latency, so
        # they overlap. This is the whole cold-path cost: extraction is ~3 ms of
        # arithmetic per scene against ~9 windowed reads, so wall-clock time is
        # entirely a function of how many reads are in flight. Total connections stay
        # bounded by scene_workers * band_workers, which past S3 throttling says
        # should stay around ten.
        workers = min(self.settings.s2_scene_workers * 2, max(1, len(items)))
        lock = threading.Lock()
        done = 0
        lost_before = self._lost_reads

        def read(item: dict[str, Any]) -> dict[str, np.ndarray] | None:
            nonlocal done
            result = self._scene_metrics(item, bounds, pixel_shape, wanted)
            if progress is not None:
                with lock:
                    done += 1
                    progress(done, len(items))
            return result

        with ThreadPoolExecutor(max_workers=workers) as pool:
            rasters = list(pool.map(read, items))

        dates: list[date] = []
        # metric -> list over dates of (rows*cols) arrays
        collected: dict[str, list[np.ndarray]] = {name: [] for name in wanted}
        usable = 0

        for item, per_pixel in zip(items, rasters, strict=True):
            if per_pixel is None:
                continue
            usable += 1
            dates.append(_parse_datetime(item["properties"]["datetime"]).date())
            for name in wanted:
                collected[name].append(
                    _aggregate_to_cells(per_pixel.get(name), cell_index, rows * cols)
                )

        cells = self._build_cells(
            polygon,
            bounds,
            rows,
            cols,
            coverage,
            field_coverage,
            pixel_counts,
            collected,
            wanted,
            len(dates),
        )
        _fill_extrapolated(cells, wanted, len(dates))

        return FieldGrid(
            rows=rows,
            cols=cols,
            bounds=bounds,
            dates=dates,
            cells=cells,
            metrics=wanted,
            scene_count=len(items),
            usable_scene_count=usable,
            edge_buffer_m=applied_buffer,
            lost_reads=self._lost_reads - lost_before,
        )

    # -- internals ---------------------------------------------------------------

    def _search(
        self,
        bounds: tuple[float, float, float, float],
        start: date,
        end: date,
        max_scenes: int | None,
        progress: Callable[[int, int], None] | None = None,
    ) -> list[dict[str, Any]]:
        """The scenes over `bounds` from `start` to `end`, one per instant.

        Searched one calendar year at a time, and each year's searches (Collection 1,
        the fill collection in its years, the mirror) are kept on disk per footprint
        (`_scenes`, `_twins`): a repeat read searches nothing, and a read up to a
        later date searches only its last year again. `max_scenes` caps each search.
        `progress(done, total)` counts the years.
        """
        years = _calendar_years(start, end)
        if progress is not None:
            progress(0, len(years))
        fill = self.settings.s2_fill_collection
        items: list[dict[str, Any]] = []
        twins: list[dict[str, Any]] = []
        for done, (first, last) in enumerate(years, start=1):
            items += self._scenes(self.settings.s2_collection, bounds, first, last, max_scenes)
            if fill and first.year in self.settings.s2_fill_years:
                # The years Collection 1 lacks (2022), exactly as the point path fills
                # them (`Sentinel2Source.search_items`): converted per item
                # (`offset_for`), view angles borrowed from Collection 1 on the same
                # orbit.
                items += self._scenes(fill, bounds, first, last, max_scenes)
            if self.mirror is not None:
                twins += self._twins(bounds, first, last)
            if progress is not None:
                progress(done, len(years))

        # A field near a tile boundary is covered by two overlapping tiles, which would
        # otherwise appear as two observations at the same instant. Keep whichever
        # covers the field with less cloud; at the same instant Collection 1 wins over
        # the fill collection, whose radiometry is only harmonised to it.
        by_moment: dict[str, dict[str, Any]] = {}
        for item in items:
            moment = item["properties"]["datetime"]
            incumbent = by_moment.get(moment)
            if incumbent is None or _preferred(item, incumbent, self.settings.s2_collection):
                by_moment[moment] = item
        chosen = sorted(by_moment.values(), key=lambda i: i["properties"]["datetime"])
        if fill:
            centre = PointQuery(
                lat=0.5 * (bounds[1] + bounds[3]),
                lon=0.5 * (bounds[0] + bounds[2]),
                start=start,
                end=end,
            )
            self.sentinel2.borrow_view_angles(chosen, centre)
        self._attach_mirror(chosen, twins)
        return chosen

    def _scenes(
        self,
        collection: str,
        bounds: tuple[float, float, float, float],
        start: date,
        end: date,
        max_scenes: int | None,
    ) -> list[dict[str, Any]]:
        """One STAC search of `collection` over `bounds`, kept on disk.

        Kept until `end` was searched settled (`JsonCache.get_range`): a search up to
        today is repeated after a few hours, one over a past year lives as long as
        any cached response. Items are kept with what a read uses (`_slim`).
        """
        import warnings

        params = {
            "catalog": self.settings.stac_url,
            "collection": collection,
            "bbox": [round(v, 7) for v in bounds],
            "start": start.isoformat(),
            "end": end.isoformat(),
            "max_cloud_cover": self.settings.s2_max_scene_cloud_cover,
            "max_items": max_scenes,
        }
        cached = self.cache.get_range(SEARCH_NAMESPACE, params, end)
        if cached is not None:
            return list(cached)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Could not parse bucket/account")
            search = self.sentinel2.client.search(
                collections=[collection],
                bbox=list(bounds),
                datetime=f"{start.isoformat()}/{end.isoformat()}",
                query={"eo:cloud_cover": {"lt": self.settings.s2_max_scene_cloud_cover}},
                max_items=max_scenes,
            )
            items = [_slim(item.to_dict()) for item in search.items()]
        self.cache.set_range(SEARCH_NAMESPACE, params, end, items)
        return items

    def _twins(
        self, bounds: tuple[float, float, float, float], start: date, end: date
    ) -> list[dict[str, Any]]:
        """The mirror's scenes over `bounds` (`PlanetaryMirror.search`), kept on disk
        like `_scenes`. A mirror that cannot be searched gives none, and nothing is
        kept, so the next read asks it again."""
        assert self.mirror is not None
        params = {
            "catalog": MIRROR_STAC_URL,
            "collection": MIRROR_COLLECTION,
            "bbox": [round(v, 7) for v in bounds],
            "start": start.isoformat(),
            "end": end.isoformat(),
        }
        cached = self.cache.get_range(SEARCH_NAMESPACE, params, end)
        if cached is not None:
            return list(cached)
        try:
            found = self.mirror.search(bounds, start, end)
        except Exception as exc:  # a mirror outage must cost speed, never data
            logger.warning("mirror search failed, reading Collection 1 only: %s", exc)
            return []
        self.cache.set_range(SEARCH_NAMESPACE, params, end, found)
        return found

    def _attach_mirror(self, items: list[dict[str, Any]], twins: list[dict[str, Any]]) -> None:
        """Mark the scenes the mirror holds as the identical product (`rscf:mirror`)."""
        if self.mirror is None:
            return
        matched = mirror_pair(items, twins)
        for item in items:
            if item["id"] in matched:
                item["rscf:mirror"] = matched[item["id"]]

    def _read(
        self,
        item: dict[str, Any],
        band: str,
        href: str,
        bounds: tuple[float, float, float, float],
        pixel_shape: tuple[int, int],
    ) -> np.ndarray | None:
        """One band's window, from the mirror where it holds the identical product.

        The cache key is the Collection-1 item's either way: the pixels are the same
        bits. A mirror read that fails falls back to Collection 1, and so does one
        whose URL cannot be signed (the token endpoint timed out mid-map in P9c).
        Transient failures are not cached, so the fallback reads afresh.
        """
        cache_id = f"{item['id']}/{band}"
        mirrored = item.get("rscf:mirror", {}).get(band)
        if mirrored is not None and self.mirror is not None:
            try:
                signed = self.mirror.sign(mirrored)
            except Exception as exc:  # a mirror outage must cost speed, never data
                logger.warning(
                    "mirror signing failed, reading %s from Collection 1: %s", cache_id, exc
                )
                signed = None
            array = (
                self.sentinel2.read_window(signed, bounds, pixel_shape, cache_id=cache_id)
                if signed is not None
                else None
            )
            if array is not None:
                return array

        def lost() -> None:
            with self._lost_lock:
                self._lost_reads += 1

        return self.sentinel2.read_window(
            href, bounds, pixel_shape, cache_id=cache_id, on_lost=lost
        )

    def _grid_shape(
        self, bounds: tuple[float, float, float, float], cell_size_m: float, max_cells: int
    ) -> tuple[int, int]:
        """Rows and columns for a given cell size, capped so a payload stays sane."""
        height_m, width_m = _extent_metres(bounds)
        rows = max(1, round(height_m / cell_size_m))
        cols = max(1, round(width_m / cell_size_m))

        if rows * cols > max_cells:
            raise ValueError(
                f"{cell_size_m:.0f} m cells over this field would be {rows}x{cols} = "
                f"{rows * cols} cells, above the {max_cells} limit. Use a coarser "
                f"cell size — at least {math.ceil(math.sqrt(height_m * width_m / max_cells))} m."
            )
        return rows, cols

    def _pixel_shape(self, bounds: tuple[float, float, float, float]) -> tuple[int, int]:
        """Pixel dimensions of the read window at native resolution."""
        height_m, width_m = _extent_metres(bounds)
        height = max(1, round(height_m / NATIVE_RESOLUTION_M))
        width = max(1, round(width_m / NATIVE_RESOLUTION_M))
        # A cap keeps a pathological request (someone drawing a polygon over half of
        # Austria) from trying to allocate gigabytes.
        return (min(height, MAX_PIXELS_PER_SIDE), min(width, MAX_PIXELS_PER_SIDE))

    def _cell_assignment(
        self,
        polygon: Any,
        bounds: tuple[float, float, float, float],
        pixel_shape: tuple[int, int],
        rows: int,
        cols: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map every pixel to a cell index, or -1 when outside the field.

        Returns the per-pixel cell index, per-cell coverage, and per-cell pixel count.
        """
        import shapely

        height, width = pixel_shape
        min_lon, min_lat, max_lon, max_lat = bounds

        # Pixel centres, so a pixel is judged by where its middle lies.
        lon_step = (max_lon - min_lon) / width
        lat_step = (max_lat - min_lat) / height
        lons = min_lon + (np.arange(width) + 0.5) * lon_step
        # Row 0 is the top of the raster, i.e. maximum latitude.
        lats = max_lat - (np.arange(height) + 0.5) * lat_step

        lon_grid, lat_grid = np.meshgrid(lons, lats)
        # shapely 2's contains_xy tests the whole grid in one call. The Python loop it
        # replaces was, with the metric arithmetic, the reason a field took minutes.
        inside = shapely.contains_xy(polygon, lon_grid, lat_grid)

        cell_rows = np.minimum(
            rows - 1, ((max_lat - lat_grid) / (max_lat - min_lat) * rows).astype(np.int32)
        )
        cell_cols = np.minimum(
            cols - 1, ((lon_grid - min_lon) / (max_lon - min_lon) * cols).astype(np.int32)
        )
        flat = cell_rows * cols + cell_cols

        cell_index = np.where(inside, flat, -1).astype(np.int32)
        total_count = np.bincount(flat.ravel(), minlength=rows * cols)
        inside_count = np.bincount(flat[inside].ravel(), minlength=rows * cols)

        with np.errstate(invalid="ignore", divide="ignore"):
            coverage = np.where(total_count > 0, inside_count / np.maximum(total_count, 1), 0.0)
        return cell_index, coverage, inside_count

    def _scene_metrics(
        self,
        item: dict[str, Any],
        bounds: tuple[float, float, float, float],
        pixel_shape: tuple[int, int],
        wanted: list[str],
    ) -> dict[str, np.ndarray] | None:
        """Per-pixel metric rasters for one scene, or None if nothing is usable.

        Not cached here. The expensive part is the band reads, which cache themselves,
        and the arithmetic on top costs milliseconds. Caching the computed product
        instead would key on the metric set, so asking for NDVI after LAI would miss
        and re-read every band over the network — which is exactly what a client does
        when the user switches metric.
        """
        return self._compute_scene_metrics(item, bounds, pixel_shape, wanted)

    def _compute_scene_metrics(
        self,
        item: dict[str, Any],
        bounds: tuple[float, float, float, float],
        pixel_shape: tuple[int, int],
        wanted: list[str],
    ) -> dict[str, np.ndarray] | None:
        assets = item.get("assets", {})
        properties = item.get("properties", {})

        scl = (
            self._read(item, "scl", assets["scl"]["href"], bounds, pixel_shape)
            if "scl" in assets
            else None
        )
        if scl is None:
            return None

        # Per-pixel cloud decision, exactly as in the point path: the tile-level
        # cloud percentage says nothing about any individual pixel.
        usable_mask = np.zeros(pixel_shape, dtype=bool)
        for value in np.unique(scl[np.isfinite(scl)]):
            try:
                if SceneClass(int(value)).is_usable:
                    usable_mask |= scl == value
            except ValueError:
                continue
        if not usable_mask.any():
            return None

        needed_bands = _bands_for_metrics(wanted)
        assets_by_band = {
            band: assets[name]["href"]
            for name, band in self.settings.s2_assets.items()
            if band in needed_bands and name in assets
        }
        if not assets_by_band:
            return None

        # All bands are resampled onto one shape on read, so the 20 m bands line up
        # with the 10 m ones and per-pixel arithmetic is valid.
        with ThreadPoolExecutor(max_workers=self.settings.s2_band_workers) as pool:
            futures = {
                band: pool.submit(self._read, item, band, href, bounds, pixel_shape)
                for band, href in assets_by_band.items()
            }
            raw = {band: future.result() for band, future in futures.items()}

        offset = self.sentinel2.offset_for(item)
        reflectance = {
            band: (array + offset) / self.settings.s2_scale
            for band, array in raw.items()
            if array is not None
        }
        if not reflectance:
            return None

        geometry = ViewingGeometry.from_stac_properties(properties)
        return _metric_rasters(reflectance, usable_mask, geometry, wanted)

    def _build_cells(
        self,
        polygon: Any,
        bounds: tuple[float, float, float, float],
        rows: int,
        cols: int,
        coverage: np.ndarray,
        field_coverage: np.ndarray,
        pixel_counts: np.ndarray,
        collected: dict[str, list[np.ndarray]],
        wanted: list[str],
        n_dates: int,
    ) -> list[GridCell]:
        min_lon, min_lat, max_lon, max_lat = bounds
        lon_step = (max_lon - min_lon) / cols
        lat_step = (max_lat - min_lat) / rows

        cells: list[GridCell] = []
        for row in range(rows):
            for col in range(cols):
                flat = row * cols + col
                measured = coverage[flat] >= MIN_CELL_COVERAGE
                in_field = field_coverage[flat] >= MIN_CELL_COVERAGE
                if not in_field:
                    continue
                cell_bounds = (
                    min_lon + col * lon_step,
                    max_lat - (row + 1) * lat_step,
                    min_lon + (col + 1) * lon_step,
                    max_lat - row * lat_step,
                )
                cell = GridCell(
                    row=row,
                    col=col,
                    bounds=cell_bounds,
                    # Coverage is reported against the field, which is what a reader
                    # means by "how much of this cell is the field".
                    coverage=float(field_coverage[flat]),
                    pixel_count=int(pixel_counts[flat]),
                    extrapolated=not measured,
                    # Only boundary cells need clipping. An interior cell is its own
                    # rectangle, and the client draws that when `polygon` is empty —
                    # which at 10 m spares thousands of intersections and a large
                    # slice of the payload, since most cells are interior.
                    polygon=(
                        []
                        if field_coverage[flat] >= FULLY_INSIDE
                        else _clip_to_field(polygon, cell_bounds)
                    ),
                )
                if measured:
                    for name in wanted:
                        series = collected.get(name, [])
                        cell.metrics[name] = [
                            _finite_or_none(series[i][flat]) if i < len(series) else None
                            for i in range(n_dates)
                        ]
                else:
                    # Filled from a neighbour by `_fill_extrapolated` once every
                    # measured cell exists.
                    cell.metrics = {name: [None] * n_dates for name in wanted}
                cells.append(cell)
        return cells


#: Metrics the field view offers by default: the two least-saturating targets, NDVI
#: for comparability, and the two stress indicators.
DEFAULT_FIELD_METRICS = ["lai", "cire", "ndvi", "ndmi", "fapar"]


def _metric_rasters(
    reflectance: dict[str, np.ndarray],
    usable_mask: np.ndarray,
    geometry: ViewingGeometry | None,
    wanted: list[str],
) -> dict[str, np.ndarray]:
    """Compute the requested metrics per pixel, NaN where the pixel is unusable.

    Fully vectorised. The per-pixel Python version of this was the single largest cost
    in a field request — around 40 000 pixels times 20 scenes times a metric each —
    while the arithmetic is elementwise and the biophysical network is three small
    matrix operations.
    """
    shape = usable_mask.shape
    output: dict[str, np.ndarray] = {name: np.full(shape, np.nan) for name in wanted}

    # Mask first, so unusable pixels propagate as NaN through every formula rather
    # than being tested for individually.
    masked = {band: np.where(usable_mask, array, np.nan) for band, array in reflectance.items()}

    index_names = [n for n in wanted if n not in BIOPHYSICAL_METRICS]
    biophysical_names = [n for n in wanted if n in BIOPHYSICAL_METRICS]

    if index_names:
        for name, values in indices_arrays(masked, index_names).items():
            output[name] = values

    if biophysical_names and geometry is not None:
        for name, values in biophysical_arrays(masked, geometry, biophysical_names).items():
            output[name] = np.asarray(values, dtype=float)

    return output


def _aggregate_to_cells(
    raster: np.ndarray | None, cell_index: np.ndarray, n_cells: int
) -> np.ndarray:
    """Mean of the pixels of each cell, ignoring NaN and out-of-field pixels."""
    out = np.full(n_cells, np.nan)
    if raster is None:
        return out

    flat_cells = cell_index.ravel()
    flat_values = raster.ravel()
    valid = (flat_cells >= 0) & np.isfinite(flat_values)
    if not valid.any():
        return out

    sums = np.bincount(flat_cells[valid], weights=flat_values[valid], minlength=n_cells)
    counts = np.bincount(flat_cells[valid], minlength=n_cells)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    return out


def _erode(
    polygon: Any, buffer_m: float, bounds: tuple[float, float, float, float]
) -> tuple[Any, float]:
    """Shrink the field inward by `buffer_m`, or give up and return it unchanged.

    Returns `(core, applied_buffer_m)`. A narrow field can be narrower than twice the
    buffer, in which case eroding it leaves nothing and there is no honest way to
    apply the correction — better to measure the whole field and say the buffer was
    not applied than to return an empty grid.
    """
    if buffer_m <= 0:
        return polygon, 0.0

    # Longitude degrees shrink with latitude, so a buffer in degrees is anisotropic.
    # Scaling by the longitude factor keeps the strip at least as wide as asked for in
    # both directions.
    _, min_lat, _, max_lat = bounds
    metres_per_degree = 111_132.0 * math.cos(math.radians(0.5 * (min_lat + max_lat)))
    buffer_deg = buffer_m / metres_per_degree

    try:
        core = polygon.buffer(-buffer_deg)
    except Exception:
        logger.warning("could not erode the field boundary; measuring the whole field")
        return polygon, 0.0

    if core.is_empty or core.area <= 0:
        logger.info(
            "a %.0f m edge buffer would leave nothing of this field; not applying it",
            buffer_m,
        )
        return polygon, 0.0
    return core, buffer_m


def _fill_extrapolated(cells: list[GridCell], metrics: list[str], n_dates: int) -> None:
    """Give each edge cell the values of the nearest measured cell.

    This is a nearest-neighbour, i.e. Voronoi, assignment: the field is partitioned by
    which measured cell is closest, and each discarded edge cell adopts that cell's
    series. It projects the interior outward rather than inventing a gradient, which
    is the most that can be claimed without measuring the rim.

    The source is chosen once, from geometry alone, and not per date. An edge cell
    therefore always borrows from the same neighbour, so the map does not flicker as
    the date changes — and a cloudy source stays a gap rather than being papered over
    with whichever neighbour happened to be clear.
    """
    measured = [cell for cell in cells if not cell.extrapolated]
    rim = [cell for cell in cells if cell.extrapolated]
    if not measured or not rim:
        return

    source_positions = np.array([[cell.row, cell.col] for cell in measured], dtype=float)
    rim_positions = np.array([[cell.row, cell.col] for cell in rim], dtype=float)

    # Squared distances between every rim cell and every measured cell. A few hundred
    # by a few thousand is trivial for numpy, and avoids a spatial-index dependency.
    deltas = rim_positions[:, None, :] - source_positions[None, :, :]
    nearest = np.argmin((deltas**2).sum(axis=2), axis=1)

    for cell, source_index in zip(rim, nearest, strict=True):
        source = measured[int(source_index)]
        for name in metrics:
            series = source.metrics.get(name)
            cell.metrics[name] = list(series) if series else [None] * n_dates


def _clip_to_field(
    polygon: Any, bounds: tuple[float, float, float, float]
) -> list[list[list[float]]]:
    """The cell rectangle intersected with the field, as GeoJSON ring coordinates.

    Returns the exterior ring of the largest resulting piece. An awkward boundary can
    split a cell into several fragments; drawing only the largest keeps the payload
    small and the map legible, at the cost of a sliver going unpainted.
    """
    from shapely.geometry import box

    try:
        clipped = polygon.intersection(box(*bounds))
    except Exception:
        logger.warning("could not clip cell %s to the field", bounds)
        return []

    if clipped.is_empty:
        return []
    if clipped.geom_type == "GeometryCollection":
        polygons = [g for g in clipped.geoms if g.geom_type in ("Polygon", "MultiPolygon")]
        if not polygons:
            return []
        clipped = max(polygons, key=lambda g: g.area)
    if clipped.geom_type == "MultiPolygon":
        clipped = max(clipped.geoms, key=lambda g: g.area)
    if clipped.geom_type != "Polygon":
        return []

    return [[[round(x, 7), round(y, 7)] for x, y in clipped.exterior.coords]]


#: The fixed input vector of the biophysical networks. Note B8A, the narrow NIR
#: band — *not* B08, the wide one the vegetation indices use. The two are different
#: bands and are not interchangeable.
BIOPHYSICAL_BANDS = frozenset({"B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12"})

#: Bands each index needs, by index name.
INDEX_BAND_REQUIREMENTS: dict[str, set[str]] = {}


def _bands_for_metrics(metrics: list[str]) -> set[str]:
    """The bands needed to compute the requested metrics, and nothing more.

    Reading only what is needed matters: dropping from thirteen bands to the two NDVI
    requires cuts a scene's cost by a factor of six.

    The biophysical set is a *union* with the index requirements, never a replacement
    for them. It contains B8A but not B08, so returning it alone silently starved
    NDVI, CIre and NDMI of their NIR band — they came back empty whenever LAI was
    also requested, which is the default.
    """
    needed: set[str] = set()
    if any(m in BIOPHYSICAL_METRICS for m in metrics):
        needed |= BIOPHYSICAL_BANDS

    requirements = {
        "ndvi": {"B04", "B08"},
        "kndvi": {"B04", "B08"},
        "nirv": {"B04", "B08"},
        "evi2": {"B04", "B08"},
        "savi": {"B04", "B08"},
        "msavi2": {"B04", "B08"},
        "evi": {"B02", "B04", "B08"},
        "ndre": {"B05", "B08"},
        "cire": {"B05", "B08"},
        "gcvi": {"B03", "B08"},
        "mtci": {"B04", "B05", "B06"},
        "ireci": {"B04", "B05", "B06", "B07"},
        "ndmi": {"B08", "B11"},
        "ndwi": {"B03", "B08"},
        "nbr": {"B08", "B12"},
    }
    for metric in metrics:
        needed |= requirements.get(metric, set())
    return needed or {"B04", "B08"}


def index_band_requirements() -> dict[str, set[str]]:
    """Exposed for tests, so the requirement table can be checked against the
    formulas rather than trusted."""
    return {
        "ndvi": {"B04", "B08"},
        "kndvi": {"B04", "B08"},
        "nirv": {"B04", "B08"},
        "evi2": {"B04", "B08"},
        "savi": {"B04", "B08"},
        "msavi2": {"B04", "B08"},
        "evi": {"B02", "B04", "B08"},
        "ndre": {"B05", "B08"},
        "cire": {"B05", "B08"},
        "gcvi": {"B03", "B08"},
        "mtci": {"B04", "B05", "B06"},
        "ireci": {"B04", "B05", "B06", "B07"},
        "ndmi": {"B08", "B11"},
        "ndwi": {"B03", "B08"},
        "nbr": {"B08", "B12"},
    }


def _to_jsonable(array: np.ndarray) -> list[float | None]:
    return [None if not np.isfinite(v) else round(float(v), 5) for v in array.ravel()]


def _finite_or_none(value: float) -> float | None:
    return None if not np.isfinite(value) else round(float(value), 4)


def _calendar_years(start: date, end: date) -> list[tuple[date, date]]:
    """`start` to `end` cut at each new year: the unit a scene search is kept in."""
    return [
        (max(start, date(year, 1, 1)), min(end, date(year, 12, 31)))
        for year in range(start.year, end.year + 1)
    ]


def _slim(item: dict[str, Any]) -> dict[str, Any]:
    """A STAC item cut to what a read uses: id, collection, properties and each
    asset's href. A tenth of the whole item, for a search kept on disk."""
    return {
        "id": item["id"],
        "collection": item.get("collection"),
        "properties": item.get("properties", {}),
        "assets": {
            key: {"href": asset["href"]}
            for key, asset in item.get("assets", {}).items()
            if "href" in asset
        },
    }


def _preferred(item: dict[str, Any], incumbent: dict[str, Any], main: str) -> bool:
    """Whether `item` should replace `incumbent` at the same instant."""
    item_main = bool(item.get("collection", main) == main)
    incumbent_main = bool(incumbent.get("collection", main) == main)
    if item_main != incumbent_main:
        return item_main
    return _cloud(item) < _cloud(incumbent)


def _cloud(item: dict[str, Any]) -> float:
    return float(item.get("properties", {}).get("eo:cloud_cover") or 100.0)


def _parse_datetime(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _extent_metres(bounds: tuple[float, float, float, float]) -> tuple[float, float]:
    """Height and width of a WGS84 bbox in metres, at its own latitude."""
    min_lon, min_lat, max_lon, max_lat = bounds
    metres_per_degree_lat = 111_132.0
    height_m = (max_lat - min_lat) * metres_per_degree_lat
    width_m = (
        (max_lon - min_lon)
        * metres_per_degree_lat
        * math.cos(math.radians(0.5 * (min_lat + max_lat)))
    )
    return height_m, width_m


__all__ = [
    "BIOPHYSICAL_BANDS",
    "DEFAULT_EDGE_BUFFER_M",
    "DEFAULT_FIELD_METRICS",
    "MAX_CELLS",
    "MIN_CELL_COVERAGE",
    "NATIVE_RESOLUTION_M",
    "FieldExtractor",
    "FieldGrid",
    "GridCell",
]
