"""The pixel store: a site's parcel read whole at 10 m, every season (ADR-0013).

Until v2 every site was one pixel, the site point. Here a site is every interior pixel
of the parcels it lay in from 2019 to 2026, on one grid fixed for the site, so that a
pixel is the same place in every season and has its own history.

The grid is read once over the union of the site's parcels (`field.FieldExtractor`
with 10 m cells, which are Sentinel-2's own pixels). A pixel then counts for a season
only if its centre lies inside *that season's* parcel shrunk by the edge buffer: its
crop that season is the crop of its own parcel, and the headland strip is never fitted,
scored or forecast. A pixel outside the season's parcel lay in some other field that
season, so its values there belong to another crop and are not used.

One compressed file per site, not one series per pixel: half a million small files
would cost more to open than the reads that filled them. Weather and soil are not
stored here: they are the field's and come from the site's point series.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from remote_sensing_crop_forecast.field import FieldGrid, _erode
from remote_sensing_crop_forecast.models import PointQuery

if TYPE_CHECKING:
    from remote_sensing_crop_forecast.sources import InvekosSource


@dataclass(frozen=True)
class SeasonParcel:
    """The INVEKOS parcel covering the site point in one season."""

    year: int
    snar_code: str | None
    crop_name: str | None
    #: GeoJSON geometry in WGS84.
    geometry: dict[str, Any]


@dataclass
class PixelField:
    """Every measured pixel of a site's grid, its LAI, and where it counts per season."""

    site_id: str
    lat: float
    lon: float
    #: Grid bounds (min_lon, min_lat, max_lon, max_lat) and shape, fixed for the site.
    bounds: tuple[float, float, float, float]
    grid_rows: int
    grid_cols: int
    edge_buffer_m: float
    dates: list[date]
    #: Per pixel: grid row and column, and its centre.
    rows: np.ndarray
    cols: np.ndarray
    pixel_lat: np.ndarray
    pixel_lon: np.ndarray
    #: `(n_pixels, n_dates)`, NaN where the pixel had no usable reading.
    lai: np.ndarray
    #: Season year -> per pixel: an interior pixel of that season's parcel.
    interior: dict[int, np.ndarray]
    #: Season year -> the parcel at the site point, or None when there was none.
    parcels: dict[int, SeasonParcel | None]

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.site_id}.npz"
        years = sorted(self.interior)
        meta = {
            "site_id": self.site_id,
            "lat": self.lat,
            "lon": self.lon,
            "bounds": list(self.bounds),
            "grid_rows": self.grid_rows,
            "grid_cols": self.grid_cols,
            "edge_buffer_m": self.edge_buffer_m,
            "years": years,
            "parcels": {
                str(year): (asdict(parcel) if parcel is not None else None)
                for year, parcel in self.parcels.items()
            },
        }
        np.savez_compressed(
            path,
            meta=np.array(json.dumps(meta)),
            dates=np.array([d.toordinal() for d in self.dates], dtype=np.int32),
            rows=self.rows.astype(np.int16),
            cols=self.cols.astype(np.int16),
            pixel_lat=self.pixel_lat.astype(np.float64),
            pixel_lon=self.pixel_lon.astype(np.float64),
            lai=self.lai.astype(np.float32),
            interior=(
                np.stack([self.interior[year] for year in years])
                if years
                else np.zeros((0, len(self.rows)), dtype=bool)
            ),
        )
        return path

    @classmethod
    def load(cls, path: Path) -> PixelField:
        with np.load(path) as data:
            meta = json.loads(str(data["meta"]))
            interior = data["interior"]
            return cls(
                site_id=meta["site_id"],
                lat=meta["lat"],
                lon=meta["lon"],
                bounds=tuple(meta["bounds"]),
                grid_rows=meta["grid_rows"],
                grid_cols=meta["grid_cols"],
                edge_buffer_m=meta["edge_buffer_m"],
                dates=[date.fromordinal(int(d)) for d in data["dates"]],
                rows=data["rows"].astype(np.int32),
                cols=data["cols"].astype(np.int32),
                pixel_lat=data["pixel_lat"],
                pixel_lon=data["pixel_lon"],
                lai=data["lai"],
                interior={
                    int(year): interior[index].astype(bool)
                    for index, year in enumerate(meta["years"])
                },
                parcels={
                    int(year): (SeasonParcel(**parcel) if parcel is not None else None)
                    for year, parcel in meta["parcels"].items()
                },
            )


def pixel_field_from_grid(
    site_id: str,
    lat: float,
    lon: float,
    grid: FieldGrid,
    parcels: dict[int, SeasonParcel | None],
    edge_buffer_m: float,
) -> PixelField:
    """The pixel store for one site from a 10 m grid read over its parcels.

    Only measured cells become pixels: a cell the extractor filled in from a
    neighbour (`extrapolated`) was never observed.
    """
    import shapely
    from shapely.geometry import shape

    measured = [cell for cell in grid.cells if not cell.extrapolated]
    n_dates = len(grid.dates)
    lai = np.full((len(measured), n_dates), np.nan, dtype=np.float32)
    for index, cell in enumerate(measured):
        series = cell.metrics.get("lai") or []
        for step, value in enumerate(series[:n_dates]):
            if value is not None:
                lai[index, step] = value

    bounds = np.array([cell.bounds for cell in measured], dtype=np.float64).reshape(-1, 4)
    pixel_lon = 0.5 * (bounds[:, 0] + bounds[:, 2])
    pixel_lat = 0.5 * (bounds[:, 1] + bounds[:, 3])

    interior: dict[int, np.ndarray] = {}
    for year, parcel in parcels.items():
        if parcel is None:
            interior[year] = np.zeros(len(measured), dtype=bool)
            continue
        polygon = shape(parcel.geometry)
        core, _ = _erode(polygon, edge_buffer_m, polygon.bounds)
        interior[year] = np.asarray(shapely.contains_xy(core, pixel_lon, pixel_lat), dtype=bool)

    return PixelField(
        site_id=site_id,
        lat=lat,
        lon=lon,
        bounds=grid.bounds,
        grid_rows=grid.rows,
        grid_cols=grid.cols,
        edge_buffer_m=edge_buffer_m,
        dates=list(grid.dates),
        rows=np.array([cell.row for cell in measured], dtype=np.int32),
        cols=np.array([cell.col for cell in measured], dtype=np.int32),
        pixel_lat=pixel_lat,
        pixel_lon=pixel_lon,
        lai=lai,
        interior=interior,
        parcels=dict(parcels),
    )


def season_parcels(
    invekos: InvekosSource, lat: float, lon: float, years: tuple[int, ...]
) -> dict[int, SeasonParcel | None]:
    """The INVEKOS parcel covering a point in every season, None where there was none.

    Asked with the same small bbox `sampling.expand_to_sites` used for the crop
    rotation, so most of these requests are already in the cache.
    """
    from shapely.geometry import Point

    point = Point(lon, lat)
    parcels: dict[int, SeasonParcel | None] = {}
    for year in years:
        query = PointQuery(lat=lat, lon=lon, start=date(year, 6, 1), end=date(year, 6, 2))
        parcels[year] = None
        for record, geometry in invekos.list_parcels(query.bbox(), year, limit=20):
            if geometry.covers(point):
                parcels[year] = SeasonParcel(
                    year=year,
                    snar_code=record.snar_code,
                    crop_name=record.crop_name,
                    geometry=geometry.__geo_interface__,
                )
                break
    return parcels


def union_geometry(parcels: dict[int, SeasonParcel | None]) -> dict[str, Any]:
    """The union of the seasons' parcels: the one area a site's grid is read over."""
    from shapely.geometry import shape
    from shapely.ops import unary_union

    union = unary_union([shape(p.geometry) for p in parcels.values() if p is not None])
    return dict(union.__geo_interface__)
