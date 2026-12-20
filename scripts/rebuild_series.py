"""Rebuild the site series offline, with each step's value as a forecaster knew it.

    uv run python scripts/rebuild_series.py metadata                 # ~55 MB of scene metadata
    uv run python scripts/rebuild_series.py rebuild data/wheat --out-root data/asof

The series `build_sites.py` wrote before this script existed were despiked over the whole
record, so whether the last scene before a forecast date survived was decided by the
scene after it: a reading from the future. `dataset.build_feature_frame` now writes an
`*_as_of` column beside every despiked one; this script adds them to the stored series
without fetching a pixel.

1. `metadata` reads the scenes over Austria from the STAC catalogue, without assets: id,
   footprint, cloud cover and angles, through the cache.
2. `rebuild` replays `Sentinel2Source.fetch` for every site of a dataset from the pixel
   cache. A pixel that is not cached is counted as lost, never read. The canopy columns
   are computed again with the code the collection uses and written to
   `<out-root>/<dataset>/series`, next to copies of `sites.jsonl` and `manifest.csv`.
   Weather, soil and calendar columns are copied from the stored series. The stored
   series are only read.
3. Every rebuilt column is compared with the stored one (whole-record despiking), and
   the differences are written to `<out-root>/<dataset>/check.csv`. Only a rebuild that
   reproduces the stored series can be trusted with the new columns.
"""

from __future__ import annotations

import argparse
import shutil
from calendar import monthrange
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shapely
from pystac_client import Client
from shapely.geometry import shape

from remote_sensing_crop_forecast.cache import JsonCache
from remote_sensing_crop_forecast.config import Settings
from remote_sensing_crop_forecast.forecast.dataset import build_feature_frame
from remote_sensing_crop_forecast.forecast.features import FeatureSpec
from remote_sensing_crop_forecast.forecast.quality import AS_OF_SUFFIX, DEFAULT_MIN_DEVIATION
from remote_sensing_crop_forecast.models import PointBundle, PointQuery
from remote_sensing_crop_forecast.sources.sentinel2 import Sentinel2Source, TransientReadError

MAIN, FILL = "sentinel-2-c1-l2a", "sentinel-2-l2a"
AUSTRIA = (9.4, 46.3, 17.3, 49.1)
MONTHS = [(year, month) for year in range(2018, 2027) for month in range(1, 13)]
NAMESPACE = "scene_metadata"
PROPERTIES = (
    "datetime",
    "eo:cloud_cover",
    "view:incidence_angle",
    "view:azimuth",
    "view:sun_azimuth",
    "view:sun_elevation",
    "s2:product_uri",
    "s2:processing_baseline",
    "earthsearch:boa_offset_applied",
)
#: The bands `build_sites.py` reads (its `USED_BANDS`), and every band the earliest
#: collections read. Asked for per dataset by the columns the stored series has.
BANDS = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12")
#: A rebuilt value equals the stored one up to this.
TOLERANCE = 1e-6


def month_items(settings: Settings, collection: str, year: int, month: int) -> list[dict[str, Any]]:
    """The scenes over Austria in one month, without assets, through the cache."""
    cache = JsonCache(settings)
    params = {"collection": collection, "year": year, "month": month, "bbox": AUSTRIA}
    cached = cache.get(NAMESPACE, params)
    if cached is not None:
        return list(cached)
    search = Client.open(settings.stac_url, timeout=settings.http_timeout).search(
        collections=[collection],
        bbox=AUSTRIA,
        datetime=f"{year}-{month:02d}-01/{year}-{month:02d}-{monthrange(year, month)[1]}",
        query={"eo:cloud_cover": {"lt": settings.s2_max_scene_cloud_cover}},
        fields={
            "include": ["id", "collection", "geometry", *(f"properties.{p}" for p in PROPERTIES)],
            "exclude": ["assets", "links"],
        },
        limit=250,
    )
    items = [
        {
            "id": item["id"],
            "collection": item["collection"],
            "geometry": item["geometry"],
            "properties": {k: v for k, v in item["properties"].items() if k in PROPERTIES},
        }
        for item in search.items_as_dicts()
    ]
    cache.set(NAMESPACE, params, items)
    return items


def wanted_months() -> list[tuple[str, int, int]]:
    last = (2026, 11)
    main = [(MAIN, y, m) for y, m in MONTHS if (2018, 8) <= (y, m) <= last]
    return main + [(FILL, 2022, m) for m in range(1, 13)]


def stage_metadata(args: argparse.Namespace) -> None:
    settings = Settings()
    total = 0
    for collection, year, month in wanted_months():
        found = month_items(settings, collection, year, month)
        total += len(found)
        print(f"{collection} {year}-{month:02d}: {len(found)} scenes", flush=True)
    print(f"{total} scenes")


class CachedSentinel2(Sentinel2Source):
    """`Sentinel2Source` on the pixel cache and the scene metadata alone.

    The search is answered from the metadata by footprint, date and cloud cover; a pixel
    the cache does not hold is lost, as a read that failed on the network would be.
    """

    def __init__(self, settings: Settings, items: list[dict[str, Any]]) -> None:
        super().__init__(settings)
        self._items = items
        self._shapes = shapely.prepare(g := np.array([shape(i["geometry"]) for i in items])) or g
        self._days = np.array([i["properties"]["datetime"][:10] for i in items])
        self._collections = np.array([i["collection"] for i in items])
        self.lost = 0
        self._near: tuple[tuple[float, float], np.ndarray] | None = None

    def _search(
        self, collection: str, start: date, end: date, query: PointQuery, limit: int | None
    ) -> list[dict[str, Any]]:
        place = (query.lon, query.lat)
        if self._near is None or self._near[0] != place:
            hits = np.flatnonzero(shapely.intersects(self._shapes, shapely.Point(place)))
            self._near = (place, hits)
        hits = self._near[1]
        keep = (
            (self._collections[hits] == collection)
            & (self._days[hits] >= start.isoformat())
            & (self._days[hits] <= end.isoformat())
        )
        out = []
        for index in hits[keep]:
            item = self._items[index]
            assets = {name: {"href": ""} for name in ("scl", *self.settings.s2_assets)}
            out.append({**item, "properties": dict(item["properties"]), "assets": assets})
        return out

    def _read_pixel_uncached(self, href: str, lon: float, lat: float) -> float | None:
        self.lost += 1
        raise TransientReadError("not in the pixel cache")


_SOURCE: CachedSentinel2 | None = None


def _settings(fill: bool) -> Settings:
    # The archive never changes, and the collections are months old: no expiry here.
    return Settings(
        cache_ttl_days=0,
        s2_fill_collection=FILL if fill else None,
        # One site per process; the reads are small local files.
        s2_scene_workers=1,
        s2_band_workers=1,
    )


def _start_worker(fill: bool) -> None:
    global _SOURCE
    settings = _settings(fill)
    items = [item for month in wanted_months() for item in month_items(settings, *month)]
    _SOURCE = CachedSentinel2(settings, items)


def rebuild_site(job: tuple[dict[str, Any], Path, Path]) -> dict[str, Any]:
    """One site: replayed, compared with the stored series and written with the new columns."""
    row, stored_path, out_path = job
    assert _SOURCE is not None
    stored = pd.read_csv(stored_path, index_col="date", parse_dates=True)
    query = PointQuery(
        lat=float(row["lat"]),
        lon=float(row["lon"]),
        start=date.fromisoformat(str(row["fetch_start"])),
        end=date.fromisoformat(str(row["fetch_end"])),
    )
    _SOURCE.lost = 0
    bands = [band for band in BANDS if band in stored.columns]
    bundle = PointBundle(query=query, observations=_SOURCE.fetch(query, bands=bands))
    frame = build_feature_frame(bundle, FeatureSpec(freq="5D", targets=("lai", "cire", "ndvi")))
    report: dict[str, Any] = {
        "site_id": row["site_id"],
        "steps": len(stored),
        "steps_rebuilt": len(frame),
        "same_grid": stored.index.equals(frame.index),
        "pixels_lost": _SOURCE.lost,
        "scenes_stored": row.get("usable_observations"),
        "scenes_rebuilt": len(bundle.usable_observations),
    }
    frame = frame.reindex(stored.index)
    merged = stored.copy()
    for column in DEFAULT_MIN_DEVIATION:
        old, new = stored[column].to_numpy(float), frame[column].to_numpy(float)
        differs = ~np.isclose(old, new, rtol=0, atol=TOLERANCE, equal_nan=True)
        report[f"{column}_differs"] = int(differs.sum())
        known = frame[f"{column}{AS_OF_SUFFIX}"].to_numpy(float)
        # A struck last scene: no value in the whole record, or another mean of the step.
        report[f"{column}_as_of_differs"] = int(
            (~np.isclose(new, known, rtol=0, atol=TOLERANCE, equal_nan=True)).sum()
        )
        merged[f"{column}{AS_OF_SUFFIX}"] = known
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(out_path, index_label="date")
    return report


def stage_rebuild(args: argparse.Namespace) -> None:
    for dataset in map(Path, args.datasets):
        out = Path(args.out_root) / dataset.name
        if out.resolve() == dataset.resolve():
            raise SystemExit("the stored series are never overwritten: give another --out-root")
        out.mkdir(parents=True, exist_ok=True)
        manifest = pd.read_csv(dataset / "manifest.csv").drop_duplicates("site_id", keep="last")
        jobs = [
            (row, stored, out / "series" / stored.name)
            for row in manifest.to_dict("records")
            if (stored := dataset / "series" / f"{row['site_id']}.csv.gz").exists()
        ][: args.limit]
        with ProcessPoolExecutor(args.workers, initializer=_start_worker, initargs=(True,)) as pool:
            reports = []
            for report in pool.map(rebuild_site, jobs):
                reports.append(report)
                if len(reports) % 20 == 0:
                    print(f"{dataset.name}: {len(reports)}/{len(jobs)}", flush=True)
        check = pd.DataFrame(reports)
        check.to_csv(out / "check.csv", index=False)
        for name in ("sites.jsonl", "manifest.csv"):
            shutil.copyfile(dataset / name, out / name)
        print(
            f"{dataset.name}: {len(check)} sites, {int(check.same_grid.sum())} on the same grid, "
            f"LAI differs on {int(check.lai_differs.sum())} of {int(check.steps.sum())} steps in "
            f"{int((check.lai_differs > 0).sum())} sites, {int(check.pixels_lost.sum())} pixels "
            f"lost; the as-of LAI differs on {int(check.lai_as_of_differs.sum())} steps",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    metadata = sub.add_parser("metadata", help="read the scenes' metadata, without assets")
    metadata.set_defaults(func=stage_metadata)
    rebuild = sub.add_parser("rebuild", help="replay the stored series from the pixel cache")
    rebuild.add_argument("datasets", nargs="+")
    rebuild.add_argument("--out-root", default="data/asof")
    rebuild.add_argument("--workers", type=int, default=8)
    rebuild.add_argument("--limit", type=int, default=None)
    rebuild.set_defaults(func=stage_rebuild)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
