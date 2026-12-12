"""Read every site's parcels whole at 10 m, every season (ADR-0013, ticket P1/P2).

    uv run python scripts/build_pixels.py --sites data/sites data/wheat --limit 5

For each collected site (one with a point series under `<dir>/series/`): the INVEKOS
parcel covering the site point in every season 2019-2026, then one 10 m read over the
union of those parcels from August 2018 to the end of November 2026, LAI only. The
result is `data/pixels/<dir name>/<site_id>.npz` (`pixels.PixelField`). Sites already
stored are skipped, so the run resumes where it stopped. Failures go to
`errors.jsonl` with their reason, and the run goes on.

The user's PC is not to be loaded on weekdays 07:30-18:00: the script waits through
those hours between sites unless `--anytime` is given.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from remote_sensing_crop_forecast.config import Settings
from remote_sensing_crop_forecast.field import DEFAULT_EDGE_BUFFER_M, FieldExtractor
from remote_sensing_crop_forecast.models import PointQuery
from remote_sensing_crop_forecast.pixels import SeasonParcel, pixel_field_from_grid
from remote_sensing_crop_forecast.sampling import SampleSite
from remote_sensing_crop_forecast.sources import InvekosSource
from remote_sensing_crop_forecast.sources.mirror import PlanetaryMirror

logger = logging.getLogger(__name__)

SEASONS = tuple(range(2019, 2027))
#: Where 2022 is read from, as `build_sites.py --fill-2022` does for the point series.
FILL_COLLECTION = "sentinel-2-l2a"
#: Total time one tile read may take (`Settings.s2_read_timeout_s`).
FIELD_READ_TIMEOUT_S = 300
READ_START = date(2018, 8, 1)
READ_END = date(2026, 11, 30)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sites", nargs="+", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, default=Path("data/pixels"))
    parser.add_argument("--limit", type=int, default=None, help="at most this many new sites")
    parser.add_argument("--anytime", action="store_true", help="also run in work hours")
    parser.add_argument(
        "--no-fill-2022",
        action="store_true",
        help=f"do not fill 2022 from {FILL_COLLECTION} (the point series did, with --fill-2022)",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="read every scene from Collection 1 on AWS, none from the European mirror",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    # Whole tiles from us-west-2 need minutes, not the point path's 30 s: cut off, a tile
    # is retried from scratch and finally lost (P1c).
    settings = Settings(
        s2_fill_collection=None if args.no_fill_2022 else FILL_COLLECTION,
        s2_read_timeout_s=FIELD_READ_TIMEOUT_S,
    )
    # Identical products from the Planetary Computer: ~2 MB/s from West Europe against
    # ~12 kB/s per connection from us-west-2 (`sources.mirror`).
    extractor = FieldExtractor(settings, mirror=None if args.no_mirror else PlanetaryMirror())
    invekos = InvekosSource()
    done = 0
    for site_dir in args.sites:
        out_dir = args.out_root / site_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        sites = _collected_sites(site_dir)
        print(f"{site_dir}: {len(sites)} collected sites -> {out_dir}", flush=True)
        for index, site in enumerate(sites, start=1):
            if args.limit is not None and done >= args.limit:
                return
            target = out_dir / f"{site.site_id}.npz"
            if target.exists():
                continue
            if not args.anytime:
                _wait_outside_work_hours()
            started = time.monotonic()
            try:
                parcels = _season_parcels(invekos, site)
                if not any(parcels.values()):
                    raise ValueError("no parcel at the site point in any season")
                grid = extractor.extract(
                    _union(parcels),
                    READ_START,
                    READ_END,
                    cell_size_m=10.0,
                    metrics=["lai"],
                    edge_buffer_m=DEFAULT_EDGE_BUFFER_M,
                )
                field = pixel_field_from_grid(
                    site.site_id, site.lat, site.lon, grid, parcels, DEFAULT_EDGE_BUFFER_M
                )
                path = field.save(out_dir)
            except Exception as exc:  # one bad site must not end a week-long run
                _log_error(out_dir, site, exc)
                print(f"[{index}/{len(sites)}] {site.site_id} FAILED: {exc}", flush=True)
                continue
            done += 1
            seasons = sum(1 for mask in field.interior.values() if mask.any())
            print(
                f"[{index}/{len(sites)}] {site.site_id} {len(field.rows)} pixels, "
                f"{len(field.dates)} dates, {seasons} seasons, "
                f"{path.stat().st_size / 1e6:.2f} MB, {time.monotonic() - started:.0f} s",
                flush=True,
            )


def _collected_sites(site_dir: Path) -> list[SampleSite]:
    series = site_dir / "series"
    with (site_dir / "sites.jsonl").open() as handle:
        sites = [SampleSite(**json.loads(line)) for line in handle]
    return [site for site in sites if (series / f"{site.site_id}.csv.gz").exists()]


def _season_parcels(invekos: InvekosSource, site: SampleSite) -> dict[int, SeasonParcel | None]:
    """The parcel covering the site point in every season.

    Asked with the same small bbox `sampling.expand_to_sites` used for the crop
    rotation, so most of these requests are already in the cache.
    """
    from shapely.geometry import Point

    point = Point(site.lon, site.lat)
    parcels: dict[int, SeasonParcel | None] = {}
    for year in SEASONS:
        query = PointQuery(lat=site.lat, lon=site.lon, start=date(year, 6, 1), end=date(year, 6, 2))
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


def _union(parcels: dict[int, SeasonParcel | None]) -> dict[str, Any]:
    from shapely.geometry import shape
    from shapely.ops import unary_union

    union = unary_union([shape(p.geometry) for p in parcels.values() if p is not None])
    return dict(union.__geo_interface__)


def _wait_outside_work_hours() -> None:
    """Sleep through weekday working hours (Mon-Fri 07:30-18:00)."""
    while True:
        now = datetime.now()
        start = now.replace(hour=7, minute=30, second=0, microsecond=0)
        end = now.replace(hour=18, minute=0, second=0, microsecond=0)
        if now.weekday() >= 5 or not (start <= now < end):
            return
        print(f"{now:%a %H:%M}: work hours, waiting until 18:00", flush=True)
        time.sleep(min((end - now).total_seconds(), timedelta(minutes=30).total_seconds()))


def _log_error(out_dir: Path, site: SampleSite, exc: Exception) -> None:
    with (out_dir / "errors.jsonl").open("a") as handle:
        record = {
            "site_id": site.site_id,
            "error": f"{type(exc).__name__}: {exc}",
            "at": datetime.now().isoformat(timespec="seconds"),
        }
        handle.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
