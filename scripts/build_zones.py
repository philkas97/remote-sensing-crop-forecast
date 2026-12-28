"""Build the zone dataset: a few winter-wheat fields, read cell by cell.

    uv run python scripts/build_zones.py screen     # -> data/zones/candidates.json
    uv run python scripts/build_zones.py collect    # -> data/zones/<site>.npz
    uv run python scripts/build_zones.py parcels    # -> "parcels" in data/zones/<site>.json

Every dataset in this project so far is *one point per field*, which can only ever
answer how the field does on average. The question this one exists for is the other
one: a field has a sandy corner and a good middle, and a forecast is useful if it
gets the difference between them right — the weak part ripening earlier and steeper —
even when the absolute level is off.

The economics make it possible. A windowed COG read costs one HTTP range request
whatever its size, so reading a whole Feldstück over seven years costs about twice
what a single point costs and returns every cell instead of one. `field.FieldExtractor`
already does exactly that; this script picks the fields and stores the result.

**Screening comes first because most fields are useless for this.** A uniform field
has no within-field signal to get right or wrong, so `screen` measures how much a
candidate actually varies — over previous seasons, never the one that will be
forecast — and `collect` takes the most variable ones. Fields are drawn from the
winter-wheat sample in `data/wheat`, so the Kulturart is already verified.

**A field is read with one year's boundary, and boundaries move.** `collect` takes the
polygon of the latest wheat year and reads every year through it. In another year the
same strip of ground can belong to the neighbour's Schlag, under another crop, and a
cell there describes the neighbour. `parcels` asks INVEKOS for the parcel at the site
in every year — the same tiny-bbox request the site's crop rotation was read with, so
it is cached — and stores each cell's share inside it, so the zoning can keep only
the cells that were this field in every year it uses.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from remote_sensing_crop_forecast.field import FieldExtractor, FieldGrid
from remote_sensing_crop_forecast.models import PointQuery
from remote_sensing_crop_forecast.sampling import SampleSite
from remote_sensing_crop_forecast.sources import InvekosSource
from remote_sensing_crop_forecast.sources.base import SourceError
from remote_sensing_crop_forecast.sources.crop import crop_group
from remote_sensing_crop_forecast.zones import (
    SEASON_MONTHS,
    assign_zones,
    season_peak,
    seasonal_mean,
)

logger = logging.getLogger(__name__)

#: Zones are defined on these years, and the forecast is scored on 2025 and 2026.
#: Keeping the two apart is not a detail: ranking a field's cells by the season being
#: forecast would hand the partition the answer. 2022 is out for the usual reason —
#: it is missing from the `sentinel-2-c1-l2a` catalogue.
ZONING_YEARS = (2020, 2021, 2023, 2024)

#: Seasons a candidate may be screened on, newest first. Never a scored year
#: (2025, 2026), and not 2022, which `sentinel-2-c1-l2a` lacks.
SCREEN_YEARS = (2024, 2023, 2021, 2020)

#: Declared uses whose canopy says nothing about the soil — not worth a screen.
SCREEN_SKIP_GROUPS = frozenset({"fallow", "landscape_element", "permanent_crop"})

#: Years whose parcel at the site `parcels` looks up — the whole span `collect` reads.
PARCEL_YEARS = (2020, 2021, 2022, 2023, 2024, 2025, 2026)

#: Cell size. 10 m is Sentinel-2's own grid and the noisiest possible choice; 20 m
#: averages four pixels per cell, which halves the retrieval noise while still
#: resolving a headland or a sandy strip.
DEFAULT_CELL_SIZE_M = 20.0


def _load_sites(path: Path) -> list[SampleSite]:
    with path.open() as handle:
        return [SampleSite(**json.loads(line)) for line in handle]


def _polygon_for(invekos: InvekosSource, site: SampleSite, year: int) -> dict[str, Any] | None:
    """The declared parcel at the site's coordinate, as GeoJSON.

    Fetched rather than stored: the sample keeps a `parcel_id` but not the geometry,
    and the bbox request that finds it is cached like every other call here.
    """
    from shapely.geometry import Point, shape

    half = 0.004
    bbox = (site.lon - half, site.lat - half, site.lon + half, site.lat + half)
    point = Point(site.lon, site.lat)
    for record, geometry in invekos.list_parcels(bbox, year, limit=100):
        if geometry.covers(point):
            return {"record": record, "geometry": shape(geometry).__geo_interface__}
    return None


def _parcel_at(
    invekos: InvekosSource, lat: float, lon: float, year: int
) -> tuple[dict[str, Any], Any] | None:
    """The declared parcel covering the site point in one year: attributes and boundary.

    Asked with the same 1e-4 degree bbox and page size `sampling.expand_to_sites` used
    when it read the site's crop rotation, so the request is byte-identical to one
    already in the cache and costs nothing while that entry is fresh. A wider bbox
    would be a new request per site and year, for the same answer.
    """
    from shapely.geometry import Point

    query = PointQuery(lat=lat, lon=lon, start=date(year, 6, 1), end=date(year, 6, 2))
    point = Point(lon, lat)
    for record, geometry in invekos.list_parcels(query.bbox(), year, limit=20):
        if geometry.covers(point):
            return record.model_dump(mode="json"), geometry
    return None


def _unanswered(down: list[str], site_id: str, exc: SourceError) -> None:
    """An outage costs one site, not the run; it is named at the end, for a rerun."""
    logger.warning("INVEKOS unavailable for %s: %s", site_id, exc)
    down.append(site_id)


def _report(down: list[str]) -> None:
    if down:
        print(f"without an answer from INVEKOS: {', '.join(down)}; run again")


def _cell_geometries(meta: dict[str, Any]) -> list[Any]:
    """Each stored cell as a shapely geometry: its clipped polygon, else its rectangle.

    The rectangle is rebuilt exactly as `field.FieldExtractor._build_cells` lays the
    grid out — from the field bounds and the row/column counts — because interior
    cells are stored without a polygon to keep the payload small.
    """
    from shapely.geometry import box, shape

    min_lon, min_lat, max_lon, max_lat = meta["bounds"]
    rows, cols = meta["grid"]["rows"], meta["grid"]["cols"]
    lon_step = (max_lon - min_lon) / cols
    lat_step = (max_lat - min_lat) / rows
    geometries = []
    for cell in meta["cells"]:
        if cell.get("polygon"):
            geometries.append(shape({"type": "Polygon", "coordinates": cell["polygon"]}))
        else:
            row, col = cell["row"], cell["col"]
            geometries.append(
                box(
                    min_lon + col * lon_step,
                    max_lat - (row + 1) * lat_step,
                    min_lon + (col + 1) * lon_step,
                    max_lat - row * lat_step,
                )
            )
    return geometries


def parcel_history(
    invekos: InvekosSource,
    meta: dict[str, Any],
    years: tuple[int, ...] = PARCEL_YEARS,
) -> dict[str, Any]:
    """Per year: the parcel at the site, its overlap with the read polygon, cell shares.

    Areas are compared in degrees. Every number here is a ratio of two areas a few
    hundred metres apart, and the degree-to-metre factor cancels in a ratio.
    """
    cells = _cell_geometries(meta)
    reference = int(meta["wheat_years"][-1])
    read = _parcel_at(invekos, meta["lat"], meta["lon"], reference)
    read_geometry = read[1] if read is not None else None

    history: dict[str, Any] = {}
    for year in years:
        found = _parcel_at(invekos, meta["lat"], meta["lon"], year)
        if found is None:
            history[str(year)] = None
            continue
        record, geometry = found
        shares = [
            round(float(cell.intersection(geometry).area / cell.area), 3) if cell.area > 0 else 0.0
            for cell in cells
        ]
        iou = None
        if read_geometry is not None:
            union = read_geometry.union(geometry).area
            iou = round(float(read_geometry.intersection(geometry).area / union), 3)
        history[str(year)] = {
            "snar_code": record.get("snar_code"),
            "crop_name": record.get("crop_name"),
            "parcel_id": record.get("parcel_id"),
            "area_ha": record.get("area_ha"),
            "iou_with_read_polygon": iou,
            "cell_share": shares,
        }
    return history


def _lai_matrix(grid: FieldGrid) -> tuple[np.ndarray, list[date]]:
    """`(n_cells, n_dates)` of LAI, NaN where a cell had no reading."""
    values = np.full((len(grid.cells), len(grid.dates)), np.nan)
    for index, cell in enumerate(grid.cells):
        series = cell.metrics.get("lai")
        if not series:
            continue
        for step, value in enumerate(series):
            if value is not None:
                values[index, step] = value
    return values, grid.dates


def _screen_year(site: SampleSite, forced: int | None) -> int:
    """The season a candidate is screened on: its latest winter cereal, if it had one.

    A winter cereal because the forecast crop is one, and because its canopy pattern
    is what the zones will be asked about. Never 2025 or 2026 — those are scored —
    and never 2022, which the catalogue lacks. Without a cereal year, the latest
    year with a real crop; the season-peak statistic reads that crop in its own
    season, so a maize year is measured in August rather than as bare soil in May.
    """
    if forced is not None:
        return forced
    for year in SCREEN_YEARS:
        if crop_group(site.crop_by_year.get(year)) == "winter_cereal":
            return year
    for year in SCREEN_YEARS:
        code = site.crop_by_year.get(year)
        if code is not None and crop_group(code) not in SCREEN_SKIP_GROUPS:
            return year
    return SCREEN_YEARS[0]


def stage_screen(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fields already read stay chosen, at the head of the list in their old order:
    # re-screening them would spend requests to re-rank fields whose data is on disk,
    # and `collect --fields N` counts them towards N.
    kept: list[dict[str, Any]] = []
    previous = out_dir / "candidates.json"
    if previous.exists():
        kept = [
            record
            for record in json.loads(previous.read_text())
            if (out_dir / f"{record['site_id']}.npz").exists()
        ]
    collected = {record["site_id"] for record in kept}

    sites = _load_sites(Path(args.sites))
    wheat = [
        site
        for site in sites
        if any(code in set(args.snar_codes) for code in site.crop_by_year.values())
        and (site.area_ha or 0) >= args.min_area
    ]
    wheat.sort(key=lambda s: -(s.area_ha or 0))
    wheat = [site for site in wheat[: args.limit] if site.site_id not in collected]
    print(
        f"{len(wheat)} neue Kandidaten ab {args.min_area} ha, {len(kept)} schon gelesen",
        flush=True,
    )

    extractor = FieldExtractor()
    invekos = InvekosSource()
    results: list[dict[str, Any]] = []
    down: list[str] = []

    for index, site in enumerate(wheat, start=1):
        wheat_years = sorted(y for y, c in site.crop_by_year.items() if c in set(args.snar_codes))
        try:
            parcel = _polygon_for(invekos, site, wheat_years[-1])
        except SourceError as exc:
            _unanswered(down, site.site_id, exc)
            continue
        if parcel is None:
            logger.warning("no parcel polygon at %s", site.site_id)
            continue
        year = _screen_year(site, args.screen_year)
        try:
            # One season only, and a previous one: this is a screen, and it must not
            # look at the year the test will be scored on. March to September, so the
            # season-peak statistic can find whichever crop stood that year.
            grid = extractor.extract(
                parcel["geometry"],
                date(year, SEASON_MONTHS[0], 1),
                date(year, SEASON_MONTHS[1], 30),
                cell_size_m=args.cell_size,
                metrics=["lai"],
            )
        except Exception as exc:  # a polygon that is too big or a source hiccup
            logger.warning("screen failed at %s: %s: %s", site.site_id, type(exc).__name__, exc)
            continue

        values, dates = _lai_matrix(grid)
        # Measured cells only: an edge cell is a copy of its interior neighbour, and
        # counting it twice narrows the very distribution the contrast is read from.
        measured = np.array([not cell.extrapolated for cell in grid.cells], dtype=bool)
        level, window = season_peak(values, dates, year, cells=measured)
        finite = level[np.isfinite(level)]
        if window is None or finite.size < args.min_cells:
            continue

        record = {
            "site_id": site.site_id,
            "lat": site.lat,
            "lon": site.lon,
            "bundesland": site.bundesland,
            "area_ha": site.area_ha,
            "wheat_years": wheat_years,
            "n_cells": int(finite.size),
            "usable_scenes": grid.usable_scene_count,
            "screen_year": year,
            "screen_crop": site.crop_by_year.get(year),
            "screen_method": "season-peak",
            # The gap between the weak and the strong tenth of the field, in LAI.
            # Percentiles rather than min/max: one bad pixel is not a zone.
            "contrast": round(float(np.percentile(finite, 90) - np.percentile(finite, 10)), 4),
            "level_median": round(float(np.median(finite)), 4),
        }
        results.append(record)
        print(
            f"[{index}/{len(wheat)}] {site.site_id} {site.bundesland[:12]:12s} "
            f"{year} {record['screen_crop']}: {record['n_cells']:4d} Zellen, "
            f"Kontrast {record['contrast']:.2f} LAI",
            flush=True,
        )

    results.sort(key=lambda r: -r["contrast"])
    path = out_dir / "candidates.json"
    path.write_text(json.dumps(kept + results, indent=1))
    best = f", bester neuer Kontrast {results[0]['contrast']:.2f}" if results else ""
    print(f"\nwrote {path} — {len(kept)} gelesen + {len(results)} neu{best}")
    _report(down)


def stage_collect(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    candidates = json.loads((out_dir / "candidates.json").read_text())
    chosen = candidates[: args.fields]
    print(f"{len(chosen)} Felder, voller Zeitraum {args.start} .. {args.end}", flush=True)

    sites = {site.site_id: site for site in _load_sites(Path(args.sites))}
    extractor = FieldExtractor()
    invekos = InvekosSource()
    down: list[str] = []

    for index, record in enumerate(chosen, start=1):
        site = sites[record["site_id"]]
        target = out_dir / f"{site.site_id}.npz"
        if target.exists() and not args.force:
            print(f"[{index}/{len(chosen)}] {site.site_id} schon da", flush=True)
            continue
        try:
            parcel = _polygon_for(invekos, site, int(record["wheat_years"][-1]))
        except SourceError as exc:
            _unanswered(down, site.site_id, exc)
            continue
        if parcel is None:
            continue

        grid = extractor.extract(
            parcel["geometry"],
            date.fromisoformat(args.start),
            date.fromisoformat(args.end),
            cell_size_m=args.cell_size,
            metrics=["lai"],
        )
        values, dates = _lai_matrix(grid)
        level = seasonal_mean(values, dates, tuple(args.zoning_years))
        zones = assign_zones(level, args.n_zones)

        np.savez_compressed(
            target,
            lai=values.astype(np.float32),
            dates=np.array([d.toordinal() for d in dates], dtype=np.int32),
            level=level.astype(np.float32),
            zones=zones.astype(np.int8),
            rows=np.array([c.row for c in grid.cells], dtype=np.int16),
            cols=np.array([c.col for c in grid.cells], dtype=np.int16),
            coverage=np.array([c.coverage for c in grid.cells], dtype=np.float32),
            extrapolated=np.array([c.extrapolated for c in grid.cells], dtype=bool),
        )
        meta = {
            "site_id": site.site_id,
            "lat": site.lat,
            "lon": site.lon,
            "bundesland": site.bundesland,
            "area_ha": site.area_ha,
            "wheat_years": record["wheat_years"],
            "crop_by_year": site.crop_by_year,
            "bounds": list(grid.bounds),
            "grid": {"rows": grid.rows, "cols": grid.cols, "cell_size_m": args.cell_size},
            "edge_buffer_m": grid.edge_buffer_m,
            "n_cells": len(grid.cells),
            "n_dates": len(dates),
            "scenes": grid.scene_count,
            "usable_scenes": grid.usable_scene_count,
            "zoning_years": list(args.zoning_years),
            "n_zones": args.n_zones,
            "zone_counts": {int(z): int((zones == z).sum()) for z in sorted(set(zones.tolist()))},
            "cells": [
                {"row": c.row, "col": c.col, "polygon": c.polygon or None} for c in grid.cells
            ],
        }
        try:
            meta["parcels"] = parcel_history(invekos, meta)
        except SourceError as exc:  # the field is read; `parcels` adds the history later
            _unanswered(down, site.site_id, exc)
        (out_dir / f"{site.site_id}.json").write_text(json.dumps(meta))
        print(
            f"[{index}/{len(chosen)}] {site.site_id} {site.bundesland[:12]:12s} "
            f"{len(grid.cells)} Zellen, {len(dates)} Termine, "
            f"{grid.usable_scene_count}/{grid.scene_count} Szenen",
            flush=True,
        )

    print(f"wrote {out_dir}")
    _report(down)


def stage_parcels(args: argparse.Namespace) -> None:
    """Add the per-year parcel history to every collected field that lacks it."""
    out_dir = Path(args.out_dir)
    invekos = InvekosSource()
    down: list[str] = []
    for meta_path in sorted(out_dir.glob("*.json")):
        if meta_path.name == "candidates.json":
            continue
        meta = json.loads(meta_path.read_text())
        if "parcels" in meta and not args.force:
            continue
        try:
            meta["parcels"] = parcel_history(invekos, meta, tuple(args.years))
        except SourceError as exc:
            _unanswered(down, meta["site_id"], exc)
            continue
        meta_path.write_text(json.dumps(meta))

        measured = [not c for c in np.load(out_dir / f"{meta['site_id']}.npz")["extrapolated"]]
        summary = []
        for year, entry in meta["parcels"].items():
            if entry is None:
                summary.append(f"{year}:-")
                continue
            inside = [
                share >= 0.75
                for share, keep in zip(entry["cell_share"], measured, strict=True)
                if keep
            ]
            summary.append(
                f"{year}:{entry['snar_code']} IoU {entry['iou_with_read_polygon']} "
                f"in {100 * sum(inside) / max(1, len(inside)):.0f}%"
            )
        print(f"{meta['site_id']} " + " | ".join(summary), flush=True)
    _report(down)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="data/zones")
    parser.add_argument("--sites", default="data/wheat/sites.jsonl")
    parser.add_argument("--snar-codes", nargs="+", default=["138"])
    parser.add_argument("--cell-size", type=float, default=DEFAULT_CELL_SIZE_M)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="stage", required=True)

    screen = sub.add_parser("screen", help="rank candidate fields by within-field contrast")
    screen.add_argument("--min-area", type=float, default=8.0)
    screen.add_argument("--limit", type=int, default=20, help="Candidates to screen, largest first")
    screen.add_argument("--min-cells", type=int, default=60)
    screen.add_argument(
        "--screen-year",
        type=int,
        default=None,
        help="Force the season the screen measures (default: each site's latest winter "
        "cereal before 2025, else its latest crop). Never 2025 or 2026 — those are scored",
    )
    screen.set_defaults(func=stage_screen)

    collect = sub.add_parser("collect", help="read the chosen fields over the whole span")
    collect.add_argument("--fields", type=int, default=6)
    collect.add_argument("--start", default="2019-08-01")
    collect.add_argument("--end", default="2026-08-31")
    collect.add_argument("--n-zones", type=int, default=5)
    collect.add_argument("--zoning-years", type=int, nargs="+", default=list(ZONING_YEARS))
    collect.add_argument("--force", action="store_true")
    collect.set_defaults(func=stage_collect)

    parcels = sub.add_parser("parcels", help="per-year parcel boundary at each collected field")
    parcels.add_argument("--years", type=int, nargs="+", default=list(PARCEL_YEARS))
    parcels.add_argument("--force", action="store_true")
    parcels.set_defaults(func=stage_parcels)

    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    args.func(args)


if __name__ == "__main__":
    main()
