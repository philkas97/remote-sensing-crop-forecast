"""Build the nationwide training dataset: draw points, then fetch their seasons.

Two stages, deliberately separate, because they fail differently. Drawing points is
minutes of INVEKOS requests and is cheap to repeat; fetching seasons is hours of
Sentinel-2 COG reads and must be resumable.

    uv run python scripts/build_dataset.py sample      # -> data/dataset/points.jsonl
    uv run python scripts/build_dataset.py collect     # -> data/dataset/series/*.csv.gz
    uv run python scripts/build_dataset.py combine     # -> data/dataset/series_all.csv.gz

The sample has two strata, because the dataset answers two questions:

* `history` — main crops over many years, spread over the country. This is the
  population for developing a productivity metric and for forecasting it.
* `drought` — one year (2026 by default), balanced across all NUTS-3 regions and
  including grassland. Balanced per region rather than per crop, because the
  question is which region was hit hardest, and an unbalanced sample answers it with
  wherever we happened to draw most points.

Cost, measured on this dataset's shape: `sample` is 20-30 minutes and `collect` is
about two minutes per point-season, so a 500-point dataset is an overnight run. Let
it resume rather than restarting it. Every request goes through the on-disk cache, so
an interrupted run picks up nearly where it stopped and a second run over the same
points is almost free — at the price of disk: an INVEKOS bbox response is ~600 kB of
polygon, and a full draw caches on the order of a gigabyte under `data/cache`.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from remote_sensing_crop_forecast.collect import PointCollector
from remote_sensing_crop_forecast.config import Settings
from remote_sensing_crop_forecast.forecast.crop_cycle import cycle_bounds, season_bounds
from remote_sensing_crop_forecast.forecast.dataset import build_feature_frame
from remote_sensing_crop_forecast.forecast.features import FeatureSpec
from remote_sensing_crop_forecast.models import PointBundle, PointQuery
from remote_sensing_crop_forecast.sampling import (
    DROUGHT_CROP_GROUPS,
    MAIN_CROP_GROUPS,
    ParcelSampler,
    SamplePoint,
    SamplingReport,
    draw_regional_sample,
    draw_sample,
)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
logging.getLogger("remote_sensing_crop_forecast.sampling").setLevel(logging.INFO)
logger = logging.getLogger("build_dataset")

ATTRIBUTION = """This dataset is derived from free public sources. Any output built on it must
carry these attributions:

- Contains modified Copernicus Sentinel data (Sentinel-2 L2A, Collection 1)
- Crop type and parcel geometry: Agrarmarkt Austria (AMA) INVEKOS, CC BY 4.0
- Weather: GeoSphere Austria DataHub (SPARTACUS/INCA) and Open-Meteo
- Soil: BFW eBOD / bodenkarte.at (CC BY 3.0) and ISRIC SoilGrids
- Region boundaries: Eurostat GISCO NUTS 2024
"""


# ---------------------------------------------------------------------------- sample


def stage_sample(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    groups = tuple(args.crop_groups)
    drought_groups = tuple(args.drought_crop_groups)

    # A short timeout on purpose. The INVEKOS service usually answers a bbox in well
    # under a second but occasionally stalls for a minute; for sampling that request
    # is worthless, because another random bbox does just as well. Collection cannot
    # make that trade — there a stalled scene is the scene we need — so this setting
    # is local to this stage.
    settings = Settings(http_timeout=args.http_timeout, http_retries=2)

    with ParcelSampler(
        settings,
        seed=args.seed,
        min_area_ha=args.min_area_ha,
        min_edge_m=args.min_edge_m,
    ) as sampler:
        regions = sampler.regions
        print(f"{len(regions)} NUTS-3 regions, {len(args.years)} years, {len(groups)} crop groups")

        report = SamplingReport()
        points, report = draw_sample(
            sampler,
            years=list(args.years),
            groups=groups,
            per_group_year=args.per_crop_year,
            stratum="history",
            regions=regions,
            report=report,
        )
        print(f"history stratum: {len(points)} points")

        drought_points: list[SamplePoint] = []
        if args.drought_per_region > 0:
            drought_points, report = draw_regional_sample(
                sampler,
                year=args.drought_year,
                groups=drought_groups,
                per_region=args.drought_per_region,
                stratum="drought",
                regions=regions,
                report=report,
            )
            print(f"drought stratum ({args.drought_year}): {len(drought_points)} points")

    all_points = points + drought_points
    # A point can be drawn twice for two strata; the series only needs fetching once.
    unique: dict[str, SamplePoint] = {}
    for point in all_points:
        unique.setdefault(point.point_id, point)

    points_path = out_dir / "points.jsonl"
    with points_path.open("w") as handle:
        for point in unique.values():
            handle.write(json.dumps(point.model_dump(), ensure_ascii=False) + "\n")

    shortfalls = report.shortfalls()
    report_path = out_dir / "sampling_report.json"
    with report_path.open("w") as handle:
        json.dump(
            {
                "requested": {"|".join(k): v for k, v in report.requested.items()},
                "drawn": {"|".join(k): v for k, v in report.drawn.items()},
                "shortfalls": [
                    {"stratum": "|".join(k), "wanted": w, "got": g} for k, w, g in shortfalls
                ],
            },
            handle,
            indent=2,
        )
    (out_dir / "ATTRIBUTION.txt").write_text(ATTRIBUTION)

    print(f"wrote {len(unique)} unique points to {points_path}")
    if shortfalls:
        # Printed, not swallowed: an unfilled stratum changes what the dataset can
        # support, and finding that out during analysis is finding out too late.
        print(f"{len(shortfalls)} strata under quota (see {report_path}):")
        for key, wanted, got in shortfalls[:20]:
            print(f"  {'|'.join(key):<40} {got}/{wanted}")
        if len(shortfalls) > 20:
            print(f"  ... and {len(shortfalls) - 20} more")


# --------------------------------------------------------------------------- collect


@dataclass
class CollectResult:
    point: SamplePoint
    row: dict[str, Any]
    steps: int


def stage_collect(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    series_dir = out_dir / "series"
    series_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.csv"

    points = list(_read_points(out_dir / "points.jsonl"))
    if args.stratum:
        points = [p for p in points if p.stratum == args.stratum]
    done = _completed_ids(manifest_path)
    # `not in done` covers both cases now: never collected, and collected but
    # incomplete (see REQUIRED_SOURCES). The file check stays for the third case —
    # a manifest row written for a season that produced no frame at all.
    todo = [p for p in points if p.point_id not in done or not _series_path(series_dir, p).exists()]
    incomplete = sum(
        1 for p in points if p.point_id not in done and _series_path(series_dir, p).exists()
    )
    if incomplete:
        print(f"{incomplete} previously collected series are incomplete and will be refetched")
    # Fetch in a shuffled but deterministic order. points.jsonl is grouped by year
    # and then by crop group, so collecting it in file order means an interrupted
    # run — and a run measured in days is interrupted sooner or later — leaves one
    # crop of one year, which no train/val/test split can use. Shuffled, every
    # prefix is a representative sample over crops, years and regions, so stopping
    # early costs coverage rather than usefulness. The seed keeps a resumed run in
    # the same order as the one it continues, and --limit then draws a
    # representative trial set instead of the first crop group in the file.
    random.Random(args.shuffle_seed).shuffle(todo)
    if args.limit:
        todo = todo[: args.limit]

    print(f"{len(points)} points, {len(done)} already collected, {len(todo)} to fetch")
    if not todo:
        return

    spec = FeatureSpec(freq=args.freq)
    local = threading.local()
    started = time.time()
    lock = threading.Lock()
    written = 0

    def collector() -> PointCollector:
        existing = getattr(local, "collector", None)
        if existing is None:
            existing = PointCollector()
            local.collector = existing
        return existing

    def work(point: SamplePoint) -> CollectResult | None:
        try:
            return _collect_point(collector(), point, spec, args, series_dir)
        except Exception as exc:  # one bad point must not end an eight-hour run
            logger.warning("point %s failed: %s: %s", point.point_id, type(exc).__name__, exc)
            return None

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, result in enumerate(pool.map(work, todo), start=1):
            if result is None:
                continue
            with lock:
                _append_manifest(manifest_path, result.row)
                written += 1
            elapsed = (time.time() - started) / 60
            rate = elapsed / index
            print(
                f"[{index}/{len(todo)}] {result.point.point_id} {result.point.year} "
                f"{result.point.crop_group:<16} {result.point.nuts3_name[:22]:<22} "
                f"{result.row['usable_observations']:>3} usable, {result.steps:>3} steps "
                f"({elapsed:.1f} min, ~{rate * (len(todo) - index):.0f} min left)",
                flush=True,
            )

    print(f"wrote {written} series to {series_dir}, manifest {manifest_path}")


def _collect_point(
    collector: PointCollector,
    point: SamplePoint,
    spec: FeatureSpec,
    args: argparse.Namespace,
    series_dir: Path,
) -> CollectResult:
    if args.cycle:
        # The crop's own cycle, not a shared calendar: a winter cereal declared for
        # 2024 was sown in autumn 2023, and every window built from a March start
        # threw that establishment away. See forecast/crop_cycle.py.
        start, end = cycle_bounds(point.year, point.crop_group, point.snar_code)
    else:
        start, end = _season_bounds(point.year, args.start_month, args.end_month)
    query = PointQuery(lat=point.lat, lon=point.lon, start=start, end=end)
    bundle = collector.collect(query, bands=args.bands, include_radar=args.radar)

    frame = build_feature_frame(bundle, spec)
    steps = 0
    if not frame.empty:
        frame = frame.copy()
        frame.insert(0, "point_id", point.point_id)
        frame.to_csv(_series_path(series_dir, point), index_label="date")
        steps = len(frame)

    return CollectResult(
        point=point, row=_manifest_row(point, bundle, frame, start, end), steps=steps
    )


def _manifest_row(
    point: SamplePoint,
    bundle: PointBundle,
    frame: pd.DataFrame,
    start: date,
    end: date,
) -> dict[str, Any]:
    usable = bundle.usable_observations
    row: dict[str, Any] = point.model_dump()
    row.update(
        {
            "season_start": start.isoformat(),
            "season_end": end.isoformat(),
            "scenes": len(bundle.observations),
            "usable_observations": len(usable),
            "first_usable": usable[0].datetime.date().isoformat() if usable else None,
            "last_usable": usable[-1].datetime.date().isoformat() if usable else None,
            "grid_steps": len(frame),
            "observed_fraction": (
                round(float(frame["observed"].mean()), 3)
                if not frame.empty and "observed" in frame
                else None
            ),
            "errors": ";".join(f"{k}:{v[:60]}" for k, v in bundle.errors.items()) or None,
        }
    )

    # Crop identity re-checked against the parcel that actually contains the drawn
    # point: the sample was drawn from a bbox query, and a point placed inside a
    # polygon should land in the same Schlag. When it does not, the row says so
    # rather than the dataset quietly carrying a wrong label.
    declared = next((c for c in bundle.crops if c.year == point.year), None)
    row["snar_code_confirmed"] = declared.snar_code if declared else None
    row["crop_confirmed"] = bool(declared and declared.snar_code == point.snar_code)

    # Soil is static over a season, so it belongs in the manifest, not in every row
    # of the series. Both providers are flattened with a source prefix because
    # `ackerwert` (eBOD, an ordinal class) and `clay_0_30cm` (SoilGrids, g/kg) must
    # never be confused for one another.
    for profile in bundle.soil:
        for name, value in profile.site.items():
            row[f"{profile.source}_{name}"] = value

    return row


def _season_bounds(year: int, start_month: int, end_month: int) -> tuple[date, date]:
    """Delegates, so what is collected here and what the backtest later asks for are
    the same dates — see forecast.dataset.season_bounds on why that matters."""
    return season_bounds(year, (start_month, end_month))


def _series_path(series_dir: Path, point: SamplePoint) -> Path:
    return series_dir / f"{point.point_id}.csv.gz"


def _read_points(path: Path) -> Iterator[SamplePoint]:
    if not path.exists():
        sys.exit(f"no points file at {path} — run the `sample` stage first")
    with path.open() as handle:
        for line in handle:
            if line.strip():
                yield SamplePoint.model_validate_json(line)


#: Sources whose failure makes a series incomplete rather than merely thinner.
#: A point that came back without these is *not* collected, however many Sentinel-2
#: scenes it carries: `open_meteo` alone supplies soil moisture, ET0, VPD and the
#: shortwave radiation the productivity metric integrates against, and `geosphere`
#: the daily temperatures GDD is built from. Learned the hard way — Open-Meteo's
#: daily quota ran out mid-run and 143 series were written with 51 columns instead
#: of 63, which a resume then skipped because the file existed. A missing scene is
#: visible in `observed`; a missing covariate column is not.
REQUIRED_SOURCES = ("open_meteo", "geosphere", "sentinel2")


def _completed_ids(manifest_path: Path, required: Sequence[str] = REQUIRED_SOURCES) -> set[str]:
    """Point ids that need no refetch — collected *and* complete.

    A row whose `errors` name a required source is deliberately excluded, so the
    next run collects it again instead of trusting a series that is silently short
    a dozen columns.
    """
    if not manifest_path.exists():
        return set()
    done: set[str] = set()
    with manifest_path.open() as handle:
        for row in csv.DictReader(handle):
            errors = row.get("errors") or ""
            if any(source in errors for source in required):
                continue
            done.add(row["point_id"])
    return done


def _append_manifest(path: Path, row: dict[str, Any]) -> None:
    """Append one row, widening the header if this row carries new columns.

    Soil properties differ between points (eBOD covers agricultural land only), so
    the column set is not known until the last point is fetched. Rewriting the file
    on a widening keeps it a valid CSV without buffering an eight-hour run in memory.
    """
    if not path.exists():
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        return

    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        existing = list(reader)
        fieldnames = list(reader.fieldnames or [])

    new_fields = [name for name in row if name not in fieldnames]
    if not new_fields:
        with path.open("a", newline="") as handle:
            csv.DictWriter(handle, fieldnames=fieldnames).writerow(row)
        return

    fieldnames += new_fields
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(existing)
        writer.writerow(row)


# --------------------------------------------------------------------------- combine


def stage_combine(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    series_dir = out_dir / "series"
    files = sorted(series_dir.glob("*.csv.gz"))
    if not files:
        sys.exit(f"no series in {series_dir}")

    frames = [pd.read_csv(path, parse_dates=["date"]) for path in files]
    combined = pd.concat(frames, ignore_index=True)

    manifest_path = out_dir / "manifest.csv"
    if manifest_path.exists():
        manifest = pd.read_csv(manifest_path)
        keep = [
            c
            for c in (
                "point_id",
                "year",
                "stratum",
                "crop_group",
                "snar_code",
                "crop_name",
                "nuts3",
                "nuts3_name",
                "nuts2",
                "bundesland",
                "lat",
                "lon",
            )
            if c in manifest.columns
        ]
        combined = combined.merge(manifest[keep], on="point_id", how="left")

    out_path = out_dir / "series_all.csv.gz"
    combined.to_csv(out_path, index=False)
    print(f"{len(files)} series, {len(combined)} rows -> {out_path}")


# ------------------------------------------------------------------------------ cli


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out-dir", default="data/dataset")
    sub = parser.add_subparsers(dest="stage", required=True)

    sample = sub.add_parser("sample", help="draw the points")
    sample.add_argument("--years", type=int, nargs="+", default=list(range(2018, 2026)))
    sample.add_argument("--crop-groups", nargs="+", default=list(MAIN_CROP_GROUPS))
    sample.add_argument("--per-crop-year", type=int, default=8)
    sample.add_argument("--drought-year", type=int, default=2026)
    sample.add_argument("--drought-per-region", type=int, default=6)
    sample.add_argument("--drought-crop-groups", nargs="+", default=list(DROUGHT_CROP_GROUPS))
    sample.add_argument("--min-area-ha", type=float, default=3.0)
    sample.add_argument("--min-edge-m", type=float, default=30.0)
    sample.add_argument("--seed", type=int, default=42)
    sample.add_argument(
        "--http-timeout",
        type=float,
        default=15.0,
        help="Seconds before a bbox request is abandoned for another random one.",
    )
    sample.set_defaults(func=stage_sample)

    collect = sub.add_parser("collect", help="fetch every point's season")
    collect.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Points in parallel. Each already opens ~8 connections "
        "to the Sentinel-2 store, so raising this throttles fast.",
    )
    collect.add_argument(
        "--limit", type=int, default=None, help="Stop after N points (trial runs)."
    )
    collect.add_argument(
        "--shuffle-seed",
        type=int,
        default=42,
        help="Seed for the fetch order. The order is shuffled so an interrupted run "
        "leaves a representative sample rather than whatever sorts first",
    )
    collect.add_argument("--stratum", default=None, choices=["history", "drought"])
    collect.add_argument(
        "--cycle",
        action="store_true",
        help="Fetch each point's crop cycle instead of the shared calendar season — "
        "autumn-sown groups then reach back into the previous year. Ignores "
        "--start-month/--end-month",
    )
    collect.add_argument(
        "--radar",
        action="store_true",
        help="Also fetch Sentinel-1 backscatter. Radar is weather-independent, so it "
        "fills the stretches where the optical series has nothing — measured at one "
        "point, 41 of 44 grid steps against 30",
    )
    collect.add_argument("--start-month", type=int, default=3)
    collect.add_argument("--end-month", type=int, default=10)
    collect.add_argument("--freq", default="5D", help="Resampling grid of the output series.")
    collect.add_argument(
        "--bands",
        nargs="+",
        default=None,
        help="Restrict the Sentinel-2 bands read. Default reads all 12; "
        "LAI/FAPAR need B03 B04 B05 B06 B07 B8A B11 B12.",
    )
    collect.set_defaults(func=stage_collect)

    combine = sub.add_parser("combine", help="one long table over every series")
    combine.set_defaults(func=stage_combine)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
