"""Drought 2026 against each point's own history — forcing and impact, per region.

Two quantities, deliberately separate, because they answer different questions and
only the pair of them is an answer:

* **Forcing** — the climatic water balance, precipitation minus reference
  evapotranspiration, over a fixed calendar window. How dry the weather was.
* **Impact** — the canopy's response: NDMI (canopy water content, where drought
  stress appears first) and NDVI over the same window. What the crop did about it.

A region can have a severe forcing and a mild impact — deep soil, a high water
holding capacity, a crop that finished before the dry spell — and that difference is
the interesting part. Ranking regions by rainfall alone answers a meteorological
question, not an agricultural one.

Both are standardised per point against that point's own earlier years. A point in
the Waldviertel is drier than one in the Marchfeld every single year; subtracting the
point's own mean removes the site and leaves the event. This is the same reason the
yield work compares within a region rather than across regions — see
docs/research/yield-target.md.

    uv run python scripts/drought_index.py weather      # ~15 min, 1 request/point
    uv run python scripts/drought_index.py vegetation   # hours, Sentinel-2
    uv run python scripts/drought_index.py report       # ranking + HTML

Cost note for the satellite stage: it reads three bands and one observation per date.
Both matter. Sentinel-2 tiles overlap, and on a UTM zone boundary the same
acquisition arrives four times; twelve bands over every duplicate is a 40x more
expensive way to get the same series (measured: 490 s versus 10 s per point-season).
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.config import Settings
from remote_sensing_crop_forecast.drought import hargreaves_et0
from remote_sensing_crop_forecast.indices import ndmi, ndvi
from remote_sensing_crop_forecast.models import PointQuery
from remote_sensing_crop_forecast.sampling import SamplePoint
from remote_sensing_crop_forecast.sources import GeoSphereSource, Sentinel2Source

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
logger = logging.getLogger("drought_index")

#: The three bands NDVI and NDMI need. SCL is read regardless of this list, so the
#: cloud mask is unaffected — see `Sentinel2Source.observation_from_item`.
DROUGHT_BANDS = ["B04", "B08", "B11"]

#: 2022 is missing from `sentinel-2-c1-l2a`: verified at a Marchfeld point, the
#: Collection-1 archive holds 1 scene for the year where `sentinel-2-l2a` holds 73.
#: Including it would put an empty year into every baseline.
SKIP_YEARS = (2022,)


@dataclass(frozen=True)
class Window:
    """A fixed calendar window, identical in every year.

    Fixed, not phenological: a window that moves with the season measures the window
    as much as the weather. It also has to end before today, since 2026 is not over.
    """

    start_month: int
    start_day: int
    end_month: int
    end_day: int

    @classmethod
    def parse(cls, text: str) -> Window:
        start, end = text.split(":")
        return cls(*(int(p) for p in start.split("-")), *(int(p) for p in end.split("-")))

    def bounds(self, year: int) -> tuple[date, date]:
        return (
            date(year, self.start_month, self.start_day),
            date(year, self.end_month, self.end_day),
        )

    def slice(self, frame: pd.DataFrame, year: int) -> pd.DataFrame:
        first, last = self.bounds(year)
        return frame.loc[first.isoformat() : last.isoformat()]


# ------------------------------------------------------------------ weather stage


def stage_weather(args: argparse.Namespace) -> None:
    """One GeoSphere request per point covers every year at once."""
    points = _read_points(Path(args.points), args)
    window = Window.parse(args.window)
    rows = _run(points, args, lambda point, local: _weather_rows(point, local, args, window))
    frame = _standardise(
        pd.DataFrame(rows), args.target_year, ("water_balance_mm", "precipitation_mm", "et0_mm")
    )
    _write(frame, Path(args.out_dir) / "drought_weather.csv")


def _weather_rows(
    point: SamplePoint, local: threading.local, args: argparse.Namespace, window: Window
) -> list[dict[str, Any]]:
    source = getattr(local, "geosphere", None)
    if source is None:
        source = GeoSphereSource(Settings(http_retries=6))
        local.geosphere = source

    query = PointQuery(
        lat=point.lat,
        lon=point.lon,
        start=date(args.baseline_from, 1, 1),
        end=date(args.target_year, window.end_month, window.end_day),
    )
    series = source.fetch_daily(query)
    daily = pd.DataFrame(series.variables, index=pd.DatetimeIndex(series.timestamps))
    if daily.empty:
        return []
    daily.index = daily.index.tz_localize(None)

    # ET0 is estimated here rather than fetched: SPARTACUS carries no
    # evapotranspiration, and Open-Meteo's archive rate-limits well below the volume
    # this sample needs. See remote_sensing_crop_forecast.drought for the method and its limits.
    daily["ET0"] = hargreaves_et0(
        t_min=daily["TN"].to_numpy(dtype=float),
        t_max=daily["TX"].to_numpy(dtype=float),
        t_mean=daily["TM"].to_numpy(dtype=float),
        latitude_deg=point.lat,
        day_of_year=daily.index.dayofyear.to_numpy(dtype=float),
    )

    rows: list[dict[str, Any]] = []
    for year in _years(args):
        block = window.slice(daily, year)
        if block.empty:
            continue
        precipitation = _total(block, "RR")
        et0 = _total(block, "ET0")
        if precipitation is None or et0 is None:
            continue
        rows.append(
            {
                **_identity(point, year, args),
                "precipitation_mm": round(precipitation, 1),
                "et0_mm": round(et0, 1),
                "water_balance_mm": round(precipitation - et0, 1),
                "temperature_c": round(float(block["TM"].mean()), 2),
                "sunshine_h": round(float(block["SA"].sum()) / 3600, 1),
                "days": len(block),
            }
        )
    return rows


# --------------------------------------------------------------- vegetation stage


def stage_vegetation(args: argparse.Namespace) -> None:
    points = _read_points(Path(args.points), args)
    window = Window.parse(args.window)
    rows = _run(points, args, lambda point, local: _vegetation_rows(point, local, args, window))
    frame = _standardise(pd.DataFrame(rows), args.target_year, ("ndmi", "ndvi"))
    _write(frame, Path(args.out_dir) / "drought_vegetation.csv")


def _vegetation_rows(
    point: SamplePoint, local: threading.local, args: argparse.Namespace, window: Window
) -> list[dict[str, Any]]:
    source = getattr(local, "sentinel2", None)
    if source is None:
        source = Sentinel2Source()
        local.sentinel2 = source

    rows: list[dict[str, Any]] = []
    for year in _years(args):
        first, last = window.bounds(year)
        query = PointQuery(lat=point.lat, lon=point.lon, start=first, end=last)
        observations = source.fetch(query, bands=DROUGHT_BANDS, usable_only=True)
        values = [
            (ndvi(o.reflectance), ndmi(o.reflectance), o.datetime.date()) for o in observations
        ]
        usable = [(v, m, d) for v, m, d in values if v is not None and m is not None]
        # A window seen through eight cloud-free dates is a season; through two it is
        # a coincidence, and its mean would compete with full windows as an equal.
        if len(usable) < args.min_observations:
            continue
        rows.append(
            {
                **_identity(point, year, args),
                "ndvi": round(float(np.mean([v for v, _, _ in usable])), 4),
                "ndmi": round(float(np.mean([m for _, m, _ in usable])), 4),
                "ndvi_max": round(float(np.max([v for v, _, _ in usable])), 4),
                "observations": len(usable),
            }
        )
    return rows


# ----------------------------------------------------------------- report stage


def stage_report(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    frames = {}
    for name in ("weather", "vegetation"):
        path = out_dir / f"drought_{name}.csv"
        if path.exists():
            frames[name] = pd.read_csv(path)
        else:
            print(f"note: {path} missing — run the `{name}` stage for that half")
    if not frames:
        sys.exit("nothing to report")

    merged = _merge(frames, args.target_year)
    regional = _by_region(merged)
    regional.to_csv(out_dir / "drought_by_region.csv")
    print(f"{len(merged)} points, {len(regional)} regions -> {out_dir / 'drought_by_region.csv'}")
    _print_ranking(regional, args.target_year)


def _merge(frames: dict[str, pd.DataFrame], target_year: int) -> pd.DataFrame:
    keys = ["point_id", "nuts3", "nuts3_name", "nuts2", "bundesland", "crop_group", "lat", "lon"]
    merged: pd.DataFrame | None = None
    for frame in frames.values():
        target = frame[frame["year"] == target_year]
        columns = [c for c in target.columns if c.endswith("_z") or c in _VALUE_COLUMNS]
        slim = target[[c for c in keys if c in target.columns] + columns]
        merged = slim if merged is None else merged.merge(slim, on=keys, how="outer")
    assert merged is not None
    return merged


_VALUE_COLUMNS = (
    "water_balance_mm",
    "precipitation_mm",
    "et0_mm",
    "temperature_c",
    "ndmi",
    "ndvi",
    "observations",
)


def _by_region(merged: pd.DataFrame) -> pd.DataFrame:
    aggregations: dict[str, Any] = {"points": ("point_id", "count")}
    for column in merged.columns:
        # Median, not mean: with six points per region one irrigated field or one
        # cloud-truncated series should not move the region's verdict.
        if column.endswith("_z") or column in _VALUE_COLUMNS:
            aggregations[column] = (column, "median")
    grouped = merged.groupby(["nuts3", "nuts3_name", "bundesland"]).agg(**aggregations)
    sort_key = "ndmi_z" if "ndmi_z" in grouped else "water_balance_mm_z"
    return grouped.sort_values(sort_key)


def _print_ranking(regional: pd.DataFrame, target_year: int) -> None:
    has_vegetation = "ndmi_z" in regional.columns
    print(f"\n{target_year}: Regionen, am stärksten betroffen zuerst")
    header = f"{'Region':26} {'Bundesland':17} {'n':>3} {'Bilanz z':>9} {'mm':>6}"
    if has_vegetation:
        header += f" {'NDMI z':>7} {'NDVI z':>7}"
    print(header)
    for (_, name, bundesland), row in regional.iterrows():
        line = (
            f"{str(name)[:26]:26} {str(bundesland)[:17]:17} {row['points']:3.0f} "
            f"{row.get('water_balance_mm_z', float('nan')):9.2f} "
            f"{row.get('water_balance_mm', float('nan')):6.0f}"
        )
        if has_vegetation:
            line += (
                f" {row.get('ndmi_z', float('nan')):7.2f} {row.get('ndvi_z', float('nan')):7.2f}"
            )
        print(line)


# ---------------------------------------------------------------------- plumbing


def _identity(point: SamplePoint, year: int, args: argparse.Namespace) -> dict[str, Any]:
    return {
        "point_id": point.point_id,
        "year": year,
        "lat": point.lat,
        "lon": point.lon,
        "nuts3": point.nuts3,
        "nuts3_name": point.nuts3_name,
        "nuts2": point.nuts2,
        "bundesland": point.bundesland,
        # The crop is the one declared for the point's own sampling year. Arable
        # points rotate, so this labels the point, not every year of it.
        "crop_group": point.crop_group,
    }


def _years(args: argparse.Namespace) -> list[int]:
    return [
        y
        for y in range(args.baseline_from, args.target_year + 1)
        if y not in set(args.skip_years or ())
    ]


def _total(frame: pd.DataFrame, column: str) -> float | None:
    if column not in frame:
        return None
    series = frame[column].dropna()
    # A window with a few missing days stays comparable; one that is mostly gaps does
    # not, and summing it would look like a drought that is really an outage.
    if len(series) < 0.9 * len(frame):
        return None
    return float(series.sum())


def _standardise(frame: pd.DataFrame, target_year: int, columns: tuple[str, ...]) -> pd.DataFrame:
    if frame.empty:
        return frame
    frame = frame.sort_values(["point_id", "year"]).reset_index(drop=True)
    # Baseline statistics exclude the target year: a z score that includes the value
    # being scored pulls the mean towards it and understates an extreme.
    baseline = frame[frame["year"] != target_year]
    for column in columns:
        if column not in frame:
            continue
        stats = baseline.groupby("point_id")[column].agg(["mean", "std", "count"])
        mean = frame["point_id"].map(stats["mean"])
        sd = frame["point_id"].map(stats["std"]).replace(0, np.nan)
        enough = frame["point_id"].map(stats["count"]) >= 3
        frame[f"{column}_baseline"] = mean.round(3)
        frame[f"{column}_z"] = (((frame[column] - mean) / sd).where(enough)).round(2)
    return frame


def _run(
    points: list[SamplePoint],
    args: argparse.Namespace,
    work: Any,
) -> list[dict[str, Any]]:
    local = threading.local()
    started = time.time()
    done = 0
    lock = threading.Lock()

    def run_one(point: SamplePoint) -> list[dict[str, Any]]:
        nonlocal done
        try:
            rows = work(point, local)
        except Exception as exc:
            logger.warning("point %s failed: %s: %s", point.point_id, type(exc).__name__, exc)
            rows = []
        with lock:
            done += 1
            elapsed = (time.time() - started) / 60
            print(
                f"[{done}/{len(points)}] {point.point_id} {point.nuts3} "
                f"{len(rows)} Jahre ({elapsed:.1f} min, "
                f"~{elapsed / done * (len(points) - done):.0f} min offen)",
                flush=True,
            )
        return rows

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        return [row for rows in pool.map(run_one, points) for row in rows]


def _write(frame: pd.DataFrame, path: Path) -> None:
    if frame.empty:
        sys.exit("no rows — every point failed")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    print(f"{len(frame)} point-years -> {path}")


def _read_points(path: Path, args: argparse.Namespace) -> list[SamplePoint]:
    if not path.exists():
        sys.exit(f"no points file at {path} — run build_dataset.py sample first")
    with path.open() as handle:
        points = [SamplePoint.model_validate_json(line) for line in handle if line.strip()]
    if args.stratum:
        points = [p for p in points if p.stratum == args.stratum]
    return points[: args.limit] if args.limit else points


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--points", default="data/dataset/points.jsonl")
    parser.add_argument("--out-dir", default="data/dataset")
    parser.add_argument("--target-year", type=int, default=2026)
    parser.add_argument("--baseline-from", type=int, default=2018)
    parser.add_argument("--skip-years", type=int, nargs="*", default=list(SKIP_YEARS))
    parser.add_argument(
        "--window",
        default="04-01:08-20",
        help="Fixed MM-DD:MM-DD calendar window, identical in every year.",
    )
    parser.add_argument("--stratum", default="drought", choices=["drought", "history", ""])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--min-observations", type=int, default=8)

    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("weather", help="water balance per point and year").set_defaults(
        func=stage_weather
    )
    sub.add_parser("vegetation", help="NDMI/NDVI per point and year").set_defaults(
        func=stage_vegetation
    )
    sub.add_parser("report", help="merge, aggregate per region, rank").set_defaults(
        func=stage_report
    )

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
