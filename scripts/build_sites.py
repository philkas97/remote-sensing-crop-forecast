"""Build the v3 dataset: sites with a continuous multi-year record.

The predecessor (`build_dataset.py`) collects **point-seasons** — one coordinate, one
year, one fetch bounded by that year's crop cycle. That layout cannot answer "how has
this site behaved in previous years", and its 10 445 points had 10 445 distinct
coordinates with no year appearing twice. This one collects **sites**: fewer
coordinates, each fetched once over the whole span.

    uv run python scripts/build_sites.py sample    # -> data/sites/sites.jsonl
    uv run python scripts/build_sites.py collect   # -> data/sites/series/*.csv.gz

Three consequences of the change, all deliberate:

* **One fetch range per site, not one per season.** The `season_bounds` vs
  `cycle_bounds` split — which cost a guaranteed cache miss on every autumn-sown point
  and threw away winter cereal's establishment — has nothing to act on any more.
  Cycle and season become *windowing* decisions, made on the assembled series.
* **Soil once per site instead of once per point-year.** At seven years that is a
  seventh of the soil requests.
* **The crop changes inside the series.** INVEKOS gives one parcel per year, so a
  site carries its real rotation, and `build_feature_frame` encodes it per timestep.

Weather comes from GeoSphere only — SPARTACUS, apolis (radiation, 100 m) and INCA
(humidity and wind, for Penman-Monteith). Open-Meteo is deliberately absent: its
archive API bills by variables x days, and a run of this shape exhausted its daily
quota after 501 point-seasons, then wrote 143 series with 51 columns instead of 63
because the rest of the bundle was still valid. See docs/research/data-sources.md.

Cost, measured per site on 2019-2025: ~52 s INCA, ~5 s apolis, ~2 s SPARTACUS, and
Sentinel-2 dominating at several minutes. Budget roughly 7 minutes a site.

**The run is bounded by a throughput ceiling, not by `--workers`.** Measured on a
2019-2026 wheat collection: the Sentinel-2 COG reads plateau at ~8.5 per second in
aggregate — 2.7/s at 2 workers, 7.3/s at 5, 8.4/s at 10 and the same 8.4/s at 16.
Past five workers, more parallelism only divides the same bandwidth into smaller
per-site shares, so a site takes longer while the run does not. Plan with the
ceiling: a site over seven years is roughly 2200 reads (one SCL read per date, ten
reflectance bands on the ~40 % of dates that are cloud-free), which is about four
minutes of the ceiling — 120 sites is an overnight job whatever `--workers` says.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from remote_sensing_crop_forecast.collect import PointCollector
from remote_sensing_crop_forecast.config import Settings
from remote_sensing_crop_forecast.config import settings as default_settings
from remote_sensing_crop_forecast.forecast.dataset import build_feature_frame
from remote_sensing_crop_forecast.forecast.features import FeatureSpec
from remote_sensing_crop_forecast.models import PointQuery
from remote_sensing_crop_forecast.sampling import (
    ParcelSampler,
    SampleSite,
    draw_sample,
    expand_to_sites,
)
from remote_sensing_crop_forecast.sources.crop import crop_group

logger = logging.getLogger(__name__)

#: The two crops the v3 dataset is about. Grassland is deliberately out: it is cut
#: three to five times a year, so "sowing to harvest" — the interval the whole
#: windowing rests on — does not exist for it, and forcing it in would need a
#: cut-to-cut logic that is a separate question.
DEFAULT_GROUPS = ("winter_cereal", "maize")

#: The Sentinel-2 bands anything downstream actually reads: the eight the S2ToolBox
#: LAI/FAPAR networks take (`snap_coefficients.INPUT_BANDS`) plus B02 and B08 for the
#: indices. B01 (coastal aerosol) and B09 (water vapour) are atmospheric-correction
#: bands that no index and no biophysical network here consumes — fetching them cost
#: two of every twelve reads on a clear scene, for two columns nothing selects.
USED_BANDS = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")

#: 2022 is absent from the `sentinel-2-c1-l2a` catalogue and 2018 carries half the
#: acquisitions of every later year, both established previously. They are excluded
#: from *windowing*, not from the fetch: a continuous series is cheaper and simpler
#: fetched whole, and a gap year simply produces no windows.
DEFAULT_YEARS = (2019, 2020, 2021, 2022, 2023, 2024, 2025)

#: Where `--fill-2022` reads the year Collection 1 lacks.
FILL_COLLECTION = "sentinel-2-l2a"


def stage_sample(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    taken = _taken_sites(args.exclude)
    if args.exclude:
        print(f"excluding the fields of {len(taken)} sites in {' '.join(args.exclude)}")

    with ParcelSampler(seed=args.seed, exclude=taken) as sampler:
        # Drawn in the reference years, then expanded. Drawing in *every* year of the
        # span separately would produce a different field each time and defeat the
        # whole design; drawing in two of them is how a study asks for fields that
        # carried its crop in either of two seasons.
        points, report = draw_sample(
            sampler,
            years=list(args.reference_years),
            groups=tuple(args.groups),
            per_group_year=args.per_group,
            stratum=args.stratum,
            snar_codes=args.snar_codes or None,
        )
        print(f"{len(points)} points drawn in {args.reference_years}", flush=True)

        sites = expand_to_sites(sampler, points, list(args.years))

    path = out_dir / "sites.jsonl"
    with path.open("w") as handle:
        for site in sites:
            handle.write(site.model_dump_json() + "\n")

    covered = [len(site.years) for site in sites]
    print(f"wrote {len(sites)} sites to {path}")
    print(
        f"years per site: min {min(covered)}, median {sorted(covered)[len(covered) // 2]}, "
        f"max {max(covered)}"
    )
    _report_rotation(sites)

    report_path = out_dir / "sampling_report.json"
    report_path.write_text(
        json.dumps(
            {
                "reference_years": list(args.reference_years),
                "snar_codes": list(args.snar_codes or ()),
                "stratum": args.stratum,
                "groups": list(args.groups),
                "years": list(args.years),
                "seed": args.seed,
                "exclude": list(args.exclude),
                "n_excluded_sites": len(taken),
                "n_points_drawn": len(points),
                "n_sites": len(sites),
                "requested": {"|".join(k): v for k, v in report.requested.items()},
                "drawn": {"|".join(k): v for k, v in report.drawn.items()},
            },
            indent=2,
        )
    )
    print(f"wrote {report_path}")


def _taken_sites(datasets: list[str]) -> list[tuple[float, float]]:
    """(lat, lon) of every site in these datasets, whose fields a new draw must avoid."""
    taken = []
    for dataset in datasets:
        for line in (Path(dataset) / "sites.jsonl").open():
            site = json.loads(line)
            taken.append((float(site["lat"]), float(site["lon"])))
    return taken


def _report_rotation(sites: list[SampleSite]) -> None:
    """How much rotation the sample actually contains.

    Printed rather than assumed: if every site turned out to be continuous maize, the
    crop covariate would be constant per site and the multi-year context would carry
    no crop information at all — which is a finding about Austrian practice and about
    what the dataset can support, not a detail.
    """
    distinct = [len({crop_group(code) for code in site.crop_by_year.values()}) for site in sites]
    if not distinct:
        return
    counts: dict[int, int] = {}
    for n in distinct:
        counts[n] = counts.get(n, 0) + 1
    print("distinct crop groups per site:")
    for n in sorted(counts):
        print(f"  {n}: {counts[n]} sites")


def _series_path(series_dir: Path, site: SampleSite) -> Path:
    return series_dir / f"{site.site_id}.csv.gz"


def _completed(manifest_path: Path, required: tuple[str, ...]) -> set[str]:
    """Site ids that need no refetch — collected *and* complete.

    Same rule as `build_dataset._completed_ids`, and for the same reason: a series
    written while a required source was failing is short a dozen columns, and a
    resume that trusts the file's existence skips it forever.
    """
    if not manifest_path.exists():
        return set()
    done: set[str] = set()
    with manifest_path.open() as handle:
        for row in csv.DictReader(handle):
            errors = row.get("errors") or ""
            if any(source in errors for source in required):
                continue
            done.add(row["site_id"])
    return done


def stage_collect(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    series_dir = out_dir / "series"
    series_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.csv"

    sites = [SampleSite(**json.loads(line)) for line in (out_dir / "sites.jsonl").open()]
    required = tuple(args.require)
    # --refetch: every site again, e.g. to add 2022 with --fill-2022. Collection-1
    # pixels already read come from the cache, so only the new year costs reads.
    done = set() if args.refetch else _completed(manifest_path, required)
    todo = [s for s in sites if s.site_id not in done or not _series_path(series_dir, s).exists()]
    if args.limit:
        todo = todo[: args.limit]

    print(f"{len(sites)} sites, {len(done)} complete, {len(todo)} to fetch", flush=True)
    if not todo:
        return

    spec = FeatureSpec(freq=args.freq, targets=("lai", "cire", "ndvi"))
    local = threading.local()
    lock = threading.Lock()
    started = time.time()

    settings = Settings(s2_fill_collection=FILL_COLLECTION) if args.fill_2022 else default_settings

    def collector() -> PointCollector:
        existing = getattr(local, "collector", None)
        if existing is None:
            existing = PointCollector(settings)
            local.collector = existing
        return existing

    def work(site: SampleSite) -> dict[str, Any] | None:
        try:
            return _collect_site(collector(), site, spec, args, series_dir)
        except Exception as exc:  # one bad site must not end a two-day run
            logger.warning("site %s failed: %s: %s", site.site_id, type(exc).__name__, exc)
            return None

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, row in enumerate(pool.map(work, todo), start=1):
            if row is None:
                continue
            with lock:
                _append_manifest(manifest_path, row)
            elapsed = (time.time() - started) / 60
            rate = elapsed / index
            print(
                f"[{index}/{len(todo)}] {row['site_id']} {str(row['bundesland'])[:14]:<14} "
                f"{row['years']:>2} yr {row['grid_steps']:>4} steps "
                f"{row['observed_fraction'] or 0:.2f} obs "
                f"({elapsed:.1f} min, ~{rate * (len(todo) - index):.0f} min left)",
                flush=True,
            )

    print(f"wrote series to {series_dir}, manifest {manifest_path}")


def _collect_site(
    collector: PointCollector,
    site: SampleSite,
    spec: FeatureSpec,
    args: argparse.Namespace,
    series_dir: Path,
) -> dict[str, Any]:
    """Fetch one site over its whole span and write the assembled frame.

    One query, not one per year. The span opens in the *previous* autumn of the first
    year so an autumn-sown crop's establishment is inside the record — the thing the
    old per-season fetch could only get by requesting a different range for winter
    crops than for spring ones, which is what made the two bounds diverge.
    """
    years = site.years or list(args.years)
    start = date(min(years) - 1, 8, 1)
    end = min(date(max(years), 12, 31), date.today())
    if args.end:
        # Pinned rather than "today" so a run that spans midnight, or a resume the
        # next morning, asks for the same range as the sites already on disk. The
        # requested dates are part of the cache key: a day's drift is a guaranteed
        # miss on every site, i.e. the whole collection fetched twice.
        end = date.fromisoformat(args.end)

    query = PointQuery(lat=site.lat, lon=site.lon, start=start, end=end)
    bundle = collector.collect(
        query,
        include_radar=args.radar,
        include_radiation=True,
        include_hourly=not args.no_hourly,
        bands=list(args.bands),
    )

    frame = build_feature_frame(bundle, spec)
    steps = 0
    if not frame.empty:
        frame = frame.copy()
        frame.insert(0, "site_id", site.site_id)
        frame.to_csv(_series_path(series_dir, site), index_label="date")
        steps = len(frame)

    observed = (
        round(float(frame["observed"].mean()), 3)
        if not frame.empty and "observed" in frame
        else None
    )
    return {
        "site_id": site.site_id,
        "lat": site.lat,
        "lon": site.lon,
        "stratum": site.stratum,
        "reference_year": site.reference_year,
        "reference_group": site.reference_group,
        "nuts2": site.nuts2,
        "nuts3": site.nuts3,
        "bundesland": site.bundesland,
        "years": len(years),
        "first_year": min(years),
        "last_year": max(years),
        "crop_by_year": json.dumps(site.crop_by_year),
        "fetch_start": start.isoformat(),
        "fetch_end": end.isoformat(),
        "scenes": len(bundle.observations),
        "usable_observations": len(bundle.usable_observations),
        "grid_steps": steps,
        "observed_fraction": observed,
        "errors": ";".join(f"{k}:{v[:60]}" for k, v in bundle.errors.items()) or None,
    }


def _append_manifest(path: Path, row: dict[str, Any]) -> None:
    """Append one row, widening the header if this row carries new columns."""
    if not path.exists():
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        return

    existing = pd.read_csv(path, dtype=str)
    new_columns = [c for c in row if c not in existing.columns]
    if new_columns:
        for column in new_columns:
            existing[column] = None
        existing.to_csv(path, index=False)

    with path.open("r", newline="") as handle:
        fieldnames = next(csv.reader(handle))
    with path.open("a", newline="") as handle:
        csv.DictWriter(handle, fieldnames=fieldnames).writerow({k: row.get(k) for k in fieldnames})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="data/sites")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="stage", required=True)

    sample = sub.add_parser("sample", help="draw sites and fill in their rotation")
    sample.add_argument("--groups", nargs="+", default=list(DEFAULT_GROUPS))
    sample.add_argument("--per-group", type=int, default=600)
    sample.add_argument(
        "--reference-years",
        type=int,
        nargs="+",
        default=[2023],
        help="The years the stratified draw happens in. Every other year is filled in "
        "from INVEKOS afterwards, so these only decide which crop a site is drawn FOR. "
        "Several years means a site qualifies if it carried the crop in any of them",
    )
    sample.add_argument(
        "--snar-codes",
        nargs="+",
        default=None,
        metavar="CODE",
        help="Restrict the draw to these Kulturarten within --groups, e.g. 138 for "
        "WINTERWEICHWEIZEN. Without it a winter_cereal draw returns barley, rye and "
        "triticale as well, which senesce weeks apart",
    )
    sample.add_argument(
        "--stratum",
        default="sites",
        help="Label recorded on every drawn site, so one collection's sample stays "
        "distinguishable from another's",
    )
    sample.add_argument("--years", type=int, nargs="+", default=list(DEFAULT_YEARS))
    sample.add_argument("--seed", type=int, default=42)
    sample.add_argument(
        "--exclude",
        nargs="+",
        default=[],
        metavar="DIR",
        help="Datasets whose sites the draw must not repeat: a parcel holding one of "
        "their coordinates is skipped, so the new sites are other fields, not the same "
        "fields under new ids. Fields drawn earlier in the same run are skipped likewise",
    )
    sample.set_defaults(func=stage_sample)

    collect = sub.add_parser("collect", help="fetch each site's whole span")
    collect.add_argument("--workers", type=int, default=4)
    collect.add_argument("--freq", default="5D")
    collect.add_argument("--years", type=int, nargs="+", default=list(DEFAULT_YEARS))
    collect.add_argument("--limit", type=int, default=None)
    collect.add_argument(
        "--end",
        default=None,
        metavar="YYYY-MM-DD",
        help="Pin the last day fetched. Default is 31 December of the last year, or "
        "today, whichever is earlier — which moves, and a moved fetch range misses "
        "the cache for every site already collected",
    )
    collect.add_argument("--radar", action="store_true")
    collect.add_argument(
        "--bands",
        nargs="+",
        default=list(USED_BANDS),
        help="Sentinel-2 bands to read per clear scene. The default is what the "
        "indices and the LAI network consume; the reads are the run's whole cost, so "
        "a band nothing reads is pure wall-clock",
    )
    collect.add_argument(
        "--no-hourly",
        action="store_true",
        help="Skip INCA. Saves ~52 s a site and costs Penman-Monteith — ET0 then falls "
        "back to Hargreaves, which cannot see wind",
    )
    collect.add_argument(
        "--require",
        nargs="+",
        default=["geosphere", "sentinel2", "apolis"],
        help="Sources whose failure makes a site incomplete, so a resume refetches it "
        "instead of trusting a series that is silently short a dozen columns",
    )
    collect.add_argument(
        "--fill-2022",
        action="store_true",
        help=f"Read 2022, which Collection 1 lacks, from {FILL_COLLECTION} (offset per "
        "item, view angles from Collection 1 on the same orbit). Run "
        "scripts/check_harmonization.py first",
    )
    collect.add_argument(
        "--refetch",
        action="store_true",
        help="Fetch every site again even if the manifest calls it complete — to add "
        "2022 to sites collected without it",
    )
    collect.set_defaults(func=stage_collect)

    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
