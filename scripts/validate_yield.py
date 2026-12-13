"""Rank productivity metrics by how well they track published yields (ticket T10).

The question docs/research/yield-target.md poses: of the candidate point metrics in
`remote_sensing_crop_forecast.productivity`, which one actually means yield? There is
no point-level ground truth to regress against, so the test is indirect — average each
metric over crop x Bundesland x year, and correlate the result with Eurostat
`apro_cpshr` at the same resolution.

    uv run python scripts/validate_yield.py \\
        --sites data/sites data/wheat data/extra_legume data/extra_oilseed \\
                data/extra_root_crop data/extra_spring_cereal \\
        --out data/experiments/v3_yield_validation/cells.csv

Reads the site series on disk (`DIR/sites.jsonl`, `DIR/series/*.csv.gz`); a site in
several directories counts once. The crops are winter wheat and grain maize
(`yield_validation.YIELD_CROPS`), each field-season integrated from emergence to canopy
collapse (`yield_validation.season_metrics`).

Two things decide whether the answer is worth anything, and both are why this script
reports more than one number:

**Within-region is the real test.** That the Marchfeld out-yields the Muehlviertel is
in every soil map; a metric that only reproduces that has added nothing. The test that
counts is whether it separates the good year from the bad one *inside* one region, so
every correlation is reported twice — raw, and after subtracting each region's own
mean (the anomaly, `r_within`, with its 95 % bootstrap interval). Read the second.

**A cell of three fields is noise.** `--min-cell` drops crop-region-year cells with
too few fields rather than letting them into the correlation, and the count that
survived is printed next to every coefficient.

The T10 verdict (docs/research/v3-experiments.md) is printed at the end: `apar_mj`,
per crop, r_within >= 0.5 with the interval's lower end above 0.

No network except the Eurostat call, one request per Bundesland, cached.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from remote_sensing_crop_forecast.productivity import CANDIDATE_METRICS
from remote_sensing_crop_forecast.sampling import SampleSite
from remote_sensing_crop_forecast.sources.yield_stats import EurostatYieldSource
from remote_sensing_crop_forecast.yield_validation import (
    YIELD_CROPS,
    season_metrics,
    within_correlation,
    yield_crop_for,
)

logger = logging.getLogger(__name__)

#: The criterion of T10, fixed in docs/research/v3-experiments.md before the run.
INDEX_METRIC = "apar_mj"
PASS_R = 0.5


def load_sites(directories: list[str]) -> list[tuple[Path, SampleSite]]:
    """Every site with its series directory; a site found twice counts once."""
    seen: set[str] = set()
    sites: list[tuple[Path, SampleSite]] = []
    for directory in directories:
        root = Path(directory)
        for line in (root / "sites.jsonl").open():
            site = SampleSite(**json.loads(line))
            if site.site_id in seen:
                continue
            seen.add(site.site_id)
            sites.append((root / "series", site))
    return sites


def field_season_metrics(
    sites: list[tuple[Path, SampleSite]],
    years: set[int],
    min_observed_fraction: float,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """One row of candidate metrics per field-season of a tested crop."""
    rows: list[dict[str, Any]] = []
    dropped = {"no_series": 0, "no_cycle": 0, "thin": 0}
    for series_dir, site in sites:
        seasons = [
            (year, snar, crop)
            for year, snar in sorted(site.crop_by_year.items())
            if year in years and (crop := yield_crop_for(snar)) is not None
        ]
        if not seasons:
            continue
        path = series_dir / f"{site.site_id}.csv.gz"
        if not path.exists():
            dropped["no_series"] += len(seasons)
            continue
        frame = pd.read_csv(path, index_col="date", parse_dates=True)
        for year, snar, crop in seasons:
            metrics = season_metrics(frame, year, snar)
            if metrics is None:
                dropped["no_cycle"] += 1
                continue
            if metrics.observed_fraction < min_observed_fraction:
                dropped["thin"] += 1
                continue
            rows.append(
                {
                    "site_id": site.site_id,
                    "year": year,
                    "snar_code": snar,
                    "crop": crop.key,
                    "nuts2": site.nuts2,
                    "start": metrics.start,
                    "end": metrics.end,
                    **{name: getattr(metrics, name) for name in CANDIDATE_METRICS},
                    "observed_fraction": metrics.observed_fraction,
                }
            )
    return pd.DataFrame(rows), dropped


def published_yields(nuts2_codes: list[str], years: list[int]) -> pd.DataFrame:
    """Eurostat yields of the tested crops for the regions and years the sample covers."""
    by_code = {crop.eurostat: crop.key for crop in YIELD_CROPS}
    rows = []
    with EurostatYieldSource() as source:
        for code in sorted(nuts2_codes):
            try:
                for entry in source.fetch(code, years, crops=by_code):
                    rows.append(
                        {
                            "nuts2": entry.nuts2,
                            "year": entry.year,
                            "crop": by_code[entry.eurostat_crop],
                            "yield_t_ha": entry.yield_t_ha,
                        }
                    )
            except Exception as exc:  # one unavailable region must not end the run
                logger.warning("Eurostat %s failed: %s", code, exc)
    return pd.DataFrame(rows, columns=["nuts2", "year", "crop", "yield_t_ha"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", nargs="+", required=True, help="DIR/sites.jsonl + DIR/series")
    parser.add_argument(
        "--years", type=int, nargs=2, default=[2019, 2025], metavar=("FIRST", "LAST")
    )
    parser.add_argument(
        "--min-cell",
        type=int,
        default=5,
        help="Drop crop x region x year cells with fewer fields than this. A cell of "
        "three is noise, and letting it correlate is how a spurious answer gets in",
    )
    parser.add_argument(
        "--min-observed",
        type=float,
        default=0.3,
        help="Drop field-seasons whose cycle is less observed than this. An integral "
        "over four cloud-free days looks exactly like one over forty",
    )
    parser.add_argument("--n-resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="data/experiments/v3_yield_validation/cells.csv")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    years = set(range(args.years[0], args.years[1] + 1))
    sites = load_sites(args.sites)
    print(f"{len(sites)} sites")
    metrics, dropped = field_season_metrics(sites, years, args.min_observed)
    print(f"{len(metrics)} field-seasons with usable metrics; dropped {dropped}")
    if metrics.empty:
        return

    keys = ["crop", "nuts2", "year"]
    cells = metrics.groupby(keys)[list(CANDIDATE_METRICS)].mean()
    cells["n_fields"] = metrics.groupby(keys).size()
    cells = cells.reset_index()
    kept = cells[cells["n_fields"] >= args.min_cell]
    print(f"{len(cells)} crop x region x year cells, {len(kept)} with >= {args.min_cell} fields")

    published = published_yields(
        sorted(metrics["nuts2"].dropna().unique()), sorted(int(y) for y in years)
    )
    print(f"{len(published)} published yield rows")
    joined = kept.merge(published, on=keys, how="inner")
    print(f"{len(joined)} cells matched to a published yield\n")
    if joined.empty:
        return

    ranking = pd.DataFrame(
        [
            {"crop": crop.key}
            | within_correlation(
                joined[joined["crop"] == crop.key],
                metric,
                n_resamples=args.n_resamples,
                seed=args.seed,
            )
            for crop in YIELD_CROPS
            for metric in CANDIDATE_METRICS
        ]
    )
    print("Correlation with the published yield (r_within is the one that counts):")
    print(ranking.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print("\nCells per crop and region (fields per cell):")
    for crop, part in joined.groupby("crop"):
        regions = ", ".join(
            f"{region} {len(group)} cells ({int(group['n_fields'].min())}-"
            f"{int(group['n_fields'].max())} fields)"
            for region, group in part.groupby("nuts2")
        )
        print(f"  {crop}: {regions}")

    print(f"\nT10 verdict ({INDEX_METRIC}, r_within >= {PASS_R} and interval above 0):")
    verdicts = []
    for crop in YIELD_CROPS:
        row = ranking[(ranking["crop"] == crop.key) & (ranking["metric"] == INDEX_METRIC)].iloc[0]
        passed = (
            row["r_within"] is not None
            and pd.notna(row["r_within"])
            and row["r_within"] >= PASS_R
            and row["ci_low"] > 0
        )
        verdicts.append(passed)
        print(
            f"  {crop.key}: r_within {row['r_within']}, 95 % [{row['ci_low']}, "
            f"{row['ci_high']}], {row['n_cells']} cells in {row['n_regions']} regions "
            f"-> {'pass' if passed else 'fail'}"
        )
    print(f"  overall: {'PASS' if all(verdicts) else 'FAIL'}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joined.to_csv(out, index=False)
    metrics.to_csv(out.with_name(out.stem + "_fields.csv"), index=False)
    ranking.to_csv(out.with_name(out.stem + "_ranking.csv"), index=False)
    print(f"\nwrote {out}, its _fields.csv and _ranking.csv")


if __name__ == "__main__":
    main()
