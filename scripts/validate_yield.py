"""Rank productivity metrics by how well they track published yields.

The question docs/research/yield-target.md poses and nothing has yet answered: of the
candidate point metrics in `remote_sensing_crop_forecast.productivity`, which one actually
means yield? There is no point-level ground truth to regress against, so the test is
indirect — average each metric over crop x Bundesland x year, and correlate the result
with Eurostat `apro_cpshr` at the same resolution.

    uv run python scripts/validate_yield.py --points data/dataset_v2/points.jsonl \\
        --stratum history --min-cell 5 --out data/review/yield_validation.csv

Two things decide whether the answer is worth anything, and both are why this script
reports more than one number:

**Within-region is the real test.** That the Marchfeld out-yields the Muehlviertel is
in every soil map; a metric that only reproduces that has added nothing. The test that
counts is whether it separates the good year from the bad one *inside* one region, so
every correlation is reported twice — raw, and after subtracting each region's own
mean (the anomaly, `r_within`). Read the second column.

**A cell of three points is noise.** `--min-cell` drops crop-region-year cells with
too few points rather than letting them into the correlation, and the count that
survived is printed next to every coefficient.

Everything is cache-only once `build_dataset.py collect` has run, except the Eurostat
call itself, which is one request per Bundesland and also cached.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.collect import PointCollector
from remote_sensing_crop_forecast.forecast.crop_cycle import cycle_bounds, detect_canopy_collapse
from remote_sensing_crop_forecast.forecast.dataset import build_feature_frame
from remote_sensing_crop_forecast.forecast.features import DEFAULT_PAST_COVARIATES, FeatureSpec
from remote_sensing_crop_forecast.models import PointQuery
from remote_sensing_crop_forecast.productivity import CANDIDATE_METRICS, productivity_metrics
from remote_sensing_crop_forecast.sources.yield_stats import (
    CROP_GROUP_TO_EUROSTAT,
    EurostatYieldSource,
)

logger = logging.getLogger(__name__)


def point_metrics(
    records: list[dict[str, Any]],
    spec: FeatureSpec,
    min_observed_fraction: float,
    progress_every: int,
) -> pd.DataFrame:
    """One row of candidate metrics per point-season.

    Fetched over `cycle_bounds`, matching how `build_dataset.py collect --cycle`
    collected — for autumn-sown crops the calendar season would both miss the cache
    and start the integral after the stand was already established.
    """
    rows: list[dict[str, Any]] = []
    with PointCollector() as collector:
        for i, record in enumerate(records):
            start, end = cycle_bounds(record["year"], record.get("crop_group"), record["snar_code"])
            query = PointQuery(lat=record["lat"], lon=record["lon"], start=start, end=end)
            bundle = collector.collect(query, include_soil=False)
            frame = build_feature_frame(bundle, spec)
            if frame.empty or spec.targets[0] not in frame.columns:
                continue

            # Integrate the crop, not the calendar: past the collapse the canopy
            # belongs to stubble or a catch crop, and counting it would credit the
            # declared crop with somebody else's greenness.
            collapse = detect_canopy_collapse(frame[spec.targets[0]])
            if collapse is not None:
                frame = frame.loc[: pd.Timestamp(collapse)]
            if frame.empty:
                continue

            metrics = productivity_metrics(frame)
            if metrics.observed_fraction < min_observed_fraction:
                continue
            rows.append(
                {
                    "lat": record["lat"],
                    "lon": record["lon"],
                    "year": record["year"],
                    "crop_group": record.get("crop_group"),
                    "nuts2": record.get("nuts2"),
                    "collapse": collapse,
                    **{name: getattr(metrics, name) for name in CANDIDATE_METRICS},
                    "observed_fraction": metrics.observed_fraction,
                }
            )
            if progress_every and (i + 1) % progress_every == 0:
                print(f"  {i + 1}/{len(records)} point-seasons, {len(rows)} usable", flush=True)
    return pd.DataFrame(rows)


def published_yields(nuts2_codes: list[str], years: list[int]) -> pd.DataFrame:
    """Eurostat yields for the regions and years the sample actually covers."""
    rows = []
    with EurostatYieldSource() as source:
        for code in sorted(nuts2_codes):
            try:
                for entry in source.fetch(code, years):
                    rows.append(
                        {
                            "nuts2": entry.nuts2,
                            "year": entry.year,
                            "crop_group": entry.crop_group,
                            "yield_t_ha": entry.yield_t_ha,
                        }
                    )
            except Exception as exc:  # one unavailable region must not end the run
                logger.warning("Eurostat %s failed: %s", code, exc)
    frame = pd.DataFrame(rows)
    return frame[frame["crop_group"].notna()] if not frame.empty else frame


def correlate(cells: pd.DataFrame, metric: str) -> dict[str, Any]:
    """Raw and within-region correlation of one metric against the published yield.

    `r_within` subtracts each (crop, region) mean from both sides first, which removes
    exactly the spatial signal a soil map already carries and leaves the year-to-year
    variation. It is the number that decides whether a metric is useful.
    """
    usable = cells[["crop_group", "nuts2", "year", metric, "yield_t_ha"]].dropna()
    if len(usable) < 4:
        return {"metric": metric, "n_cells": len(usable), "r_raw": None, "r_within": None}

    raw = float(np.corrcoef(usable[metric], usable["yield_t_ha"])[0, 1])

    grouped = usable.groupby(["crop_group", "nuts2"])
    within = usable.assign(
        m=usable[metric] - grouped[metric].transform("mean"),
        y=usable["yield_t_ha"] - grouped["yield_t_ha"].transform("mean"),
    )
    # Groups of one contribute an exact zero to both sides and would inflate the
    # correlation towards whatever the rest says; drop them before correlating.
    within = within[grouped[metric].transform("size") > 1]
    r_within = (
        float(np.corrcoef(within["m"], within["y"])[0, 1])
        if len(within) >= 4 and within["m"].std() > 0 and within["y"].std() > 0
        else None
    )
    return {
        "metric": metric,
        "n_cells": len(usable),
        "n_within": len(within),
        "r_raw": raw,
        "r_within": r_within,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", required=True)
    parser.add_argument("--stratum", default="history")
    parser.add_argument("--min-year", type=int, default=2019)
    parser.add_argument("--drop-years", type=int, nargs="*", default=[2022])
    parser.add_argument("--freq", default="5D")
    parser.add_argument(
        "--min-cell",
        type=int,
        default=5,
        help="Drop crop x region x year cells with fewer points than this. A cell of "
        "three is noise, and letting it correlate is how a spurious answer gets in",
    )
    parser.add_argument(
        "--min-observed",
        type=float,
        default=0.3,
        help="Drop point-seasons whose cycle is less observed than this. An integral "
        "over four cloud-free days looks exactly like one over forty",
    )
    parser.add_argument("--limit", type=int, default=None, help="Only the first N points")
    parser.add_argument("--out", default="data/review/yield_validation.csv")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    records = []
    with open(args.points) as handle:
        for line in handle:
            record = json.loads(line)
            if args.stratum and record.get("stratum") != args.stratum:
                continue
            if record["year"] < args.min_year or record["year"] in (args.drop_years or []):
                continue
            if record.get("crop_group") not in CROP_GROUP_TO_EUROSTAT:
                # No published yield to compare against — grassland and the rest are
                # excluded here rather than silently correlated against nothing.
                continue
            records.append(record)
    if args.limit:
        records = records[: args.limit]
    print(f"{len(records)} point-seasons with a Eurostat counterpart")
    if not records:
        return

    spec = FeatureSpec(targets=("lai",), past_covariates=DEFAULT_PAST_COVARIATES, freq=args.freq)
    metrics = point_metrics(records, spec, args.min_observed, progress_every=50)
    print(f"{len(metrics)} point-seasons with usable metrics")
    if metrics.empty:
        return

    counts: defaultdict[tuple, int] = defaultdict(int)
    for row in metrics.itertuples():
        counts[(row.crop_group, row.nuts2, row.year)] += 1

    cells = (
        metrics.groupby(["crop_group", "nuts2", "year"])[list(CANDIDATE_METRICS)]
        .mean()
        .reset_index()
    )
    cells["n_points"] = [counts[(r.crop_group, r.nuts2, r.year)] for r in cells.itertuples()]
    kept = cells[cells["n_points"] >= args.min_cell]
    print(f"{len(cells)} crop x region x year cells, {len(kept)} with >= {args.min_cell} points")

    published = published_yields(
        sorted(metrics["nuts2"].dropna().unique()), sorted(metrics["year"].unique())
    )
    print(f"{len(published)} published yield rows")
    if published.empty:
        return

    joined = kept.merge(published, on=["crop_group", "nuts2", "year"], how="inner")
    print(f"{len(joined)} cells matched to a published yield\n")
    if joined.empty:
        print("nothing matched — check the crop mapping in sources/yield_stats.py")
        return

    ranking = pd.DataFrame([correlate(joined, m) for m in CANDIDATE_METRICS])
    ranking = ranking.sort_values("r_within", ascending=False, na_position="last")
    print("Correlation with the published yield (r_within is the one that counts):")
    print(ranking.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joined.to_csv(out, index=False)
    ranking.to_csv(out.with_name(out.stem + "_ranking.csv"), index=False)
    print(f"\nwrote {out} and {out.with_name(out.stem + '_ranking.csv')}")


if __name__ == "__main__":
    main()
