"""Pre-fetch every point and season a backtest will need.

Satellite pixel reads dominate the first pass and are cached per (scene, band,
point), so warming the cache once makes every subsequent experiment nearly free.
Separating this from the backtest keeps a long download out of the measurement loop.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import date

from remote_sensing_crop_forecast.collect import PointCollector
from remote_sensing_crop_forecast.models import PointQuery

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", default="data/sample_points.json")
    parser.add_argument("--years", type=int, nargs="+", default=[2023, 2024])
    args = parser.parse_args()

    with open(args.points) as handle:
        points = json.load(handle)

    total = len(points) * len(args.years)
    done = 0
    started = time.time()

    with PointCollector() as collector:
        for point in points:
            for year in args.years:
                done += 1
                query = PointQuery(
                    lat=point["lat"],
                    lon=point["lon"],
                    start=date(year, 3, 1),
                    end=date(year, 10, 28),
                )
                bundle = collector.collect(query, include_soil=False)
                usable = len(bundle.usable_observations)
                elapsed = time.time() - started
                print(
                    f"[{done}/{total}] {point['region']:<18} {year} "
                    f"{usable:>3} usable / {len(bundle.observations):>3} scenes "
                    f"({elapsed / 60:.1f} min elapsed)",
                    flush=True,
                )
                if bundle.errors:
                    print(f"    errors: {bundle.errors}", flush=True)


if __name__ == "__main__":
    main()
