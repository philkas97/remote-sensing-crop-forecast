"""Can 2022 come from `sentinel-2-l2a` without breaking the series?

    uv run python scripts/check_harmonization.py --sites 20               # ~20 min
    uv run python scripts/check_harmonization.py --sites 2 --months 6     # smoke test

Collection 1 (`sentinel-2-c1-l2a`, what every series here is built from) has no
2022. The older `sentinel-2-l2a` has it, but was processed with different baselines,
and from 2022 its numbers carry an offset flagged per item. Before 2022 goes into a
training series, this measures the two collections against each other where both
exist — 2021 and 2023 — on the same acquisition at the same pixel, both clear:

* per band, the median difference and ratio of surface reflectance, converted the way
  `Sentinel2Source` converts each collection (`offset_for`);
* LAI (the forecast target) from both, with its median difference and MAE.

A median LAI difference well inside the noise floor (`scripts/noise_floor.py`, about
0.06 on bare soil and 0.26 under a closed canopy) means 2022 can be filled as is;
anything larger needs a per-band correction before it is used. Reads go through the
pixel cache, so a rerun is free.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.config import Settings
from remote_sensing_crop_forecast.models import PointQuery
from remote_sensing_crop_forecast.sources.sentinel2 import Sentinel2Source

BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
PRIMARY = "sentinel-2-c1-l2a"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites-file", default="data/sites/sites.jsonl")
    parser.add_argument("--sites", type=int, default=20, help="How many sites to sample")
    parser.add_argument("--years", type=int, nargs="+", default=[2021, 2023])
    parser.add_argument(
        "--months", type=int, nargs="+", default=[4, 5, 6, 7, 8, 9], help="Months compared"
    )
    parser.add_argument("--fill", default="sentinel-2-l2a")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default="docs/results/harmonization.csv")
    args = parser.parse_args()

    lines = Path(args.sites_file).read_text().splitlines()
    sites = random.Random(args.seed).sample(lines, min(args.sites, len(lines)))
    source = Sentinel2Source(
        settings=Settings(s2_fill_collection=args.fill, s2_fill_years=tuple(args.years))
    )
    rows = []
    for number, line in enumerate(sites, start=1):
        site = json.loads(line)
        for year in args.years:
            for month in args.months:
                start = date(year, month, 1)
                end = date(year + (month == 12), month % 12 + 1, 1)
                query = PointQuery(lat=site["lat"], lon=site["lon"], start=start, end=end)
                rows += _compare(source, query, site["site_id"], args.fill)
        print(f"[{number}/{len(sites)}] {len(rows)} paired clear acquisitions", flush=True)

    if not rows:
        print("no acquisition clear in both collections")
        return
    pairs = pd.DataFrame(rows)
    report = []
    for band in [*BANDS, "lai"]:
        a, b = pairs[f"{band}_c1"], pairs[f"{band}_fill"]
        ok = a.notna() & b.notna()
        if not ok.any():
            continue
        diff = (b - a)[ok]
        report.append(
            {
                "band": band,
                "median_c1": float(a[ok].median()),
                "median_diff": float(diff.median()),
                "median_ratio": float((b[ok] / a[ok].where(a[ok].abs() > 1e-6)).median()),
                "mae": float(diff.abs().mean()),
                "n": int(ok.sum()),
            }
        )
    table = pd.DataFrame(report)
    print(
        f"\n{len(pairs)} acquisitions clear in both, {pairs.site.nunique()} sites, "
        f"years {args.years}\n"
    )
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    pairs.to_csv(Path(args.out).with_suffix(".pairs.csv"), index=False)
    print(f"\nwrote {args.out}")


def _compare(source: Sentinel2Source, query: PointQuery, site: str, fill: str) -> list[dict]:
    """Same date, same MGRS tile, both collections, both clear at the pixel."""
    by_key: dict[tuple[str, str], dict[str, dict]] = {}
    for item in source.search_items(query):
        props = item["properties"]
        tile = str(props.get("grid:code") or props.get("s2:mgrs_tile") or "")
        key = (str(props["datetime"])[:10], tile)
        by_key.setdefault(key, {})[item.get("collection", PRIMARY)] = item
    out = []
    for (day, tile), items in sorted(by_key.items()):
        if PRIMARY not in items or fill not in items:
            continue
        first = source.observation_from_item(items[PRIMARY], query, BANDS)
        if first is None or not first.is_usable:
            continue
        second = source.observation_from_item(items[fill], query, BANDS)
        if second is None or not second.is_usable:
            continue
        row: dict = {"site": site, "date": day, "tile": tile}
        for band in BANDS:
            row[f"{band}_c1"] = first.reflectance.get(band, np.nan)
            row[f"{band}_fill"] = second.reflectance.get(band, np.nan)
        row["lai_c1"] = first.biophysical.get("lai", np.nan)
        row["lai_fill"] = second.biophysical.get("lai", np.nan)
        out.append(row)
    return out


if __name__ == "__main__":
    sys.exit(main())
