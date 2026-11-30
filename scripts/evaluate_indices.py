"""Rank vegetation indices by how well they track canopy state and how far they saturate.

Answers the practical question behind index choice: which variables still carry
information once the canopy has closed, which is exactly the phase a growth-curve
forecaster has to get right.

Two measures per variable:

* `r(LAI)` — correlation with retrieved leaf area index, i.e. how well the variable
  stands in for a physical canopy measure.
* `sens@dense` — the share of the variable's overall spread (5th to 95th percentile)
  that it still uses on dense-canopy observations. A saturating index compresses
  there, so a low value is a direct measure of saturation.

Run: uv run python scripts/evaluate_indices.py [--out results.csv]
"""

from __future__ import annotations

import argparse
from datetime import date

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.biophysical import ViewingGeometry
from remote_sensing_crop_forecast.biophysical import compute_all as biophysical_all
from remote_sensing_crop_forecast.indices import INDEX_FUNCTIONS
from remote_sensing_crop_forecast.indices import compute_all as indices_all
from remote_sensing_crop_forecast.models import PointQuery
from remote_sensing_crop_forecast.sources import Sentinel2Source

#: Verified arable points: Marchfeld (maize / winter wheat) and Machland (silage
#: maize / clover-grass / winter barley). Two contrasting rotations and soils.
POINTS = [(48.217875, 16.705794), (48.289881, 14.897610)]

#: Indices whose definition confines them to a fixed interval. Being bounded is the
#: structural reason an index can saturate at all.
BOUNDED = frozenset(
    {
        "ndvi",
        "evi",
        "evi2",
        "savi",
        "msavi2",
        "ndre",
        "ndmi",
        "ndwi",
        "nbr",
        "kndvi",
        "fapar",
        "fcover",
    }
)


def collect(points: list[tuple[float, float]], years: list[int]) -> pd.DataFrame:
    source = Sentinel2Source()
    records: list[dict[str, float]] = []
    for lat, lon in points:
        for year in years:
            query = PointQuery(lat=lat, lon=lon, start=date(year, 4, 1), end=date(year, 9, 30))
            for item in source.search_items(query):
                observation = source.observation_from_item(item, query)
                if observation is None or not observation.is_usable:
                    continue
                if not observation.reflectance:
                    continue
                geometry = ViewingGeometry.from_stac_properties(item["properties"])
                biophysical = biophysical_all(observation.reflectance, geometry)
                if "lai" not in biophysical:
                    continue
                records.append({**indices_all(observation.reflectance), **biophysical})
    return pd.DataFrame(records)


def rank(frame: pd.DataFrame, dense_lai: float = 2.0) -> pd.DataFrame:
    lai = frame["lai"].to_numpy()
    dense = lai > dense_lai

    rows = []
    for name in [*INDEX_FUNCTIONS, "lai", "fapar", "fcover"]:
        if name not in frame:
            continue
        values = frame[name].to_numpy()
        valid = ~np.isnan(values)
        if valid.sum() < 10:
            continue

        subset = values[dense & valid]
        if subset.size < 4:
            continue

        # Percentile spread rather than min-max: a single undetected cloud pixel
        # would otherwise define the range and swamp the comparison.
        full_spread = np.percentile(values[valid], 95) - np.percentile(values[valid], 5)
        dense_spread = np.percentile(subset, 95) - np.percentile(subset, 5)

        rows.append(
            {
                "variable": name,
                "r_lai": float(np.corrcoef(values[valid], lai[valid])[0, 1]),
                "sens_dense": float(dense_spread / full_spread) if full_spread else np.nan,
                "bounded": name in BOUNDED,
                "n": int(valid.sum()),
            }
        )

    result = pd.DataFrame(rows)
    result["r2_lai"] = result["r_lai"] ** 2
    return result.sort_values("sens_dense", ascending=False).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", type=int, nargs="+", default=[2024])
    parser.add_argument("--dense-lai", type=float, default=2.0)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    frame = collect(POINTS, args.years)
    print(f"{len(frame)} cloud-free observations, {len(POINTS)} points, years {args.years}")
    if frame.empty:
        return

    ranked = rank(frame, dense_lai=args.dense_lai)
    print(f"{(frame['lai'] > args.dense_lai).sum()} with LAI > {args.dense_lai}\n")
    print(
        ranked[["variable", "r_lai", "r2_lai", "sens_dense", "bounded", "n"]].to_string(
            index=False, float_format=lambda v: f"{v:.3f}"
        )
    )
    print("\nsens_dense: share of the variable's 5-95 percentile spread still used")
    print("on dense-canopy observations. Low = saturated where it matters most.")

    if args.out:
        ranked.to_csv(args.out, index=False)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
