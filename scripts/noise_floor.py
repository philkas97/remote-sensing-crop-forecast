"""How much of a forecast's error is the satellite's own noise?

    uv run python scripts/noise_floor.py                     # data/sites + data/wheat
    uv run python scripts/noise_floor.py --target lai --out docs/results/noise_floor.csv

The truth a forecast is scored against is itself an estimate: LAI from one clear
Sentinel-2 scene, through a neural network, after cloud masking. A perfect forecast
still has an error against it. This estimates that floor from the collected series,
without any model:

For three consecutive clear 5-day steps, the middle value minus the mean of its two
neighbours is pure noise wherever the true curve is locally straight — its variance
is 1.5 sigma^2 for independent noise sigma. Curvature (green-up, harvest) inflates it,
so the estimate is taken where the neighbours differ little (`--max-slope`), and a
robust scale (1.4826 x median absolute deviation) keeps cloud edges that survived the
mask from dominating. The floor for MAE is then sigma x sqrt(2 / pi).

No network: reads `data/*/series/*.csv.gz`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", nargs="+", default=["data/sites/series", "data/wheat/series"])
    parser.add_argument("--target", default="lai")
    parser.add_argument(
        "--max-slope",
        type=float,
        default=0.5,
        help="Largest |neighbour difference| (target units per 10 days) still read as "
        "locally straight",
    )
    parser.add_argument("--out", default="docs/results/noise_floor.csv")
    args = parser.parse_args()

    rows = []
    for directory in args.series:
        for path in sorted(Path(directory).glob("*.csv.gz")):
            frame = pd.read_csv(path, index_col="date", parse_dates=True)
            if args.target not in frame or "observed" not in frame:
                continue
            y = frame[args.target].where(frame["observed"] > 0).to_numpy(dtype=float)
            prev, mid, nxt = y[:-2], y[1:-1], y[2:]
            ok = np.isfinite(prev) & np.isfinite(mid) & np.isfinite(nxt)
            if not ok.any():
                continue
            dates = frame.index[1:-1][ok]
            rows.append(
                pd.DataFrame(
                    {
                        "site": path.name.split(".")[0],
                        "month": dates.month,
                        "level": mid[ok],
                        "slope": np.abs(nxt[ok] - prev[ok]),
                        "residual": mid[ok] - (prev[ok] + nxt[ok]) / 2,
                    }
                )
            )
    if not rows:
        print("no series with three consecutive clear steps")
        return
    triplets = pd.concat(rows, ignore_index=True)
    flat = triplets[triplets.slope <= args.max_slope]

    def floor(residuals: pd.Series) -> dict[str, float]:
        mad = float(np.median(np.abs(residuals - np.median(residuals))))
        sigma = 1.4826 * mad / np.sqrt(1.5)
        return {
            "sigma": sigma,
            "mae_floor": sigma * np.sqrt(2 / np.pi),
            "n": len(residuals),
        }

    table = []
    pooled = floor(flat.residual)
    table.append({"group": "all", **pooled})
    for low, high in ((0, 1), (1, 3), (3, 99)):
        part = flat[(flat.level >= low) & (flat.level < high)]
        if len(part) >= 50:
            table.append(
                {
                    "group": f"{args.target} {low}-{high if high < 99 else '+'}",
                    **floor(part.residual),
                }
            )
    for month, part in flat.groupby("month"):
        if len(part) >= 50:
            table.append({"group": f"month {month:02d}", **floor(part.residual)})
    result = pd.DataFrame(table)
    print(
        f"{len(triplets)} clear triplets on {triplets.site.nunique()} sites, "
        f"{len(flat)} locally straight (|slope| <= {args.max_slope})\n"
    )
    print(result.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
