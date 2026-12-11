"""Paired comparison of two crop_backtest.py runs: the shipped correction vs. one with dev_anom.

    uv run python scripts/experiments/v3_compare_backtests.py MAIN_WINDOWS.csv DEV_WINDOWS.csv

Both runs score the same test windows (2024-2026, fixed origins). Windows are matched
on (lat, lon, origin, label, crop_key); the gain is 1 - MAE_dev / MAE_main of the
season forecaster (`crop_season`), with a bootstrap over site-seasons, overall, per
season, per origin and per crop. CRPS and band coverage are reported alongside.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

KEYS = ["lat", "lon", "origin", "label", "crop_key"]
MODEL = "crop_season"


def _gain(frame: pd.DataFrame, metric: str, rng: np.random.Generator) -> tuple[float, float, float]:
    units = frame.groupby("unit")[[f"{metric}_main", f"{metric}_dev"]].sum()
    a, b = units[f"{metric}_main"].to_numpy(), units[f"{metric}_dev"].to_numpy()
    draws = rng.integers(0, len(units), (2000, len(units)))
    boot = 1 - b[draws].sum(1) / a[draws].sum(1)
    return (
        100 * (1 - b.sum() / a.sum()),
        100 * np.quantile(boot, 0.025),
        100 * np.quantile(boot, 0.975),
    )


def main() -> None:
    main_path, dev_path = sys.argv[1], sys.argv[2]
    cols = [*KEYS, "mae", "crps", "coverage_80"]
    a = pd.read_csv(main_path).query("model == @MODEL")[cols]
    b = pd.read_csv(dev_path).query("model == @MODEL")[cols]
    for frame in (a, b):
        frame["lat"] = frame["lat"].round(5)
        frame["lon"] = frame["lon"].round(5)
    both = a.merge(b, on=KEYS, suffixes=("_main", "_dev"))
    print(f"matched {len(both)} windows (main {len(a)}, dev {len(b)})")
    both["season"] = pd.to_datetime(both["origin"]).dt.year
    both["unit"] = (
        both["lat"].astype(str) + "," + both["lon"].astype(str) + "/" + both["season"].astype(str)
    )
    rng = np.random.default_rng(0)
    rows = []
    groups = [("all", both)]
    groups += [(f"season {k}", g) for k, g in both.groupby("season")]
    groups += [(f"origin {k}", g) for k, g in both.groupby("label")]
    groups += [(f"crop {k}", g) for k, g in both.groupby("crop_key")]
    for label, part in groups:
        mae = _gain(part, "mae", rng)
        crps = _gain(part, "crps", rng)
        rows.append(
            {
                "group": label,
                "n": len(part),
                "mae_main": part["mae_main"].mean(),
                "mae_dev": part["mae_dev"].mean(),
                "mae_gain_pct": mae[0],
                "lo": mae[1],
                "hi": mae[2],
                "crps_gain_pct": crps[0],
                "cov80_main": part["coverage_80_main"].mean(),
                "cov80_dev": part["coverage_80_dev"].mean(),
            }
        )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    table.to_csv(dev_path.replace("windows.csv", "compare_main.csv"), index=False)


if __name__ == "__main__":
    main()
