"""Paired CRPS gain of one crop_backtest.py run over another, with a site-season bootstrap.

    uv run python scripts/experiments/compare_crps.py MAIN/windows.csv DEV/windows.csv

For changes that move the band but not the median (`--band-by-lead`), where the MAE
comparison (`v3_compare_backtests.py`) is zero by construction.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

KEYS = ["crop_key", "label", "lat", "lon", "origin"]


def _load(path: str) -> pd.DataFrame:
    w = pd.read_csv(path)
    w = w[w.model == "crop_season"]
    return w.groupby(KEYS)[["crps", "coverage_80"]].mean()


def _gain(m: pd.DataFrame, rng: np.random.Generator) -> tuple[float, float, float]:
    by_unit = m.groupby("unit")[["crps_main", "crps_dev"]].sum()
    units = by_unit.index.to_numpy()
    boot = []
    for _ in range(2000):
        s = by_unit.loc[rng.choice(units, len(units))].sum()
        boot.append(1 - s.crps_dev / s.crps_main)
    point = 1 - m.crps_dev.sum() / m.crps_main.sum()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return 100 * point, 100 * lo, 100 * hi


def main() -> None:
    main_w, dev_w = _load(sys.argv[1]), _load(sys.argv[2])
    m = main_w.join(dev_w, lsuffix="_main", rsuffix="_dev").dropna().reset_index()
    m["season"] = pd.to_datetime(m.origin).dt.year
    m["unit"] = m.lat.astype(str) + "," + m.lon.astype(str) + "," + m.season.astype(str)
    rng = np.random.default_rng(0)
    rows = [("all", len(m), *_gain(m, rng), m.coverage_80_main.mean(), m.coverage_80_dev.mean())]
    for crop, group in m.groupby("crop_key"):
        rows.append(
            (
                crop,
                len(group),
                *_gain(group, rng),
                group.coverage_80_main.mean(),
                group.coverage_80_dev.mean(),
            )
        )
    out = pd.DataFrame(
        rows, columns=["group", "n", "crps_gain_pct", "lo", "hi", "cov_main", "cov_dev"]
    )
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
