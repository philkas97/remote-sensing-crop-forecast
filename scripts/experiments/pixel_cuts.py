"""Cuts of a pixel backtest that `summary.csv` does not hold (ticket P8).

    uv run python scripts/experiments/pixel_cuts.py data/experiments/p8_pixel/pixels.csv

By test season, by forecast date for winter wheat, without the four fields the smoke
runs had scored before the rule was written down, and the difference in rank agreement,
which a forecast cannot win by shrinking towards the field mean.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from remote_sensing_crop_forecast.forecast.pixel_eval import (
    field_bootstrap_gain,
    field_bootstrap_mean,
)

SMOKE_FIELDS = ("002025a3c70f", "0277634fffa4", "02fe3267755b", "0396e382b680")
KEYS = ["field", "season", "label", "crop_key"]
PAIRS = (
    ("pattern_mae", "uniform", "pixel"),
    ("pattern_mae", "zone_map", "pixel"),
    ("pattern_mae", "zone_map", "pixel_lfo"),
    ("mae", "v2_pixel", "pixel_sub"),
    ("pattern_mae", "v2_pixel", "pixel_sub"),
)
RANK_PAIRS = (("pixel", "zone_map"), ("pixel_lfo", "zone_map"), ("pixel_sub", "v2_pixel"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pixels", type=Path)
    args = parser.parse_args()
    results = pd.read_csv(args.pixels)
    wide = results.pivot_table(index=KEYS, columns="method", values=["mae", "pattern_mae", "rank"])
    wide.columns = [f"{metric}:{method}" for metric, method in wide.columns]
    wide = wide.reset_index()
    wheat = wide[wide["crop_key"] == "winter_wheat"]

    _show("without smoke fields", wide[~wide["field"].isin(SMOKE_FIELDS)])
    for season, frame in wide.groupby("season"):
        _show(str(season), frame)
    for label, frame in wheat.groupby("label"):
        _show(f"wheat {label}", frame)
    _show("not wheat", wide[wide["crop_key"] != "winter_wheat"])

    print("\nrank agreement, difference")
    for new, base in RANK_PAIRS:
        frame = wide.assign(d=wide[f"rank:{new}"] - wide[f"rank:{base}"]).dropna(subset=["d"])
        mean, low, high = field_bootstrap_mean(frame, "d")
        print(f"{new} - {base}: {mean:+.3f} [{low:+.3f}, {high:+.3f}], n = {len(frame)}")


def _show(scope: str, frame: pd.DataFrame) -> None:
    for metric, base, new in PAIRS:
        gain, low, high = field_bootstrap_gain(frame, f"{metric}:{base}", f"{metric}:{new}")
        print(
            f"{scope:22}{metric:13}{new:10}vs {base:10}{frame['field'].nunique():4}"
            f"{len(frame):5}{gain:+8.1f} % [{low:+.1f}, {high:+.1f}]"
        )


if __name__ == "__main__":
    main()
