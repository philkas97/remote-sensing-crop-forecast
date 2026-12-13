"""Paired comparison of two crop_backtest.py runs: a reference run against a candidate.

    uv run python scripts/experiments/v3_compare_backtests.py MAIN_WINDOWS.csv DEV_WINDOWS.csv
    uv run python scripts/experiments/v3_compare_backtests.py MAIN.csv DEV.csv --named-origins

Both runs score the same test windows (2024-2026). Windows are matched on (lat, lon,
origin, label, crop_key); the gain is 1 - MAE_dev / MAE_main of the season forecaster
(`crop_season`), with a bootstrap over field-seasons, overall, per season and per crop
(`evaluate.paired_comparison`). CRPS and band coverage are reported alongside.
`--named-origins` keeps only the crops' named origins, the guard for a run on every
grid origin against v2 (ADR-0014). Writes `compare_main.csv` (or
`compare_named.csv`) next to DEV's windows, or to `--out`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from remote_sensing_crop_forecast.forecast.evaluate import named_origins, paired_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("main", help="windows.csv of the reference run")
    parser.add_argument("dev", help="windows.csv of the candidate run")
    parser.add_argument("--main-model", default="crop_season")
    parser.add_argument("--dev-model", default="crop_season")
    parser.add_argument("--named-origins", action="store_true")
    parser.add_argument("--out", default="", help="where the table goes (default: next to DEV)")
    args = parser.parse_args()

    frames = []
    for path, model in ((args.main, args.main_model), (args.dev, args.dev_model)):
        frame = pd.read_csv(path)
        frame = frame[(frame["model"] == model) & (frame["target"] == "lai")]
        frames.append(named_origins(frame) if args.named_origins else frame)
    main_frame, dev_frame = frames
    table = paired_comparison(main_frame, dev_frame)
    print(f"matched {table.loc[0, 'n']} windows (main {len(main_frame)}, dev {len(dev_frame)})")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    name = "compare_named.csv" if args.named_origins else "compare_main.csv"
    table.to_csv(args.out or Path(args.dev).with_name(name), index=False)


if __name__ == "__main__":
    main()
