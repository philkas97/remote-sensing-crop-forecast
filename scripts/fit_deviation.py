"""Fit the deviation model on every season and write it into a season model file (P8).

    nice -n 10 uv run --extra train python scripts/fit_deviation.py \
        --pixels data/pixels/wheat --sites data/wheat \
        --model src/remote_sensing_crop_forecast/forecast/crop_season_model.json \
        --model-out data/experiments/pixel_deviation/model.json

An experiment's code, not a step of the release: the shipped forecast map runs the season
model on every pixel and reads no deviation part (ADR-0016), so do not write one into the
packaged model file. This is the refit the split of ADR-0013 would have shipped with: the
same rows, sample and settings `pixel_backtest.py` scored, with the test seasons added.
The field forecast in the file is left as it is.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from pixel_backtest import _fit, _load, _training_rows

from remote_sensing_crop_forecast.forecast.deviation_model import DEFAULT_PIXELS_PER_FIELD
from remote_sensing_crop_forecast.forecast.season_model import CropSeasonModel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pixels", nargs="+", type=Path, required=True)
    parser.add_argument("--sites", nargs="+", type=Path, required=True)
    parser.add_argument("--years", type=int, nargs="+", default=list(range(2019, 2027)))
    parser.add_argument("--pixels-per-field", type=int, default=DEFAULT_PIXELS_PER_FIELD)
    parser.add_argument("--model", type=Path, required=True, help="season model file to extend")
    parser.add_argument("--model-out", type=Path, required=True)
    args = parser.parse_args()
    if len(args.pixels) != len(args.sites):
        parser.error("--pixels and --sites must name the same directories, in order")

    model = CropSeasonModel.load(args.model)
    training = _training_rows(_load(args.pixels, args.sites), args.years, args.pixels_per_field)
    model.deviation = _fit(training, args.pixels_per_field)
    model.save(args.model_out)
    print(f"wrote {args.model_out} with a deviation part from {args.years[0]}-{args.years[-1]}")


if __name__ == "__main__":
    main()
