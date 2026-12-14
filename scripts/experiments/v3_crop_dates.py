"""v3 practical T8: crop dates (peak, maturity, harvest) from every origin, in days.

    # 1. fans (heavy: TiRex-2, ~1 h per season set on MPS; evenings and weekends)
    nice -n 10 uv run --extra train --extra forecast python \\
        scripts/experiments/v3_crop_dates.py fans --seasons fit --device mps
    nice -n 10 uv run --extra train --extra forecast python \\
        scripts/experiments/v3_crop_dates.py fans --seasons test --device mps
    # 2. dates and their errors (light)
    uv run python scripts/experiments/v3_crop_dates.py dates --seasons fit
    uv run python scripts/experiments/v3_crop_dates.py dates --seasons test

**fans** forecasts every all-origin window (`--all-origins` in `crop_backtest.py`, the
same windows as the T2 run `v3_anyday`) of the fit seasons 2019-2023 or the test
seasons 2024-2026 with the shipped v2 fit (`crop_season_extra/scored_model.json`,
fitted on the fit seasons) and with the anchored calendar alone, and stores both fans
and each field-season's observed series under `data/experiments/v3_crop_dates/`.
The fans are batched by horizon as in the backtest: through `field_outlook` one window
at a time the 75 000 windows would take ten hours. They are the fans the T2 run scored
(no restart after an event: that is T7's question).

**dates** reads the crop dates off every fan with the field outlook's own reader
(`crop_dates.crop_dates_as_of`: the events of the season so far, a failed stand
hidden, then the dates), the truth off the whole observed season with the same reader
(`crop_dates.observed_crop_dates`), and scores both forecasts against it per crop,
date and lead (`evaluate.crop_date_errors`). `--levels` reads every date's range from
each candidate edge pair (0.9: the 10 % and 90 % edges, 0.7: the 30 % and 70 %): on the
fit seasons only, to choose `crop_dates.RANGE_LEVELS` before the test seasons are
read.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.forecast.correction import window_covariates
from remote_sensing_crop_forecast.forecast.crop_dates import (
    RANGE_LEVELS,
    crop_dates_as_of,
    observed_crop_dates,
)
from remote_sensing_crop_forecast.forecast.crops import CROP_CALENDARS
from remote_sensing_crop_forecast.forecast.evaluate import crop_date_errors, load_origin_windows
from remote_sensing_crop_forecast.forecast.events import season_start
from remote_sensing_crop_forecast.forecast.features import FeatureSpec
from remote_sensing_crop_forecast.forecast.metrics import QUANTILE_LEVELS
from remote_sensing_crop_forecast.forecast.season_model import (
    CropSeasonForecaster,
    CropSeasonModel,
)
from remote_sensing_crop_forecast.sampling import SampleSite

DEFAULT_SITES = [
    "data/sites",
    "data/wheat",
    "data/extra_legume",
    "data/extra_oilseed",
    "data/extra_root_crop",
    "data/extra_spring_cereal",
]
SEASONS = {"fit": [2019, 2020, 2021, 2022, 2023], "test": [2024, 2025, 2026]}
MODEL = "data/experiments/crop_season_extra/scored_model.json"
OUT = Path("data/experiments/v3_crop_dates")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["fans", "dates"])
    parser.add_argument("--seasons", choices=list(SEASONS), required=True)
    parser.add_argument("--sites", nargs="+", default=DEFAULT_SITES)
    parser.add_argument("--crops", nargs="+", default=list(CROP_CALENDARS))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--levels", type=float, nargs="*", default=[])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out-dir", default=str(OUT))
    args = parser.parse_args()
    out = Path(args.out_dir) / args.seasons
    out.mkdir(parents=True, exist_ok=True)
    if args.phase == "fans":
        fans(args, out)
    else:
        dates(args, out)


# -- fans -------------------------------------------------------------------------------


def fans(args: argparse.Namespace, out: Path) -> None:
    from remote_sensing_crop_forecast.forecast.tirex import TiRexForecaster

    model = CropSeasonModel.load(args.model)
    forecaster = CropSeasonForecaster(model, TiRexForecaster(device=args.device))
    calendar = CropSeasonForecaster(model, None)
    spec = FeatureSpec(
        targets=("lai",),
        past_covariates=window_covariates(()),
        future_covariates=(),
        freq="5D",
        context_length=460,
        horizon=1,
        interpolate_targets=True,
        min_observed_fraction=0.15,
    )
    datasets = [(Path(d) / "series", _sites(Path(d))) for d in args.sites]
    for key in args.crops:
        if key not in model.profiles or (out / f"{key}.npz").exists():
            continue
        started = time.time()
        cal = CROP_CALENDARS[key]
        windows = []
        for series_dir, sites in datasets:
            windows += load_origin_windows(
                series_dir,
                sites,
                spec,
                years=SEASONS[args.seasons],
                origins=cal.origins,
                horizon_end=cal.horizon_end,
                snar_codes=cal.snar_codes,
                every_step=True,
            )
        if not windows:
            continue
        order = sorted(range(len(windows)), key=lambda i: windows[i].horizon)
        width = max(w.horizon for w in windows)
        model_fans = np.full((len(windows), len(QUANTILE_LEVELS), width), np.nan, np.float32)
        calendar_fans = np.full_like(model_fans, np.nan)
        for start in range(0, len(order), args.batch_size):
            chunk = order[start : start + args.batch_size]
            batch = [windows[i] for i in chunk]
            for i, fan_m, fan_c in zip(
                chunk, forecaster.predict_batch(batch), calendar.predict_batch(batch), strict=True
            ):
                h = windows[i].horizon
                if fan_m is not None:
                    model_fans[i, :, :h] = fan_m[0]
                if fan_c is not None:
                    calendar_fans[i, :, :h] = fan_c[0]
        meta, seasons = _meta_and_seasons(windows, cal.autumn_sown)
        np.savez_compressed(out / f"{key}.npz", model=model_fans, calendar=calendar_fans)
        meta.to_csv(out / f"{key}_windows.csv", index=False)
        with (out / f"{key}_seasons.pkl").open("wb") as handle:
            pickle.dump(seasons, handle)
        print(f"{key}: {len(windows)} windows in {time.time() - started:.0f} s", flush=True)


def _meta_and_seasons(
    windows: list, autumn_sown: bool
) -> tuple[pd.DataFrame, dict[str, tuple[list[date], np.ndarray]]]:
    """Per window its field-season and as-of date; per field-season its observed LAI
    from the season start to the horizon end (NaN where no clear scene)."""
    rows = []
    seasons: dict[str, tuple[list[date], np.ndarray]] = {}
    for window in windows:
        n = window.context_length
        stamps = [t.date() for t in window.timestamps]
        as_of = stamps[n - 1]
        unit = f"{window.latitude:.5f},{window.longitude:.5f}/{stamps[-1].year}"
        if unit not in seasons:
            # Every window of a field-season ends on the same horizon end and reaches
            # back past the season start: any one of them holds the whole season.
            first = season_start(as_of, autumn_sown)
            context = np.where(window.observed_context > 0, window.target_context[0], np.nan)
            values = np.concatenate([context, window.target_horizon[0]]).astype(float)
            keep = [i for i, day in enumerate(stamps) if day >= first]
            seasons[unit] = ([stamps[i] for i in keep], values[keep])
        rows.append(
            {
                "unit": unit,
                "lat": window.latitude,
                "lon": window.longitude,
                "label": window.label,
                "as_of": as_of,
                "origin": stamps[n],
                "horizon": window.horizon,
            }
        )
    return pd.DataFrame(rows), seasons


def _sites(directory: Path) -> list[SampleSite]:
    return [SampleSite(**json.loads(line)) for line in (directory / "sites.jsonl").open()]


# -- dates ------------------------------------------------------------------------------


def dates(args: argparse.Namespace, out: Path) -> None:
    crops = [key for key in args.crops if (out / f"{key}.npz").exists()]
    # Each candidate level for every date at once; none: the shipped RANGE_LEVELS.
    candidates = [{name: level for name in RANGE_LEVELS} for level in args.levels]
    jobs = [(key, str(out), args.model, levels) for key in crops for levels in candidates or [None]]
    with ProcessPoolExecutor(args.workers) as pool:
        frames = list(pool.map(_crop_rows, jobs))
    rows = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    rows.to_csv(out / "dates.csv", index=False)
    tables = []
    for level, part in rows.groupby("level"):
        table = crop_date_errors(part).assign(level=level)
        tables.append(table)
    errors = pd.concat(tables, ignore_index=True)
    errors.to_csv(out / "errors.csv", index=False)
    ahead = errors[errors["lead"] == "ahead"]
    print(ahead.to_string(index=False, float_format=lambda v: f"{v:.2f}"))


def _crop_rows(job: tuple[str, str, str, dict[str, float] | None]) -> pd.DataFrame:
    key, out_dir, model_file, candidate = job
    levels = candidate or dict(RANGE_LEVELS)
    level = "shipped" if candidate is None else str(candidate["peak"])
    out = Path(out_dir)
    started = time.time()
    profile = CropSeasonModel.load(model_file).profiles[key]
    meta = pd.read_csv(out / f"{key}_windows.csv", parse_dates=["as_of", "origin"])
    with np.load(out / f"{key}.npz") as stored:
        model_fans, calendar_fans = stored["model"], stored["calendar"]
    with (out / f"{key}_seasons.pkl").open("rb") as handle:
        seasons: dict[str, tuple[list[date], np.ndarray]] = pickle.load(handle)

    truths = {
        unit: {d.name: d.expected for d in observed_crop_dates(days, values, profile)}
        for unit, (days, values) in seasons.items()
    }
    rows = []
    for i, window in enumerate(meta.itertuples(index=False)):
        days, values = seasons[window.unit]
        as_of = window.as_of.date()
        k = days.index(as_of) + 1 if as_of in days else sum(day <= as_of for day in days)
        h = int(window.horizon)
        ahead = days[k : k + h]
        read = {}
        for name, fans_of in (("model", model_fans), ("calendar", calendar_fans)):
            fan = fans_of[i, :, : len(ahead)].astype(float)
            if not np.isfinite(fan).all():
                read[name] = {}
                continue
            found = crop_dates_as_of(days[:k], values[:k], profile, ahead, fan, range_levels=levels)
            read[name] = {d.name: d for d in found}
        truth = truths[window.unit]
        for name in sorted(set(truth) | set(read["model"]) | set(read["calendar"])):
            model_date = read["model"].get(name)
            calendar_date = read["calendar"].get(name)
            rows.append(
                {
                    "crop_key": key,
                    "date": name,
                    "unit": window.unit,
                    "lat": window.lat,
                    "lon": window.lon,
                    "label": window.label,
                    "origin": window.origin,
                    "truth": truth.get(name),
                    "model": None if model_date is None else model_date.expected,
                    "earliest": None if model_date is None else model_date.earliest,
                    "latest": None if model_date is None else model_date.latest,
                    "calendar": None if calendar_date is None else calendar_date.expected,
                    "level": level,
                }
            )
    frame = pd.DataFrame(rows)
    if frame.empty:  # grassland: no crop dates
        return frame
    for column in ("origin", "truth", "model", "earliest", "latest", "calendar"):
        frame[column] = pd.to_datetime(frame[column])
    print(f"{key} (levels {level}): {len(meta)} windows in {time.time() - started:.0f} s")
    return frame


if __name__ == "__main__":
    main()
