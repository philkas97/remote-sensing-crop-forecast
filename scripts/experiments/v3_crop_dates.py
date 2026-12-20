"""v3 practical T8: crop dates (peak, maturity, harvest) from every origin, in days.

    # 1. fans (heavy: TiRex-2, ~1 h per season set on MPS; evenings and weekends)
    nice -n 10 uv run --extra train --extra forecast python \\
        scripts/experiments/v3_crop_dates.py fans --seasons fit --device mps
    nice -n 10 uv run --extra train --extra forecast python \\
        scripts/experiments/v3_crop_dates.py fans --seasons test --device mps
    # 2. dates and their errors (light)
    uv run python scripts/experiments/v3_crop_dates.py dates --seasons fit
    uv run python scripts/experiments/v3_crop_dates.py dates --seasons test
    # 3. T16: the harvest range on out-of-fold fans of the fit seasons (light)
    uv run python scripts/experiments/v3_crop_dates.py choose --seasons fit
    # 4. T16: the batch against the field outlook itself on drawn windows (~3 min)
    uv run --extra forecast python scripts/experiments/v3_crop_dates.py check \\
        --seasons test --device mps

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

**choose** (T16) reads the dates off fans of the fit seasons that are out of fold: T3's
rows (`v3_band.py`, `data/experiments/v3_band/fit.npz`), each season forecast with
calendars and trees fitted without it, the band scaled as v2 ships it. It takes the
narrowest edge pair that holds 80 % of the harvests still ahead
(`docs/research/v3-experiments.md`, T16, fixed before the run).

**check** (T16) draws `--n` windows per seed and runs `field_outlook` itself on each, to
show that the dates read off the batched fans are the ones the outlook gives. A cut is
the only event that restarts a forecast since T17, and grassland has no crop dates, so
the two should agree on every window.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.forecast.correction import (
    apply_correction,
    step_band_scale,
    window_covariates,
)
from remote_sensing_crop_forecast.forecast.crop_dates import (
    RANGE_LEVELS,
    crop_dates_as_of,
    date_names,
    observed_crop_dates,
)
from remote_sensing_crop_forecast.forecast.crops import CROP_CALENDARS
from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow
from remote_sensing_crop_forecast.forecast.evaluate import (
    crop_date_errors,
    load_origin_windows,
    require_as_of,
)
from remote_sensing_crop_forecast.forecast.events import season_start
from remote_sensing_crop_forecast.forecast.features import FeatureSpec
from remote_sensing_crop_forecast.forecast.field_outlook import (
    AlertRule,
    FieldSeries,
    OutlookSettings,
    field_outlook,
)
from remote_sensing_crop_forecast.forecast.metrics import QUANTILE_LEVELS
from remote_sensing_crop_forecast.forecast.quality import as_of as known_as_of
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
    parser.add_argument("phase", choices=["fans", "dates", "choose", "check"])
    parser.add_argument("--seasons", choices=list(SEASONS), required=True)
    parser.add_argument("--sites", nargs="+", default=DEFAULT_SITES)
    parser.add_argument("--crops", nargs="+", default=list(CROP_CALENDARS))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--levels", type=float, nargs="*", default=[])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out-dir", default=str(OUT))
    parser.add_argument("--band-dir", default="data/experiments/v3_band", help="choose: T3's rows")
    parser.add_argument("--n", type=int, default=300, help="check: windows drawn")
    parser.add_argument("--seed", type=int, default=20261219)
    args = parser.parse_args()
    out = Path(args.out_dir) / args.seasons
    out.mkdir(parents=True, exist_ok=True)
    {"fans": fans, "dates": dates, "choose": choose, "check": check}[args.phase](args, out)


# -- fans -------------------------------------------------------------------------------


def fans(args: argparse.Namespace, out: Path) -> None:
    from remote_sensing_crop_forecast.forecast.tirex import TiRexForecaster

    model = CropSeasonModel.load(args.model)
    forecaster = CropSeasonForecaster(model, TiRexForecaster(device=args.device))
    calendar = CropSeasonForecaster(model, None)
    datasets = [(Path(d) / "series", _sites(Path(d))) for d in args.sites]
    for series_dir, _ in datasets:
        require_as_of(series_dir)
    for key in args.crops:
        if key not in model.profiles or (out / f"{key}.npz").exists():
            continue
        started = time.time()
        windows = _windows(datasets, key, SEASONS[args.seasons])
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
        meta, seasons = _meta_and_seasons(windows, CROP_CALENDARS[key].autumn_sown)
        np.savez_compressed(out / f"{key}.npz", model=model_fans, calendar=calendar_fans)
        meta.to_csv(out / f"{key}_windows.csv", index=False)
        with (out / f"{key}_seasons.pkl").open("wb") as handle:
            pickle.dump(seasons, handle)
        print(f"{key}: {len(windows)} windows in {time.time() - started:.0f} s", flush=True)


def _windows(
    datasets: list[tuple[Path, list[SampleSite]]], key: str, years: list[int]
) -> list[ForecastWindow]:
    """The crop's windows of `years` on every grid origin, as `crop_backtest.py` has them."""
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
    cal = CROP_CALENDARS[key]
    windows: list[ForecastWindow] = []
    for series_dir, sites in datasets:
        windows += load_origin_windows(
            series_dir,
            sites,
            spec,
            years=years,
            origins=cal.origins,
            horizon_end=cal.horizon_end,
            snar_codes=cal.snar_codes,
            every_step=True,
        )
    return windows


#: A field-season's grid, its LAI judged with the whole record (the truth), and as known at
#: each step's end (what a forecast date read).
Season = tuple[list[date], np.ndarray, np.ndarray]


def _meta_and_seasons(windows: list, autumn_sown: bool) -> tuple[pd.DataFrame, dict[str, Season]]:
    """Per window its field-season and as-of date; per field-season its observed LAI
    from the season start to the horizon end (NaN where no clear scene)."""
    rows = []
    seasons: dict[str, Season] = {}
    for window in windows:
        n = window.context_length
        stamps = [t.date() for t in window.timestamps]
        as_of = stamps[n - 1]
        unit = _unit(window)
        if unit not in seasons:
            # Every window of a field-season ends on the same horizon end and reaches
            # back past the season start: any one of them holds the whole season.
            first = season_start(as_of, autumn_sown)
            assert window.record is not None  # `require_as_of`
            keep = [i for i, day in enumerate(stamps) if day >= first]
            values, known = window.record[:, keep]
            seasons[unit] = ([stamps[i] for i in keep], values, known)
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


def _unit(window: ForecastWindow) -> str:
    """The window's field-season: its place and harvest year."""
    return f"{window.latitude:.5f},{window.longitude:.5f}/{window.timestamps[-1].year}"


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
        seasons: dict[str, Season] = pickle.load(handle)

    truths = {
        unit: {d.name: d.expected for d in observed_crop_dates(days, values, profile)}
        for unit, (days, values, _) in seasons.items()
    }
    rows = []
    for i, window in enumerate(meta.itertuples(index=False)):
        days, values, known = seasons[window.unit]
        as_of = window.as_of.date()
        k = days.index(as_of) + 1 if as_of in days else sum(day <= as_of for day in days)
        h = int(window.horizon)
        ahead = days[k : k + h]
        seen = known_as_of(values[:k], known[:k])
        read = {}
        for name, fans_of in (("model", model_fans), ("calendar", calendar_fans)):
            fan = fans_of[i, :, : len(ahead)].astype(float)
            if not np.isfinite(fan).all():
                read[name] = {}
                continue
            found = crop_dates_as_of(days[:k], seen, profile, ahead, fan, range_levels=levels)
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


# -- choose (T16) -----------------------------------------------------------------------

#: The harvest range's candidate edge pairs, narrowest first (upper quantile level).
HARVEST_LEVELS = (0.7, 0.8, 0.9)
#: The share of true harvests the range is meant to hold.
INTENDED = 0.8


def choose(args: argparse.Namespace, out: Path) -> None:
    if args.seasons != "fit":
        raise SystemExit("the range is chosen on the fit seasons only")
    model = CropSeasonModel.load(args.model)
    band = Path(args.band_dir)
    stored = np.load(band / "fit.npz")
    window, lead, fan = stored["window"], stored["lead"], stored["fan"]
    shift = np.load(band / "fit_shift.npy")
    meta = pd.read_csv(band / "fit_windows.csv", parse_dates=["origin"])
    starts = np.searchsorted(window, meta["window"].to_numpy())
    rows = []
    for key, part in meta.groupby("crop_key"):
        if key not in args.crops or "harvest" not in date_names(model.profiles[str(key)]):
            continue
        with (out / f"{key}_seasons.pkl").open("rb") as handle:
            seasons = pickle.load(handle)
        profile = model.profiles[str(key)]
        unknown = 0
        for w in part.itertuples(index=False):
            unit = f"{w.lat:.5f},{w.lon:.5f}/{w.origin.year}"
            if unit not in seasons:
                unknown += 1
                continue
            days, values, known = seasons[unit]
            steps = slice(starts[w.window], starts[w.window] + w.horizon_steps)
            scale = step_band_scale(model.band_scales.get(str(key), 1.0), lead[steps])
            own = np.maximum(apply_correction(fan[steps].T, shift[steps], scale), 0.0)
            origin = w.origin.date()
            k = sum(day < origin for day in days)
            ahead = days[k : k + w.horizon_steps]
            truth = {d.name: d.expected for d in observed_crop_dates(days, values, profile)}
            for level in HARVEST_LEVELS:
                found = {
                    d.name: d
                    for d in crop_dates_as_of(
                        days[:k],
                        known_as_of(values[:k], known[:k]),
                        profile,
                        ahead,
                        own[:, : len(ahead)],
                        range_levels=dict.fromkeys(RANGE_LEVELS, level),
                    )
                }
                for name, day in truth.items():
                    if name in found and day >= origin:
                        rows.append(
                            {
                                "crop_key": key,
                                "season": w.origin.year,
                                "unit": unit,
                                "date": name,
                                "level": level,
                                "held": found[name].earliest <= day <= found[name].latest,
                                "width_days": (found[name].latest - found[name].earliest).days,
                                "error_days": (found[name].expected - day).days,
                            }
                        )
        print(f"{key}: {len(part)} windows, {unknown} without a stored season", flush=True)
    frame = pd.DataFrame(rows)
    for name, by in (("pooled", []), ("season", ["season"]), ("crop", ["crop_key"])):
        table = (
            frame.groupby(["date", "level", *by])
            .agg(
                n=("held", "size"),
                field_seasons=("unit", "nunique"),
                coverage=("held", "mean"),
                width_days=("width_days", "mean"),
                bias_days=("error_days", "mean"),
            )
            .reset_index()
        )
        table.to_csv(out / f"range_choice_{name}.csv", index=False)
        print("\n" + table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    harvest = frame[frame["date"] == "harvest"].groupby("level")["held"].mean()
    holding = [level for level in HARVEST_LEVELS if harvest[level] >= INTENDED]
    chosen = holding[0] if holding else HARVEST_LEVELS[-1]
    print(f"\nchosen on the fit seasons, out of fold: harvest {chosen}")


# -- check (T16) ------------------------------------------------------------------------


def check(args: argparse.Namespace, out: Path) -> None:
    """The field outlook itself on drawn windows, against the batch's stored fans."""
    from remote_sensing_crop_forecast.forecast.tirex import TiRexForecaster

    model = CropSeasonModel.load(args.model)
    tirex = TiRexForecaster(device=args.device)
    datasets = [(Path(d) / "series", _sites(Path(d))) for d in args.sites]
    # The alert asks for a forecast as of every earlier scene and has no bearing on the
    # dates: a count no season reaches leaves it off.
    settings = OutlookSettings(alert=AlertRule(count=10_000))
    metas = {
        key: pd.read_csv(out / f"{key}_windows.csv")
        for key in args.crops
        if (out / f"{key}.npz").exists() and date_names(model.profiles[key])
    }
    pool = [(key, i) for key, meta in metas.items() for i in range(len(meta))]
    rng = np.random.default_rng(args.seed)
    drawn = [pool[i] for i in sorted(rng.choice(len(pool), min(args.n, len(pool)), False))]
    started = time.time()
    rows = []
    for key in sorted({key for key, _ in drawn}):
        # By place and as-of date: the crop's SNAR codes may have grown since (T17).
        windows = {
            (_unit(w), str(w.timestamps[w.context_length - 1].date())): w
            for w in _windows(datasets, key, SEASONS[args.seasons])
        }
        with np.load(out / f"{key}.npz") as stored:
            fans_of = stored["model"]
        profile = model.profiles[key]
        for i in (i for k, i in drawn if k == key):
            at = metas[key].iloc[i]
            window = windows[(at["unit"], at["as_of"])]
            n, h = window.context_length, window.horizon
            days = [stamp.date() for stamp in window.timestamps]
            values = np.where(window.observed_context > 0, window.target_context[0], np.nan)
            series = FieldSeries(
                dates=days[:n],
                values=values.tolist(),
                covariates=window.past_context,
                covariate_names=window.past_covariate_names,
                latitude=window.latitude,
                longitude=window.longitude,
            )
            stored_fan = fans_of[i, :, :h].astype(float)
            batch = crop_dates_as_of(days[:n], values, profile, days[n:], stored_fan)
            # On the backtest's steps, and on the outlook's own: it rounds up to the
            # season end where the windows stop at the last grid step before it.
            for steps, horizon in (("backtest", h), ("own", None)):
                outlook = field_outlook(
                    series,
                    window.snar_code,
                    model,
                    days[n - 1],
                    crop_history=window.crop_history,
                    settings=dataclasses.replace(settings, horizon=horizon),
                    tirex=tirex,
                )
                shared = min(h, outlook.fan.shape[1])
                gap = np.abs(outlook.fan[:, :shared] - stored_fan[:, :shared])
                expected = {d.name: d.expected for d in batch}
                rows.append(
                    {
                        "crop_key": key,
                        "unit": at["unit"],
                        "origin": days[n],
                        "steps": steps,
                        "events": "+".join(event.type for event in outlook.events) or "none",
                        "same_dates": batch == outlook.crop_dates,
                        "same_expected": expected
                        == {d.name: d.expected for d in outlook.crop_dates},
                        "extra_steps": outlook.fan.shape[1] - h,
                        "largest_fan_gap": float(gap.max()) if gap.size else 0.0,
                    }
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "outlook_check.csv", index=False)
    table = frame.groupby(["steps", "events"]).agg(
        n=("same_dates", "size"),
        same_dates=("same_dates", "sum"),
        same_expected=("same_expected", "sum"),
        largest_fan_gap=("largest_fan_gap", "max"),
    )
    print(table.to_string(float_format=lambda v: f"{v:.2g}"))
    print(f"{len(drawn)} windows in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
