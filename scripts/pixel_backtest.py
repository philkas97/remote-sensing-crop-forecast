"""Backtest the pixel forecast: field forecast x (1 + deviation) (ADR-0013, ticket P6).

    uv run --extra train --extra forecast python scripts/pixel_backtest.py --device mps \
        --pixels data/pixels/sites data/pixels/wheat --sites data/sites data/wheat \
        --field-model data/experiments/pixel_fields/scored_model.json \
        --v2-model data/experiments/crop_season_extra/scored_model.json \
        --out-dir data/experiments/pixel_backtest

1. The deviation model is fitted on the fit seasons: at most `--pixels-per-field`
   interior pixels per field and season, every field-season weighing the same.
2. On the test seasons, per field and forecast date:
   * the field forecast: `--field-model` (the v2 model fitted on field-mean curves of the
     fit seasons, `crop_backtest.py` on `build_field_means.py` output) on the
     field-mean window, its median;
   * every interior pixel: field forecast x (1 + deviation), and three baselines with
     the same field forecast: the uniform field (no deviation), the zone map of
     earlier seasons, the departure of the last 30 days carried forward;
   * scored on every observed pixel and step: level (MAE) and pattern
     (`pixel_eval.score_pixels`).
3. The v2 reference: `--v2-model` (fitted on single-pixel sites, fit seasons only) on
   each pixel's own curve, for at most `--v2-pixels-per-field` pixels per field and
   season; the pixel forecast is scored on the same pixels beside it.

4. The overfitting checks (ticket P8), scored on the same test cases beside it:
   * `pixel_1`: the deviation model fitted on one pixel per field and season
     (`--compare-pixels-per-field`) instead of 50, on the same fields;
   * `pixel_lfo`: leave-field-out, `--leave-field-out` folds of fields; each field's
     test seasons are forecast by a model that never saw that field in any season;
   * the gap between fit and test: the deviation error (`dev_mae`, relative to the
     field mean) on the rows each model was fitted on against the test seasons.

Curves are read as the season model was fitted on: despiked per pixel, contexts with
scenes up to the forecast date and truths with the whole record (`quality.as_of`), and a
reading counts for the season of the crop in the ground (`pixel_series.season_of`). Both
models passed in must have been fitted on series with `*_as_of` columns, and the field
means built by the same code.

Writes `pixels.csv` (one row per field, season, date and method), `summary.csv`
(gains with bootstrap intervals over fields), `levels.csv` (each method's mean error,
every field weighing the same) and `gap.csv` (fit against test).
"""

from __future__ import annotations

import argparse
import dataclasses
import time
from collections import defaultdict
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.forecast.correction import window_covariates
from remote_sensing_crop_forecast.forecast.crops import CropCalendar, calendar_for
from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow, windows_at_origins
from remote_sensing_crop_forecast.forecast.deviation import (
    CROP_INDEX,
    DEVIATION_FEATURES,
    DeviationRows,
    deviation_rows,
    pixel_matrix,
    zone_map_forecast,
)
from remote_sensing_crop_forecast.forecast.deviation_model import (
    DEFAULT_PIXELS_PER_FIELD,
    DeviationModel,
    field_folds,
    field_weights,
    sample_pixels,
)
from remote_sensing_crop_forecast.forecast.features import FeatureSpec
from remote_sensing_crop_forecast.forecast.metrics import MEDIAN_INDEX
from remote_sensing_crop_forecast.forecast.pixel_eval import (
    combine,
    field_bootstrap_gain,
    field_bootstrap_mean,
    prior_contrast,
    score_pixels,
    zone_scores,
)
from remote_sensing_crop_forecast.forecast.pixel_series import field_mean_frame, pixel_frames
from remote_sensing_crop_forecast.forecast.season_model import (
    CropSeasonForecaster,
    CropSeasonModel,
)
from remote_sensing_crop_forecast.pixels import PixelField

DEV_RECENT = DEVIATION_FEATURES.index("dev_recent")
STANDING = DEVIATION_FEATURES.index("standing")


@dataclasses.dataclass
class Site:
    field: PixelField
    point: pd.DataFrame
    field_frame: pd.DataFrame


@dataclasses.dataclass
class Training:
    """The deviation model's rows on the fit seasons, with the field-season of each."""

    X: np.ndarray
    y: np.ndarray
    #: `site_id/season`: the unit every row is weighted by.
    group: np.ndarray
    field: np.ndarray

    def subset(self, keep: np.ndarray) -> Training:
        return Training(self.X[keep], self.y[keep], self.group[keep], self.field[keep])


#: A deviation model per field: the same for all, or one that never saw the field.
ModelFor = Callable[[str], DeviationModel]


@dataclasses.dataclass
class Case:
    """One field, season and forecast date on the test seasons."""

    site: Site
    season: int
    label: str
    origin: date
    horizon_end: date
    crop: str
    window: ForecastWindow


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pixels", nargs="+", type=Path, required=True)
    parser.add_argument("--sites", nargs="+", type=Path, required=True)
    parser.add_argument("--field-model", type=Path, required=True)
    parser.add_argument("--v2-model", type=Path, default=None)
    parser.add_argument("--fit-years", type=int, nargs="+", default=[2019, 2020, 2021, 2022, 2023])
    parser.add_argument("--test-years", type=int, nargs="+", default=[2024, 2025, 2026])
    parser.add_argument("--pixels-per-field", type=int, default=DEFAULT_PIXELS_PER_FIELD)
    parser.add_argument("--v2-pixels-per-field", type=int, default=DEFAULT_PIXELS_PER_FIELD)
    parser.add_argument(
        "--compare-pixels-per-field",
        type=int,
        default=1,
        help="also fit on this many pixels per field (method pixel_<n>); 0 to skip",
    )
    parser.add_argument(
        "--leave-field-out",
        type=int,
        default=5,
        help="folds of fields for the leave-field-out check (pixel_lfo); 0 to skip",
    )
    parser.add_argument("--context", type=int, default=460)
    parser.add_argument("--min-observed", type=float, default=0.15)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if len(args.pixels) != len(args.sites):
        parser.error("--pixels and --sites must name the same directories, in order")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    field_model = CropSeasonModel.load(args.field_model)
    groups = field_model.correction.groups if field_model.correction is not None else ()
    spec = FeatureSpec(
        targets=("lai",),
        past_covariates=window_covariates(groups),
        future_covariates=(),
        freq="5D",
        context_length=args.context,
        horizon=1,
        interpolate_targets=True,
        min_observed_fraction=args.min_observed,
    )
    sites = _load(args.pixels, args.sites)
    print(f"{len(sites)} fields in the pixel store", flush=True)

    started = time.time()
    training = _training_rows(sites, args.fit_years, args.pixels_per_field)
    model = _fit(training, args.pixels_per_field)
    models: dict[str, ModelFor] = {"pixel": lambda _: model}
    fitted_on = {"pixel": training}
    if args.compare_pixels_per_field > 0:
        cap = args.compare_pixels_per_field
        few = _training_rows(sites, args.fit_years, cap)
        few_model = _fit(few, cap)
        models[f"pixel_{cap}"] = lambda _: few_model
        fitted_on[f"pixel_{cap}"] = few
    if args.leave_field_out > 1:
        folds = field_folds([site.field.site_id for site in sites], k=args.leave_field_out)
        row_fold = np.array([folds[f] for f in training.field])
        by_fold = {
            k: _fit(training.subset(row_fold != k), args.pixels_per_field)
            for k in range(args.leave_field_out)
        }
        models["pixel_lfo"] = lambda field: by_fold[folds[field]]
    print(f"deviation models {sorted(models)} fitted in {time.time() - started:.0f} s", flush=True)

    from remote_sensing_crop_forecast.forecast.tirex import TiRexForecaster

    tirex = TiRexForecaster(device=args.device)
    field_forecaster = CropSeasonForecaster(field_model, tirex)
    cases = _test_cases(sites, args.test_years, spec)
    medians = _medians(field_forecaster, [case.window for case in cases], args.batch_size)
    print(f"{len(cases)} field forecasts on the test seasons", flush=True)

    v2 = None
    if args.v2_model is not None and args.v2_pixels_per_field > 0:
        v2 = CropSeasonForecaster(CropSeasonModel.load(args.v2_model), tirex)

    rows: list[dict[str, Any]] = []
    for case, median in zip(cases, medians, strict=True):
        if median is None:
            continue
        rows.extend(_score_case(case, median, models, spec, v2, args))
    results = pd.DataFrame(rows)
    results.to_csv(args.out_dir / "pixels.csv", index=False)
    summary = _summary(results)
    summary.to_csv(args.out_dir / "summary.csv", index=False)
    levels = _levels(results)
    levels.to_csv(args.out_dir / "levels.csv", index=False)
    gap = _gap(_fit_errors(fitted_on, models), results)
    gap.to_csv(args.out_dir / "gap.csv", index=False)
    for table in (summary, levels, gap):
        print("\n" + table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def _load(pixel_dirs: list[Path], site_dirs: list[Path]) -> list[Site]:
    sites = []
    for pixel_dir, site_dir in zip(pixel_dirs, site_dirs, strict=True):
        for path in sorted(pixel_dir.glob("*.npz")):
            field = PixelField.load(path)
            point = pd.read_csv(
                site_dir / "series" / f"{field.site_id}.csv.gz", index_col="date", parse_dates=True
            ).drop(columns=["site_id"], errors="ignore")
            sites.append(Site(field, point, field_mean_frame(field, point)))
    return sites


def _calendar(site: Site, season: int) -> CropCalendar | None:
    parcel = site.field.parcels.get(season)
    return None if parcel is None else calendar_for(parcel.snar_code)


def _history(site: Site) -> dict[int, str]:
    return {
        year: parcel.snar_code
        for year, parcel in site.field.parcels.items()
        if parcel is not None and parcel.snar_code
    }


def _training_rows(sites: list[Site], years: list[int], cap: int) -> Training:
    """At most `cap` interior pixels per field and season, at every forecast date."""
    blocks_X, blocks_y, keys, fields = [], [], [], []
    for site in sites:
        for season in years:
            calendar = _calendar(site, season)
            interior = site.field.interior.get(season)
            if calendar is None or interior is None or not interior.any():
                continue
            key = f"{site.field.site_id}/{season}"
            chosen = np.flatnonzero(interior)[
                sample_pixels(int(interior.sum()), cap=cap, seed=0, key=key)
            ]
            for _, (month, day) in calendar.origins:
                rows = deviation_rows(
                    site.field,
                    site.point.index,
                    season,
                    date(season, month, day),
                    date(season, *calendar.horizon_end),
                    crop_index=CROP_INDEX[calendar.key],
                )
                keep = np.isin(rows.pixel, chosen)
                if not keep.any():
                    continue
                blocks_X.append(rows.X[keep])
                blocks_y.append(rows.y[keep])
                keys.append(np.full(int(keep.sum()), key))
                fields.append(np.full(int(keep.sum()), site.field.site_id))
    if not blocks_X:
        raise SystemExit("no deviation rows on the fit seasons")
    training = Training(
        np.vstack(blocks_X), np.concatenate(blocks_y), np.concatenate(keys), np.concatenate(fields)
    )
    n_groups = len(set(training.group.tolist()))
    print(f"deviation rows at {cap} pixels: {len(training.y)} from {n_groups} field-seasons")
    return training


def _fit(training: Training, cap: int) -> DeviationModel:
    return DeviationModel.fit(
        training.X, training.y, field_weights(training.group), pixels_per_field=cap
    )


def _test_cases(sites: list[Site], years: list[int], spec: FeatureSpec) -> list[Case]:
    cases = []
    for site in sites:
        history = _history(site)
        for season in years:
            calendar = _calendar(site, season)
            if calendar is None:
                continue
            parcel = site.field.parcels[season]
            for label, (month, day) in calendar.origins:
                origin = date(season, month, day)
                end = date(season, *calendar.horizon_end)
                found = windows_at_origins(
                    site.field_frame,
                    spec,
                    origins=[(label, origin)],
                    horizon_end=end,
                    latitude=site.field.lat,
                    longitude=site.field.lon,
                    crop_name=parcel.crop_name if parcel else None,
                    snar_code=parcel.snar_code if parcel else None,
                )
                for window in found:
                    window = dataclasses.replace(window, crop_history=history)
                    cases.append(Case(site, season, label, origin, end, calendar.key, window))
    return cases


def _medians(
    forecaster: CropSeasonForecaster, windows: list[ForecastWindow], batch_size: int
) -> list[pd.Series | None]:
    """The median forecast of each window, indexed by its horizon dates."""
    out: list[pd.Series | None] = [None] * len(windows)
    by_shape: dict[tuple[str | None, int], list[int]] = defaultdict(list)
    for index, window in enumerate(windows):
        by_shape[(window.snar_code, window.horizon)].append(index)
    for indices in by_shape.values():
        for start in range(0, len(indices), batch_size):
            chunk = indices[start : start + batch_size]
            fans = forecaster.predict_batch([windows[i] for i in chunk])
            for i, fan in zip(chunk, fans, strict=True):
                if fan is None:
                    continue
                window = windows[i]
                dates = window.timestamps[-window.horizon :]
                # (n_targets, n_quantiles, horizon): the first target's median.
                out[i] = pd.Series(np.asarray(fan)[0, MEDIAN_INDEX], index=dates)
    return out


def _score_case(
    case: Case,
    median: pd.Series,
    models: dict[str, ModelFor],
    spec: FeatureSpec,
    v2: CropSeasonForecaster | None,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    site = case.site
    grid = site.point.index
    rows = deviation_rows(
        site.field,
        grid,
        case.season,
        case.origin,
        case.horizon_end,
        with_target=False,
        crop_index=CROP_INDEX[case.crop],
    )
    if rows.X.shape[0] == 0:
        return []
    pixels = np.unique(rows.pixel)
    dates = pd.DatetimeIndex(np.unique(rows.target_date))
    level = median.reindex(dates).to_numpy()

    def as_matrix(values: np.ndarray) -> np.ndarray:
        out = np.full((len(pixels), len(dates)), np.nan)
        out[np.searchsorted(pixels, rows.pixel), dates.get_indexer(rows.target_date)] = values
        return out

    field_id = site.field.site_id
    deviations = {
        name: as_matrix(values)
        for name, values in _deviation_forecasts(rows, models, field_id).items()
    }
    # The same methods on the deviation itself, where it is a target: the scale the
    # fit-test gap is measured on.
    target = deviation_rows(
        site.field,
        grid,
        case.season,
        case.origin,
        case.horizon_end,
        crop_index=CROP_INDEX[case.crop],
    )
    dev_mae = {
        name: float(np.mean(np.abs(values - target.y))) if target.y.size else np.nan
        for name, values in _deviation_forecasts(target, models, field_id).items()
    }
    prior = pd.Series(rows.X[:, STANDING]).groupby(rows.pixel).first().reindex(pixels).to_numpy()
    matrix, _ = pixel_matrix(site.field, grid)
    truth = matrix[np.ix_(pixels, grid.get_indexer(dates))]

    base = {
        "field": site.field.site_id,
        "season": case.season,
        "label": case.label,
        "crop_key": case.crop,
        "n_pixels": len(pixels),
        "contrast": prior_contrast(prior),
    }
    out = []
    predictions = {name: combine(level, dev) for name, dev in deviations.items()}
    for name, prediction in predictions.items():
        scores = {**score_pixels(truth, prediction), **zone_scores(truth, prediction, prior)}
        out.append({**base, "method": name, **scores, "dev_mae": dev_mae[name]})

    if v2 is not None:
        key = f"{site.field.site_id}/{case.season}"
        chosen = pixels[sample_pixels(len(pixels), cap=args.v2_pixels_per_field, seed=1, key=key)]
        own = _v2_on_pixels(v2, case, chosen, spec, dates)
        if own is not None:
            subset = np.searchsorted(pixels, chosen)
            sub_truth = truth[subset]
            out.append({**base, "method": "v2_pixel", **score_pixels(sub_truth, own)})
            out.append(
                {
                    **base,
                    "method": "pixel_sub",
                    **score_pixels(sub_truth, predictions["pixel"][subset]),
                }
            )
    return out


def _deviation_forecasts(
    rows: DeviationRows, models: dict[str, ModelFor], field_id: str
) -> dict[str, np.ndarray]:
    """Every method's relative departure for `rows`: the models and three baselines."""
    out = {name: model_for(field_id).predict(rows.X) for name, model_for in models.items()}
    out["zone_map"] = zone_map_forecast(rows)
    out["persistence"] = np.nan_to_num(rows.X[:, DEV_RECENT], nan=0.0)
    out["uniform"] = np.zeros(len(rows.y))
    return out


def _fit_errors(fitted_on: dict[str, Training], models: dict[str, ModelFor]) -> pd.DataFrame:
    """Deviation error on the fit seasons, per field-season.

    Each fitted model on its own rows (in sample), the baselines on the main model's
    rows, and the leave-field-out model on those rows too: the same fit seasons, but
    fields it never saw.
    """
    frames = []
    main = fitted_on["pixel"]
    for name, training in fitted_on.items():
        prediction = models[name](training.field[0]).predict(training.X)
        frames.append(_errors_by_group(training, prediction, name, rows=name))
        if name != "pixel":
            # Its own zone-map reference: the rows of a smaller sample differ.
            zone_map = np.nan_to_num(training.X[:, STANDING], nan=0.0)
            frames.append(_errors_by_group(training, zone_map, "zone_map", rows=name))
    baselines = {
        "zone_map": np.nan_to_num(main.X[:, STANDING], nan=0.0),
        "persistence": np.nan_to_num(main.X[:, DEV_RECENT], nan=0.0),
        "uniform": np.zeros(len(main.y)),
    }
    if "pixel_lfo" in models:
        prediction = np.empty(len(main.y))
        for field in np.unique(main.field):
            mask = main.field == field
            prediction[mask] = models["pixel_lfo"](str(field)).predict(main.X[mask])
        baselines["pixel_lfo"] = prediction
    for name, prediction in baselines.items():
        frames.append(_errors_by_group(main, prediction, name, rows="pixel"))
    return pd.concat(frames, ignore_index=True)


def _errors_by_group(
    training: Training, prediction: np.ndarray, method: str, *, rows: str
) -> pd.DataFrame:
    keep = np.isfinite(training.y)
    frame = pd.DataFrame(
        {
            "field": training.field[keep],
            "group": training.group[keep],
            "error": np.abs(prediction[keep] - training.y[keep]),
        }
    )
    per_group = frame.groupby(["field", "group"])["error"].mean().rename("dev_mae").reset_index()
    per_group["method"] = method
    per_group["rows"] = rows
    return per_group


def _gap(fit_errors: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """Deviation error on the fit seasons against the test seasons, per method, and the
    gain over the zone map on both: a model that learnt its fields wins only on the first."""
    out = []
    test = results[["field", "method", "dev_mae"]].dropna().assign(rows="test")
    row_sets = set(fit_errors["rows"])
    for sample, errors in (("fit", fit_errors), ("test", test)):
        for method in sorted(errors["method"].unique()):
            frame = errors
            if sample == "fit":
                # Each fitted model on the rows it was fitted on, against the zone map
                # on the same rows; everything else on the main model's rows.
                frame = errors[errors["rows"] == (method if method in row_sets else "pixel")]
            frame = frame[frame["method"].isin([method, "zone_map"])]
            wide = frame.pivot_table(index="field", columns="method", values="dev_mae")
            mean, low, high = field_bootstrap_mean(
                frame[frame["method"] == method], "dev_mae", group="field"
            )
            gain = (float("nan"),) * 3
            if method != "zone_map" and "zone_map" in wide:
                gain = field_bootstrap_gain(wide.reset_index(), "zone_map", method, group="field")
            out.append(
                {
                    "sample": sample,
                    "method": method,
                    "n_fields": int(frame.loc[frame["method"] == method, "field"].nunique()),
                    "dev_mae": mean,
                    "lo": low,
                    "hi": high,
                    "gain_vs_zone_map_pct": gain[0],
                    "gain_lo": gain[1],
                    "gain_hi": gain[2],
                }
            )
    return pd.DataFrame(out)


def _levels(results: pd.DataFrame) -> pd.DataFrame:
    """Each method's mean error with its interval, every field weighing the same."""
    out = []
    metrics = ["mae", "pattern_mae", "zone_anomaly_mae", "dev_mae", "rank"]
    for method, frame in results.groupby("method"):
        for metric in metrics:
            if metric not in frame or frame[metric].isna().all():
                continue
            mean, low, high = field_bootstrap_mean(frame, metric, group="field")
            out.append(
                {
                    "method": method,
                    "metric": metric,
                    "n_fields": int(frame["field"].nunique()),
                    "n_cases": int(frame[metric].notna().sum()),
                    "mean": mean,
                    "lo": low,
                    "hi": high,
                }
            )
    return pd.DataFrame(out)


def _v2_on_pixels(
    v2: CropSeasonForecaster,
    case: Case,
    chosen: np.ndarray,
    spec: FeatureSpec,
    dates: pd.DatetimeIndex,
) -> np.ndarray | None:
    """v2 (fitted on single-pixel sites) on each chosen pixel's own curve."""
    site = case.site
    parcel = site.field.parcels[case.season]
    wanted = set(chosen.tolist())
    windows, order = [], []
    for index, frame in pixel_frames(site.field, site.point, case.season):
        if index not in wanted:
            continue
        found = windows_at_origins(
            frame,
            spec,
            origins=[(case.label, case.origin)],
            horizon_end=case.horizon_end,
            latitude=float(site.field.pixel_lat[index]),
            longitude=float(site.field.pixel_lon[index]),
            crop_name=parcel.crop_name if parcel else None,
            snar_code=parcel.snar_code if parcel else None,
            require_scorable=False,
        )
        if found:
            windows.append(dataclasses.replace(found[0], crop_history=_history(site)))
            order.append(index)
    if not windows:
        return None
    medians = _medians(v2, windows, batch_size=len(windows))
    out = np.full((len(chosen), len(dates)), np.nan)
    position = {pixel: i for i, pixel in enumerate(chosen.tolist())}
    for index, median in zip(order, medians, strict=True):
        if median is not None:
            out[position[index]] = median.reindex(dates).to_numpy()
    return out


def _summary(results: pd.DataFrame) -> pd.DataFrame:
    """Gains with bootstrap intervals over fields: pattern and zones against the
    baselines, level against v2 on the same pixels."""
    if results.empty:
        return pd.DataFrame()
    wide = results.pivot_table(
        index=["field", "season", "label", "crop_key"],
        columns="method",
        values=["mae", "pattern_mae", "zone_anomaly_mae", "dev_mae"],
    )
    wide.columns = [f"{metric}:{method}" for metric, method in wide.columns]
    wide = wide.reset_index()
    # Contrast is NaN where a field has no earlier season; as a pivot key it would drop
    # the field, so it joins afterwards.
    keys = ["field", "season", "label", "crop_key"]
    wide = wide.merge(results.groupby(keys)["contrast"].first().reset_index(), on=keys)
    comparisons = [
        ("pattern_mae", "uniform", "pixel"),
        ("pattern_mae", "zone_map", "pixel"),
        ("pattern_mae", "persistence", "pixel"),
        ("pattern_mae", "uniform", "zone_map"),
        ("zone_anomaly_mae", "uniform", "pixel"),
        ("zone_anomaly_mae", "zone_map", "pixel"),
        ("mae", "uniform", "pixel"),
        ("mae", "v2_pixel", "pixel_sub"),
        ("pattern_mae", "v2_pixel", "pixel_sub"),
        # The overfitting checks: one against 50 pixels per field, unseen fields.
        *(
            (metric, base, new)
            for metric in ("pattern_mae", "dev_mae")
            for base, new in (
                ("pixel_1", "pixel"),
                ("pixel", "pixel_lfo"),
                ("uniform", "pixel_lfo"),
                ("zone_map", "pixel_lfo"),
            )
        ),
    ]
    out = []
    # The uneven half: fields whose prior seasons varied more than the median field's.
    # A uniform field has no pattern to get right, and its near-zero error would
    # dilute the within-field gain (the screen of `build_zones.py`).
    uneven = wide[wide["contrast"] >= wide["contrast"].median()]
    scopes = [
        ("all", wide),
        ("uneven half", uneven),
        *((f"crop {k}", g) for k, g in wide.groupby("crop_key")),
    ]
    for scope, frame in scopes:
        for metric, base, new in comparisons:
            b, n = f"{metric}:{base}", f"{metric}:{new}"
            if b not in frame or n not in frame:
                continue
            gain, low, high = field_bootstrap_gain(frame, b, n, group="field")
            out.append(
                {
                    "scope": scope,
                    "metric": metric,
                    "base": base,
                    "new": new,
                    "n_fields": int(frame["field"].nunique()),
                    "n_cases": int(frame[[b, n]].dropna().shape[0]),
                    "gain_pct": gain,
                    "lo": low,
                    "hi": high,
                }
            )
    return pd.DataFrame(out)


if __name__ == "__main__":
    main()
