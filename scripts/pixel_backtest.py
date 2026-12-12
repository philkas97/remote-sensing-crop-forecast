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

Writes `pixels.csv` (one row per field, season, date and method) and `summary.csv`
(gains with bootstrap intervals over fields).
"""

from __future__ import annotations

import argparse
import dataclasses
import time
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.forecast.correction import window_covariates
from remote_sensing_crop_forecast.forecast.crops import CROP_CALENDARS, CropCalendar, calendar_for
from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow, windows_at_origins
from remote_sensing_crop_forecast.forecast.deviation import (
    DEVIATION_FEATURES,
    deviation_rows,
    pixel_matrix,
    zone_map_forecast,
)
from remote_sensing_crop_forecast.forecast.deviation_model import (
    DEFAULT_PIXELS_PER_FIELD,
    DeviationModel,
    field_weights,
    sample_pixels,
)
from remote_sensing_crop_forecast.forecast.features import FeatureSpec
from remote_sensing_crop_forecast.forecast.metrics import MEDIAN_INDEX
from remote_sensing_crop_forecast.forecast.pixel_eval import (
    combine,
    field_bootstrap_gain,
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

CROP_INDEX = {key: index for index, key in enumerate(CROP_CALENDARS)}
DEV_RECENT = DEVIATION_FEATURES.index("dev_recent")
STANDING = DEVIATION_FEATURES.index("standing")


@dataclasses.dataclass
class Site:
    field: PixelField
    point: pd.DataFrame
    field_frame: pd.DataFrame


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
    model = _fit_deviation(sites, args)
    print(f"deviation model fitted in {time.time() - started:.0f} s", flush=True)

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
        rows.extend(_score_case(case, median, model, spec, v2, args))
    results = pd.DataFrame(rows)
    results.to_csv(args.out_dir / "pixels.csv", index=False)
    summary = _summary(results)
    summary.to_csv(args.out_dir / "summary.csv", index=False)
    print("\n" + summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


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


def _fit_deviation(sites: list[Site], args: argparse.Namespace) -> DeviationModel:
    blocks_X, blocks_y, keys = [], [], []
    for site in sites:
        for season in args.fit_years:
            calendar = _calendar(site, season)
            interior = site.field.interior.get(season)
            if calendar is None or interior is None or not interior.any():
                continue
            key = f"{site.field.site_id}/{season}"
            chosen = np.flatnonzero(interior)[
                sample_pixels(int(interior.sum()), cap=args.pixels_per_field, seed=0, key=key)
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
    if not blocks_X:
        raise SystemExit("no deviation rows on the fit seasons")
    X, y, group = np.vstack(blocks_X), np.concatenate(blocks_y), np.concatenate(keys)
    print(f"deviation rows: {len(y)} from {len(set(group.tolist()))} field-seasons", flush=True)
    return DeviationModel.fit(X, y, field_weights(group), pixels_per_field=args.pixels_per_field)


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
    model: DeviationModel,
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

    deviations = {
        "pixel": as_matrix(model.predict(rows.X)),
        "zone_map": as_matrix(zone_map_forecast(rows)),
        "persistence": as_matrix(np.nan_to_num(rows.X[:, DEV_RECENT], nan=0.0)),
        "uniform": np.zeros((len(pixels), len(dates))),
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
        out.append({**base, "method": name, **scores})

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
        values=["mae", "pattern_mae", "zone_anomaly_mae"],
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
