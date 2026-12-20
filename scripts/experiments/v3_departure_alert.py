"""v3 practical T9: the departure alert scored on all origins of the shipped v2 fit.

    # 1. heavy (~1 h on MPS): the v2 fit's fan on every grid origin, fit and test seasons
    nice -n 10 uv run --extra train --extra forecast python \
        scripts/experiments/v3_departure_alert.py predict --device mps
    # 2. light: edge and count chosen on the fit seasons, the test seasons scored once
    uv run python scripts/experiments/v3_departure_alert.py score

`predict` loads the windows `crop_backtest.py --all-origins` scores (every 5-day grid
step from a crop's first named origin to its season end, 15 % observed context) for
the fit seasons 2019-2023 and the test seasons 2024-2026, forecasts each with v2's
scored model (`crop_season_extra/scored_model.json`, fitted on 2019-2023) and keeps
the fans, one file per crop, under `data/experiments/v3_departure_alert/fans/`. With
each field-season goes its observed LAI series from the crop season's start
(`events.season_start`) to the season end, read off its earliest window: judged with
the whole record, and as known at each step's end (`ForecastWindow.record`). The truth is
read from the first, the replayed rule from both, as each as-of date knew the series.

`score` replays the alert on every as-of grid step of every field-season through
`departure.first_alert` (the field outlook's rule, `read_departure`, on the stored
fans instead of live forecasts), sets the truth (`evaluate.departure_truth`: LAI sum
from the first origin to the season end in the lowest tenth of the crop's fit
seasons), picks edge and count on the fit seasons by the criterion in
`docs/research/v3-experiments.md` (T9) and scores the test seasons once with them
(`evaluate.alert_scores`).

The fit seasons' fans are in-sample for v2's calendar and correction trees (both were
fitted on 2019-2023); that flatters the fit-season band a little and is why only a
small grid of edges and counts is chosen there.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))  # scripts/: crop_backtest

from remote_sensing_crop_forecast.forecast.correction import window_covariates
from remote_sensing_crop_forecast.forecast.crops import CROP_CALENDARS
from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow
from remote_sensing_crop_forecast.forecast.departure import AlertRule
from remote_sensing_crop_forecast.forecast.evaluate import (
    alert_scores,
    departure_truth,
    first_alerts,
    require_as_of,
)
from remote_sensing_crop_forecast.forecast.features import FeatureSpec
from remote_sensing_crop_forecast.forecast.metrics import QUANTILE_LEVELS
from remote_sensing_crop_forecast.forecast.season_model import (
    CropSeasonForecaster,
    CropSeasonModel,
)

DEFAULT_SITES = [
    "data/sites",
    "data/wheat",
    "data/extra_legume",
    "data/extra_oilseed",
    "data/extra_root_crop",
    "data/extra_spring_cereal",
]
FIT_YEARS = [2019, 2020, 2021, 2022, 2023]
TEST_YEARS = [2024, 2025, 2026]
OUT_DIR = Path("data/experiments/v3_departure_alert")
MODEL = Path("data/experiments/crop_season_extra/scored_model.json")
STEP = timedelta(days=5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    predict = commands.add_parser("predict")
    predict.add_argument("--sites", nargs="+", default=DEFAULT_SITES)
    predict.add_argument("--crops", nargs="+", default=list(CROP_CALENDARS))
    predict.add_argument("--model", default=str(MODEL))
    predict.add_argument("--device", default="cpu")
    predict.add_argument("--batch-size", type=int, default=32)
    score = commands.add_parser("score")
    score.add_argument("--model", default=str(MODEL))
    for command in (predict, score):
        command.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()
    if args.command == "predict":
        _predict(args)
    else:
        _score(Path(args.out_dir), CropSeasonModel.load(args.model))


def _predict(args: argparse.Namespace) -> None:
    import crop_backtest as cb

    from remote_sensing_crop_forecast.forecast.tirex import TiRexForecaster

    model = CropSeasonModel.load(args.model)
    forecaster = CropSeasonForecaster(model, TiRexForecaster(device=args.device))
    datasets = [(Path(d) / "series", cb._sites(Path(d))) for d in args.sites]
    for series_dir, _ in datasets:
        require_as_of(series_dir)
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
    fan_dir = Path(args.out_dir) / "fans"
    fan_dir.mkdir(parents=True, exist_ok=True)
    for key in args.crops:
        if key not in model.profiles:
            continue
        path = fan_dir / f"{key}.npz"
        if path.exists():
            print(f"{key}: {path} exists, skipped", flush=True)
            continue
        started = time.time()
        calendar = CROP_CALENDARS[key]
        windows = cb._windows(datasets, calendar, FIT_YEARS + TEST_YEARS, spec, True)
        rows, series = _forecast(forecaster, windows, key, args.batch_size)
        np.savez_compressed(path, **rows, **series)
        print(f"{key}: {len(windows)} windows in {time.time() - started:.0f} s", flush=True)


def _unit(window: ForecastWindow) -> str:
    origin = window.timestamps[window.context_length]
    return f"{window.latitude:.5f},{window.longitude:.5f}/{origin.year}"


def _forecast(
    forecaster: CropSeasonForecaster, windows: list[ForecastWindow], key: str, batch: int
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Fans per window (padded to the longest horizon) and one series per field-season."""
    by_index: dict[int, np.ndarray | None] = {}
    for horizon in sorted({w.horizon for w in windows}):
        group = [i for i, w in enumerate(windows) if w.horizon == horizon]
        for start in range(0, len(group), batch):
            indices = group[start : start + batch]
            predicted = forecaster.predict_batch([windows[i] for i in indices])
            by_index.update(zip(indices, predicted, strict=True))
    longest = max(w.horizon for w in windows)
    stacked = np.full((len(windows), 9, longest), np.nan, dtype=np.float32)
    for i, window in enumerate(windows):
        fan = by_index.get(i)
        if fan is not None:
            stacked[i, :, : window.horizon] = fan[0]
    rows = {
        "unit": np.array([_unit(w) for w in windows]),
        "snar": np.array([w.snar_code or "" for w in windows]),
        "origin": np.array([str(w.timestamps[w.context_length].date()) for w in windows]),
        "horizon": np.array([w.horizon for w in windows]),
        "fan": stacked,
    }
    # One observed series per field-season, from its earliest window: the crop
    # season's start to the season end on the 5-day grid, NaN where not clear.
    calendar = CROP_CALENDARS[key]
    earliest: dict[str, ForecastWindow] = {}
    for window in windows:
        unit = _unit(window)
        held = earliest.get(unit)
        if (
            held is None
            or window.timestamps[window.context_length] < held.timestamps[held.context_length]
        ):
            earliest[unit] = window
    units, starts, values, knowns = [], [], [], []
    for unit, window in earliest.items():
        assert window.record is not None  # `require_as_of`
        full, known = window.record
        stamps = window.timestamps
        origin = stamps[window.context_length].date()
        first = date(origin.year - 1, 10, 1) if calendar.autumn_sown else date(origin.year, 1, 1)
        keep = np.asarray(stamps >= pd.Timestamp(first))
        units.append(unit)
        starts.append(str(stamps[keep][0].date()))
        values.append(full[keep].astype(np.float32))
        knowns.append(known[keep].astype(np.float32))
    longest_series = max(len(v) for v in values)
    lengths = np.array([len(v) for v in values])

    def padded(rows: list[np.ndarray]) -> np.ndarray:
        out = np.full((len(rows), longest_series), np.nan, dtype=np.float32)
        for i, v in enumerate(rows):
            out[i, : len(v)] = v
        return out

    series = {
        "series_unit": np.array(units),
        "series_start": np.array(starts),
        "series_length": lengths,
        "series_values": padded(values),
        "series_known": padded(knowns),
    }
    return rows, series


#: The grid the edge and the count are chosen from on the fit seasons (T9 criterion in
#: `docs/research/v3-experiments.md`); the spec's rule wins a tie.
RULES = tuple(AlertRule(edge, count) for edge in (0.1, 0.2, 0.3) for count in (1, 2, 3))
SPEC_RULE = AlertRule(0.1, 2)
#: A field-season needs this share of clear steps from the first origin to the season
#: end for its LAI sum to be a truth.
MIN_OBSERVED_SHARE = 0.25
#: Columns of the field-season frame that are not written out.
_HEAVY = ["edges", "dates", "values", "known"]


def _score(out_dir: Path, model: CropSeasonModel) -> None:
    seasons = _field_seasons(out_dir)
    seasons["bad"] = departure_truth(seasons, FIT_YEARS)
    seasons.drop(columns=_HEAVY).to_csv(out_dir / "field_seasons.csv", index=False)

    # The fit seasons: every rule of the grid, the one with the best F1 chosen.
    fit = seasons[seasons["season"].isin(FIT_YEARS)]
    raised = [_first_alerts(row, model, RULES) for row in fit.itertuples()]
    fit_rows = []
    for rule in RULES:
        frame = fit.assign(raised=[r[rule] for r in raised])
        fit_rows.append({"edge": rule.edge, "count": rule.count, **_with_f1(alert_scores(frame))})
    table = pd.DataFrame(fit_rows)
    table.to_csv(out_dir / "fit_rules.csv", index=False)
    print("fit seasons, every rule\n" + table.to_string(index=False, float_format="{:.3f}".format))
    best = table.loc[table["f1"].idxmax()]
    spec = table[(table["edge"] == SPEC_RULE.edge) & (table["count"] == SPEC_RULE.count)]
    chosen = (
        SPEC_RULE
        if float(spec["f1"].iloc[0]) >= float(best["f1"])
        else AlertRule(float(best["edge"]), int(best["count"]))
    )
    print(f"chosen on the fit seasons: edge {chosen.edge}, count {chosen.count}", flush=True)

    # The test seasons, once, with the chosen rule only.
    test = seasons[seasons["season"].isin(TEST_YEARS)].copy()
    test["raised"] = [_first_alerts(row, model, (chosen,))[chosen] for row in test.itertuples()]
    test.drop(columns=_HEAVY).to_csv(out_dir / "test_alerts.csv", index=False)
    groups = [("all", test)]
    groups += [(f"season {k}", g) for k, g in test.groupby("season")]
    groups += [(f"crop {k}", g) for k, g in test.groupby("crop")]
    result = pd.DataFrame([{"group": n, **_with_f1(alert_scores(g))} for n, g in groups])
    result.to_csv(out_dir / "test_scores.csv", index=False)
    print("test seasons\n" + result.to_string(index=False, float_format="{:.3f}".format))


def _with_f1(scores: dict[str, float]) -> dict[str, float]:
    p, r = scores["precision"], scores["recall"]
    f1 = 2 * p * r / (p + r) if np.isfinite(p) and np.isfinite(r) and p + r > 0 else 0.0
    return {**scores, "f1": f1}


def _first_alerts(
    row: Any, model: CropSeasonModel, rules: tuple[AlertRule, ...]
) -> dict[AlertRule, date | None]:
    profile = model.profiles[row.crop]
    return first_alerts(row.dates, row.values, row.edges, profile, list(rules), known=row.known)


def _field_seasons(out_dir: Path) -> pd.DataFrame:
    """One row per field-season: its series, the stored band edges, its LAI sum."""
    rows = []
    levels = {rule.edge for rule in RULES}
    for path in sorted((out_dir / "fans").glob("*.npz")):
        key = path.stem
        calendar = CROP_CALENDARS[key]
        stored = np.load(path)
        by_unit: dict[str, list[int]] = {}
        for i, unit in enumerate(stored["unit"]):
            by_unit.setdefault(str(unit), []).append(i)
        for j, unit in enumerate(stored["series_unit"].tolist()):
            start = date.fromisoformat(str(stored["series_start"][j]))
            values = stored["series_values"][j, : stored["series_length"][j]].astype(float)
            known = stored["series_known"][j, : stored["series_length"][j]].astype(float)
            dates = [start + STEP * i for i in range(len(values))]
            season = int(unit.rsplit("/", 1)[1])
            end = date(season, *calendar.horizon_end)
            first_origin = date(season, *calendar.origins[0][1])
            span = np.array([first_origin <= d <= end for d in dates])
            observed = np.isfinite(values) & span
            if observed.sum() < max(2, MIN_OBSERVED_SHARE * span.sum()):
                continue
            finite = np.flatnonzero(observed)
            lai_sum = float(np.interp(np.flatnonzero(span), finite, values[finite]).sum())
            edges: dict[date, dict[float, dict[date, float]]] = {}
            for i in by_unit.get(unit, []):
                origin = date.fromisoformat(str(stored["origin"][i]))
                horizon = int(stored["horizon"][i])
                fan = stored["fan"][i]
                if not np.isfinite(fan[:, :horizon]).all():
                    continue
                steps = [origin + STEP * h for h in range(horizon)]
                edges[origin - STEP] = {
                    level: dict(zip(steps, fan[_level(level), :horizon].tolist(), strict=True))
                    for level in levels
                }
            rows.append(
                {
                    "unit": unit,
                    "crop": key,
                    "season": season,
                    "season_end": end,
                    "lai_sum": lai_sum,
                    "forecasts": len(edges),
                    "dates": dates,
                    "values": values,
                    "known": known,
                    "edges": edges,
                }
            )
    return pd.DataFrame(rows)


def _level(edge: float) -> int:
    return int(np.flatnonzero(np.isclose(QUANTILE_LEVELS, edge))[0])


if __name__ == "__main__":
    main()
