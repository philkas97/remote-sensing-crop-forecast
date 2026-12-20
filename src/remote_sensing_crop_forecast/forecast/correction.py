"""A learned correction of the anchored crop calendar, per horizon step.

The anchored calendar (`baselines.AnchoredClimatology`) is the strongest single
forecaster measured for every crop, and blending TiRex-2 into it by a fixed weight
gained under 2 %. What it cannot do is *combine* evidence: how far this field ran
from the calendar in its earlier seasons, whether its last scenes are rising faster
than the crop usually does, and what TiRex-2 makes of the departure. A gradient-
boosted tree ensemble does that, trained on the error the anchored calendar makes
(truth minus its median), so with nothing to add it adds nothing.

Two things keep it honest:

* **Every training row is out of fold.** The calendar, the anchored fan and the
  TiRex-2 fans of a season are computed with climatologies fitted *without* that
  season (`scripts/crop_backtest.py`), so the correction never learns from a calendar
  that already knew the answer.
* **The trees ship as plain arrays.** scikit-learn fits them; `TreeEnsemble` predicts
  with numpy alone, so the web app needs neither scikit-learn nor pickle.

The forecast is the anchored fan shifted by the predicted correction, step by step:
the fan keeps the calendar's width, the median moves.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.forecast.baselines import SeasonalClimatology
from remote_sensing_crop_forecast.forecast.crops import CROP_CALENDARS, calendar_for
from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow
from remote_sensing_crop_forecast.forecast.metrics import MEDIAN_INDEX

#: Crops in the order of their one-hot columns.
CROP_KEYS: tuple[str, ...] = tuple(sorted(CROP_CALENDARS))

#: Weather and soil a window carries as past covariates for the correction — the
#: columns of `dataset.site_covariates`, per 5-day step. Never shown to TiRex-2: the
#: forecaster strips them before calling it (as TiRex-2 inputs they measured -1 to
#: +0.3 % for weather and harm for soil).
SITE_COVARIATES: tuple[str, ...] = (
    "gdd",
    "geosphere_RR",
    "water_deficit_mm",
    "soil_water_relative",
    "soil_water_capacity_mm",
    "ebod_ackerwert",
    "ebod_nutzbare_feldkapazitaet",
    "ebod_humuswert",
)

#: Per-window weather, soil and place, from `site_features`.
SITE_FEATURES: tuple[str, ...] = (
    "gdd_season",
    "rain_season",
    "rain_30",
    "deficit_origin",
    "swr_origin",
    "soil_water_capacity_mm",
    "ebod_ackerwert",
    "ebod_nutzbare_feldkapazitaet",
    "ebod_humuswert",
    "lat",
    "lon",
)

#: What the trees see, one row per horizon step, in this order.
FEATURES: tuple[str, ...] = (
    "origin_doy",
    "memory",
    "memory_n",
    "lag_days",
    "n_recent",
    "recent_slope",
    "season_max",
    "lead",
    "doy",
    "cal_med",
    "cal_q10",
    "cal_q90",
    "anc_dep",
    "last_dep",
    "recent_dep",
    "resid_dep",
    "resid_width",
    "raw_dep",
    "raw_width",
    *SITE_FEATURES,
    *(f"is_{key}" for key in CROP_KEYS),
)

#: Modules that register the built-in feature groups (`register_group`) on import.
#: Imported on first use, so `correction` itself stays free of their dependencies.
BUILTIN_GROUP_MODULES: tuple[str, ...] = ("remote_sensing_crop_forecast.forecast.feature_groups",)


@dataclass(frozen=True)
class FeatureGroup:
    """Optional columns for the correction, appended after `FEATURES` (v2).

    `compute(window, crop)` returns a value per column: a float for the whole window
    or an array with one value per horizon step. A column it leaves out is NaN, which
    the trees route like any missing value. A model file names the groups it was
    fitted with; a file without any is a v1 model and predicts as before.
    """

    name: str
    columns: tuple[str, ...]
    compute: Callable[[ForecastWindow, str], Mapping[str, Any]]
    #: Past covariates the window must carry beyond `SITE_COVARIATES`.
    covariates: tuple[str, ...] = ()


#: Every known group, by name (`register_group`).
FEATURE_GROUPS: dict[str, FeatureGroup] = {}
_builtins_loaded = False


def register_group(group: FeatureGroup) -> None:
    """Make `group` available under its name; a name is registered once."""
    if group.name in FEATURE_GROUPS:
        raise ValueError(f"feature group {group.name!r} is already registered")
    FEATURE_GROUPS[group.name] = group


def _group(name: str) -> FeatureGroup:
    global _builtins_loaded
    if name not in FEATURE_GROUPS and not _builtins_loaded:
        _builtins_loaded = True
        for module in BUILTIN_GROUP_MODULES:
            try:
                importlib.import_module(module)
            except ModuleNotFoundError as error:
                if error.name != module:
                    raise
    if name not in FEATURE_GROUPS:
        raise KeyError(f"unknown feature group {name!r}")
    return FEATURE_GROUPS[name]


def feature_names(groups: Sequence[str] = ()) -> tuple[str, ...]:
    """What the trees see with `groups` on: the v1 `FEATURES`, then each group's columns."""
    names = list(FEATURES)
    for name in groups:
        names.extend(_group(name).columns)
    return tuple(names)


def window_covariates(groups: Sequence[str] = ()) -> tuple[str, ...]:
    """The past covariates a window needs for the correction with `groups` on."""
    names = list(SITE_COVARIATES)
    for name in groups:
        names.extend(c for c in _group(name).covariates if c not in names)
    return tuple(names)


def group_features(window: ForecastWindow, crop: str, groups: Sequence[str]) -> np.ndarray:
    """`(horizon, n_columns)`: the columns of `groups` for one window, in order."""
    blocks = []
    for name in groups:
        group = _group(name)
        values = group.compute(window, crop)
        for column in group.columns:
            value = values.get(column, np.nan)
            blocks.append(np.broadcast_to(np.asarray(value, dtype=float), (window.horizon,)))
    if not blocks:
        return np.empty((window.horizon, 0))
    return np.column_stack(blocks)


#: Days before the forecast date that count as "recent" scenes.
RECENT_DAYS = 30
#: Days before the forecast date the season maximum is taken over.
SEASON_DAYS = 120
#: Scenes an earlier season needs before its departure is trusted.
MIN_MEMORY_SCENES = 3

#: The band is scaled per crop until this share of out-of-fold truths falls inside
#: its 10-90 % range (`fit_band_scales`).
TARGET_COVERAGE = 0.80
BAND_SCALES: tuple[float, ...] = tuple(round(0.8 + 0.05 * i, 2) for i in range(45))
#: Lead times (days) that split the band scale of a crop into buckets, when it is fitted
#: per lead (v2): up to 30 days, 30-60, 60-90, beyond.
LEAD_EDGES: tuple[float, ...] = (30.0, 60.0, 90.0)
#: Steps a lead bucket needs for its own scale; fewer keep the crop's scale.
MIN_BUCKET_STEPS = 200

#: scikit-learn settings the correction is fitted with. Fixed, not tuned on the
#: scored seasons: chosen once on the fit seasons with leave-one-year-out, see
#: docs/research/forecasting.md.
TREE_PARAMS: dict[str, Any] = {
    "loss": "absolute_error",
    "max_iter": 300,
    "learning_rate": 0.05,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 200,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": 0,
}


def field_memory(
    window: ForecastWindow,
    crop_history: Mapping[int, str] | None,
    climatologies: Mapping[str, SeasonalClimatology],
    target: str = "lai",
) -> tuple[float, int]:
    """How far this field ran from the calendar in its earlier seasons.

    For every earlier season in the context whose crop has a calendar, the mean
    departure of the observed scenes from *that* crop's climatology median, between
    the crop's first forecast date and its season end; then the mean over seasons.
    A rotation field compares its maize year with maize and its wheat year with
    wheat — the departure from the current crop's calendar would compare bare soil
    with a standing crop. NaN and 0 when there is no such season.
    """
    if not crop_history:
        return float("nan"), 0
    n = window.context_length
    timestamps = pd.DatetimeIndex(window.timestamps[:n])
    origin_year = pd.Timestamp(window.timestamps[n]).year
    row = window.target_names.index(target) if target in window.target_names else 0
    values = window.target_context[row]
    seen = (window.observed_context > 0) & np.isfinite(values)
    departures: list[float] = []
    for year, snar in sorted(crop_history.items()):
        calendar = calendar_for(snar)
        if calendar is None or int(year) >= origin_year:
            continue
        climatology = climatologies.get(calendar.key)
        table = None if climatology is None else climatology.tables.get(target)
        if table is None:
            continue
        month, day = calendar.origins[0][1]
        start = pd.Timestamp(int(year), month, day)
        end = pd.Timestamp(int(year), *calendar.horizon_end)
        selected = seen & (timestamps >= start) & (timestamps <= end)
        if selected.sum() < MIN_MEMORY_SCENES:
            continue
        usual = table[timestamps[selected].dayofyear.to_numpy() - 1, MEDIAN_INDEX]
        finite = np.isfinite(usual)
        if finite.sum() < MIN_MEMORY_SCENES:
            continue
        departures.append(float(np.mean(values[selected][finite] - usual[finite])))
    if not departures:
        return float("nan"), 0
    return float(np.mean(departures)), len(departures)


def season_start(crop: str, origin: pd.Timestamp) -> pd.Timestamp:
    """Where `crop`'s season began, for a forecast made on `origin`."""
    calendar = CROP_CALENDARS[crop]
    month, day = calendar.season_start
    year = origin.year - 1 if calendar.season_start_previous_year else origin.year
    return pd.Timestamp(year, month, day)


def site_features(window: ForecastWindow, crop: str) -> dict[str, float]:
    """Season-to-date weather, static soil and place, from the window's context.

    Sums run over the context steps from the crop's season start (or the last 30
    days) up to the forecast date; the water balance is its last value before it.
    Everything is NaN where the window carries no such covariate.
    """
    n = window.context_length
    timestamps = pd.DatetimeIndex(window.timestamps[:n])
    origin = pd.Timestamp(window.timestamps[n])
    names = window.past_covariate_names
    rows = window.past_context

    def column(name: str) -> np.ndarray | None:
        if rows is None or name not in names:
            return None
        return np.asarray(rows[names.index(name)], dtype=float)

    def total(name: str, since: pd.Timestamp) -> float:
        values = column(name)
        if values is None:
            return float("nan")
        picked = values[timestamps >= since]
        return float(np.nansum(picked)) if np.isfinite(picked).any() else float("nan")

    def last(name: str) -> float:
        values = column(name)
        if values is None or not np.isfinite(values).any():
            return float("nan")
        return float(values[np.isfinite(values)][-1])

    start = season_start(crop, origin)
    return {
        "gdd_season": total("gdd", start),
        "rain_season": total("geosphere_RR", start),
        "rain_30": total("geosphere_RR", origin - pd.Timedelta(days=RECENT_DAYS)),
        "deficit_origin": last("water_deficit_mm"),
        "swr_origin": last("soil_water_relative"),
        "soil_water_capacity_mm": last("soil_water_capacity_mm"),
        "ebod_ackerwert": last("ebod_ackerwert"),
        "ebod_nutzbare_feldkapazitaet": last("ebod_nutzbare_feldkapazitaet"),
        "ebod_humuswert": last("ebod_humuswert"),
        "lat": float(window.latitude),
        "lon": float(window.longitude),
    }


def step_features(
    window: ForecastWindow,
    crop: str,
    calendar: np.ndarray,
    anchored: np.ndarray,
    residual: np.ndarray,
    raw: np.ndarray,
    memory: tuple[float, int],
    site: Mapping[str, float] | None = None,
) -> np.ndarray:
    """`(horizon, len(FEATURES))` for one window and its first target.

    `calendar`, `anchored`, `residual` and `raw` are `(n_levels, horizon)` fans: the
    plain climatology, the anchored climatology, TiRex-2 on the departure from the
    calendar (with the observation mask) and TiRex-2 on the raw curve.
    """
    n = window.context_length
    horizon = window.horizon
    timestamps = pd.DatetimeIndex(window.timestamps)
    origin = timestamps[n]
    values = window.target_context[0]
    seen = np.flatnonzero((window.observed_context > 0) & np.isfinite(values))

    lag = n_recent = slope = season_max = last = recent_mean = np.nan
    if seen.size:
        last_index = seen[-1]
        lag = float((origin - timestamps[last_index]).days)
        last = float(values[last_index])
        recent = seen[timestamps[seen] >= origin - pd.Timedelta(days=RECENT_DAYS)]
        n_recent = float(recent.size)
        if recent.size:
            recent_mean = float(np.mean(values[recent]))
        if recent.size >= 3:
            days = (timestamps[recent] - origin).days.to_numpy(dtype=float)
            slope = float(np.polyfit(days, values[recent], 1)[0])
        season = seen[timestamps[seen] >= origin - pd.Timedelta(days=SEASON_DAYS)]
        if season.size:
            season_max = float(np.max(values[season]))

    median = calendar[MEDIAN_INDEX]
    step_dates = timestamps[n : n + horizon]
    lead = (step_dates - timestamps[n - 1]).days.to_numpy(dtype=float)
    columns: dict[str, np.ndarray | float] = {
        "origin_doy": float(origin.dayofyear),
        "memory": memory[0],
        "memory_n": float(memory[1]),
        "lag_days": lag,
        "n_recent": n_recent,
        "recent_slope": slope,
        "season_max": season_max,
        "lead": lead,
        "doy": step_dates.dayofyear.to_numpy(dtype=float),
        "cal_med": median,
        "cal_q10": calendar[0],
        "cal_q90": calendar[-1],
        "anc_dep": anchored[MEDIAN_INDEX] - median,
        "last_dep": last - median[0],
        "recent_dep": recent_mean - median[0],
        "resid_dep": residual[MEDIAN_INDEX] - median,
        "resid_width": residual[-1] - residual[0],
        "raw_dep": raw[MEDIAN_INDEX] - median,
        "raw_width": raw[-1] - raw[0],
    }
    for name in SITE_FEATURES:
        columns[name] = float("nan") if site is None else site.get(name, float("nan"))
    for key in CROP_KEYS:
        columns[f"is_{key}"] = float(key == crop)
    out = np.empty((horizon, len(FEATURES)))
    for j, name in enumerate(FEATURES):
        out[:, j] = columns[name]
    return out


@dataclass
class TreeEnsemble:
    """Sum of regression trees, evaluated with numpy.

    Each tree is a dict of equal-length arrays over its nodes: `feature`,
    `threshold`, `missing_left`, `left`, `right`, `leaf`, `value`. A row goes left
    when its feature is at or below the threshold, or is NaN and `missing_left`.
    """

    baseline: float
    trees: list[dict[str, np.ndarray]]
    features: tuple[str, ...] = FEATURES
    #: The optional feature groups the trees were fitted with (v2); empty for v1.
    groups: tuple[str, ...] = ()

    def predict(self, rows: np.ndarray) -> np.ndarray:
        rows = np.atleast_2d(np.asarray(rows, dtype=float))
        out = np.full(rows.shape[0], self.baseline)
        index = np.arange(rows.shape[0])
        for tree in self.trees:
            node = np.zeros(rows.shape[0], dtype=int)
            active = ~tree["leaf"][node]
            while active.any():
                at = node[active]
                value = rows[index[active], tree["feature"][at]]
                go_left = np.where(
                    np.isnan(value), tree["missing_left"][at], value <= tree["threshold"][at]
                )
                node[active] = np.where(go_left, tree["left"][at], tree["right"][at])
                active = ~tree["leaf"][node]
            out += tree["value"][node]
        return out

    @classmethod
    def from_sklearn(
        cls, model: Any, features: Sequence[str] = FEATURES, groups: Sequence[str] = ()
    ) -> TreeEnsemble:
        """From a fitted `HistGradientBoostingRegressor` (numeric features only)."""
        trees = []
        for (predictor,) in model._predictors:
            nodes = predictor.nodes
            if nodes["is_categorical"].any():
                raise ValueError("categorical splits are not supported")
            trees.append(
                {
                    "feature": nodes["feature_idx"].astype(int),
                    "threshold": nodes["num_threshold"].astype(float),
                    "missing_left": nodes["missing_go_to_left"].astype(bool),
                    "left": nodes["left"].astype(int),
                    "right": nodes["right"].astype(int),
                    "leaf": nodes["is_leaf"].astype(bool),
                    "value": nodes["value"].astype(float),
                }
            )
        return cls(
            float(np.ravel(model._baseline_prediction)[0]), trees, tuple(features), tuple(groups)
        )

    @classmethod
    def fit(
        cls,
        rows: np.ndarray,
        target: np.ndarray,
        groups: Sequence[str] = (),
        params: Mapping[str, Any] | None = None,
    ) -> TreeEnsemble:
        """Fit with scikit-learn (a training-time dependency only).

        `rows` has the columns of `feature_names(groups)`; `params` overrides
        `TREE_PARAMS`.
        """
        from sklearn.ensemble import HistGradientBoostingRegressor

        names = feature_names(groups)
        if rows.shape[1] != len(names):
            raise ValueError(f"rows have {rows.shape[1]} columns, the features {len(names)}")
        keep = np.isfinite(target)
        rows = rows[keep].copy()
        # A column missing throughout (a crop's own rows of a group that does not apply
        # to it) cannot be binned; as a constant it is never split on, as intended.
        rows[:, np.isnan(rows).all(axis=0)] = 0.0
        model = HistGradientBoostingRegressor(**{**TREE_PARAMS, **(params or {})})
        model.fit(rows, target[keep])
        return cls.from_sklearn(model, names, groups)

    def to_dict(self) -> dict[str, Any]:
        def node_list(tree: dict[str, np.ndarray]) -> dict[str, list[Any]]:
            return {
                "feature": tree["feature"].tolist(),
                "threshold": [None if not np.isfinite(v) else float(v) for v in tree["threshold"]],
                "missing_left": [int(v) for v in tree["missing_left"]],
                "left": tree["left"].tolist(),
                "right": tree["right"].tolist(),
                "leaf": [int(v) for v in tree["leaf"]],
                "value": [float(v) for v in tree["value"]],
            }

        payload: dict[str, Any] = {
            "baseline": self.baseline,
            "features": list(self.features),
            "trees": [node_list(tree) for tree in self.trees],
        }
        if self.groups:
            payload["groups"] = list(self.groups)
        return payload

    @classmethod
    def from_dict(
        cls, payload: Mapping[str, Any], expected_features: Sequence[str] | None = None
    ) -> TreeEnsemble:
        """`expected_features` checks an ensemble on another feature list (the
        deviation model); by default it must be the correction's."""
        features = tuple(payload["features"])
        groups = tuple(payload.get("groups", ()))
        expected = feature_names(groups) if expected_features is None else tuple(expected_features)
        if features != expected:
            raise ValueError("the ensemble was fitted on a different feature list")
        trees = [
            {
                "feature": np.asarray(tree["feature"], dtype=int),
                "threshold": np.asarray(
                    [np.inf if v is None else v for v in tree["threshold"]], dtype=float
                ),
                "missing_left": np.asarray(tree["missing_left"], dtype=bool),
                "left": np.asarray(tree["left"], dtype=int),
                "right": np.asarray(tree["right"], dtype=int),
                "leaf": np.asarray(tree["leaf"], dtype=bool),
                "value": np.asarray(tree["value"], dtype=float),
            }
            for tree in payload["trees"]
        ]
        return cls(float(payload["baseline"]), trees, features, groups)


#: A band scale for the horizon steps of one window: one number, one per step, or a
#: split band's `(lower, upper)` pair of those (v3).
StepScale = float | np.ndarray | tuple[float | np.ndarray, float | np.ndarray]


def apply_correction(
    anchored: np.ndarray, correction: np.ndarray, band_scale: StepScale = 1.0
) -> np.ndarray:
    """The anchored fan `(n_levels, horizon)` shifted by `correction` per step, its
    spread around the median scaled by `band_scale`.

    For a split band (`band_scale` a `(lower, upper)` pair) the levels below the
    median are scaled by the first, those above it by the second. A step the trees
    could not score (NaN) keeps the anchored median.
    """
    fan = np.asarray(anchored, dtype=float)
    shift = np.where(np.isfinite(correction), correction, 0.0)
    median = fan[MEDIAN_INDEX] + shift
    spread = fan - fan[MEDIAN_INDEX][None, :]
    if isinstance(band_scale, tuple):
        lower, upper = (np.asarray(side, dtype=float) for side in band_scale)
        below = np.arange(fan.shape[0])[:, None] < MEDIAN_INDEX
        return np.asarray(median[None, :] + np.where(below, lower, upper) * spread)
    return np.asarray(median[None, :] + band_scale * spread)


def lead_buckets(leads: np.ndarray) -> np.ndarray:
    """The `LEAD_EDGES` bucket of each lead in days (0 up to and including 30 days)."""
    return np.asarray(np.digitize(np.asarray(leads, dtype=float), LEAD_EDGES, right=True))


#: A crop's band scale as a model file holds it: one number (per crop), one per lead
#: bucket (per crop and lead), or a split band's two sides, each of either kind (v3).
BandScale = float | list[float] | dict[str, float | list[float]]


def step_band_scale(scale: BandScale, leads: np.ndarray) -> StepScale:
    """A crop's band scale per horizon step: one number, one per lead bucket, or for a
    split band the `(lower, upper)` pair of those (`apply_correction`)."""
    if isinstance(scale, dict):
        return (_side_scale(scale["lower"], leads), _side_scale(scale["upper"], leads))
    return _side_scale(scale, leads)


def _side_scale(scale: float | Sequence[float], leads: np.ndarray) -> float | np.ndarray:
    if isinstance(scale, (int, float)):
        return float(scale)
    return np.asarray(np.asarray(scale, dtype=float)[lead_buckets(leads)])


def fit_band_scales(
    crops: Sequence[str],
    truth: np.ndarray,
    anchored: np.ndarray,
    correction: np.ndarray,
    target: float = TARGET_COVERAGE,
    scales: Sequence[float] = BAND_SCALES,
    leads: np.ndarray | None = None,
    split: bool = False,
) -> dict[str, Any]:
    """Per crop, the smallest scale whose 10-90 % band holds `target` of the truths.

    `anchored` is `(n_steps, n_levels)`, `correction` the out-of-fold correction per
    step — out of fold, or the band is calibrated on the trees' own training error
    and comes out too narrow. Measured on the fit seasons (leave one out), this took
    per-crop coverage from 60-83 % to 77-82 % for 0.7 % CRPS.

    With `leads`, one scale per lead bucket (`LEAD_EDGES`; a bucket with fewer than
    `MIN_BUCKET_STEPS` steps keeps the crop's scale). With `split` (v3), the two sides
    of the band are scaled apart, each the smallest scale that leaves at most half of
    `1 - target` of the truths beyond its edge: `{"lower": ..., "upper": ...}`.
    """
    labels = np.asarray(crops)
    keep = np.isfinite(truth) & np.isfinite(anchored).all(axis=1)
    tail = (1.0 - target) / 2.0

    def holds(y: np.ndarray, band: np.ndarray, side: str) -> bool:
        if side == "lower":
            return bool(np.mean(y < band[0]) <= tail)
        if side == "upper":
            return bool(np.mean(y > band[-1]) <= tail)
        return bool(np.mean((y >= band[0]) & (y <= band[-1])) >= target)

    def smallest(rows: np.ndarray, side: str) -> float:
        y = truth[rows]
        fan = anchored[rows].T
        shift = np.where(np.isfinite(correction[rows]), correction[rows], 0.0)
        for scale in scales:
            if holds(y, apply_correction(fan, shift, scale), side):
                return float(scale)
        return float(scales[-1])

    def fitted(rows: np.ndarray, side: str) -> float | list[float]:
        overall = smallest(rows, side)
        if leads is None:
            return overall
        buckets = lead_buckets(leads)
        return [
            smallest(rows & (buckets == b), side)
            if (rows & (buckets == b)).sum() >= MIN_BUCKET_STEPS
            else overall
            for b in range(len(LEAD_EDGES) + 1)
        ]

    out: dict[str, Any] = {}
    for crop in sorted(set(labels[keep].tolist())):
        rows = keep & (labels == crop)
        if split:
            out[str(crop)] = {"lower": fitted(rows, "lower"), "upper": fitted(rows, "upper")}
        else:
            out[str(crop)] = fitted(rows, "both")
    return out


__all__ = [
    "CROP_KEYS",
    "FEATURES",
    "FEATURE_GROUPS",
    "LEAD_EDGES",
    "SITE_COVARIATES",
    "SITE_FEATURES",
    "TREE_PARAMS",
    "BandScale",
    "FeatureGroup",
    "StepScale",
    "TreeEnsemble",
    "apply_correction",
    "feature_names",
    "field_memory",
    "fit_band_scales",
    "group_features",
    "lead_buckets",
    "register_group",
    "season_start",
    "site_features",
    "step_band_scale",
    "step_features",
    "window_covariates",
]
