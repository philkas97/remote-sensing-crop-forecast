"""Reference forecasters.

A foundation model's score means nothing on its own. These are the baselines it has
to beat, and on seasonal vegetation curves they are not weak: a growth curve is
smooth and strongly autocorrelated, so persistence and linear extrapolation both do
respectably over a short horizon.

Each returns the same `(n_targets, n_levels, horizon)` quantile array as TiRex-2, so
the evaluation harness treats them identically. Deterministic baselines emit the same
value at every quantile level, which correctly scores as maximally overconfident.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow
from remote_sensing_crop_forecast.forecast.metrics import MEDIAN_INDEX, QUANTILE_LEVELS

N_LEVELS = len(QUANTILE_LEVELS)


class Baseline:
    """Common interface: a window in, quantiles out."""

    name = "baseline"

    def predict(self, window: ForecastWindow) -> np.ndarray:
        raise NotImplementedError

    @staticmethod
    def _broadcast(point: np.ndarray) -> np.ndarray:
        """Turn `(n_targets, horizon)` point predictions into a quantile array."""
        return np.repeat(point[:, None, :], N_LEVELS, axis=1)


class LastValue(Baseline):
    """Persistence: carry the last observed value forward.

    The hardest baseline to beat at short horizons, because vegetation changes
    slowly relative to a five-day step.
    """

    name = "last_value"

    def predict(self, window: ForecastWindow) -> np.ndarray:
        point = np.empty((window.target_context.shape[0], window.horizon))
        for i, series in enumerate(window.target_context):
            finite = series[np.isfinite(series)]
            point[i, :] = finite[-1] if finite.size else np.nan
        return self._broadcast(point)


class ContextMean(Baseline):
    """Predict the context mean. Weak, but exposes targets with no real dynamics."""

    name = "context_mean"

    def predict(self, window: ForecastWindow) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            means = np.nanmean(window.target_context, axis=1)
        point = np.repeat(means[:, None], window.horizon, axis=1)
        return self._broadcast(point)


class LinearTrend(Baseline):
    """Extrapolate a least-squares line fitted to the recent context.

    Strong during the steep growth phase and badly wrong across the seasonal peak,
    where it keeps climbing while the canopy has started to senesce. That failure is
    informative: it is exactly the turning point a useful model must handle.
    """

    name = "linear_trend"

    def __init__(self, window_size: int = 8) -> None:
        self.window_size = window_size

    def predict(self, window: ForecastWindow) -> np.ndarray:
        horizon = window.horizon
        point = np.empty((window.target_context.shape[0], horizon))

        for i, series in enumerate(window.target_context):
            recent = series[-self.window_size :]
            steps = np.arange(len(recent), dtype=float)
            finite = np.isfinite(recent)
            if finite.sum() < 2:
                fallback = series[np.isfinite(series)]
                point[i, :] = fallback[-1] if fallback.size else np.nan
                continue
            slope, intercept = np.polyfit(steps[finite], recent[finite], 1)
            future = np.arange(len(recent), len(recent) + horizon, dtype=float)
            point[i, :] = slope * future + intercept

        return self._broadcast(point)


class SeasonalNaive(Baseline):
    """Repeat the value one season back.

    Needs a context at least as long as the seasonal period, so at a 5-day cadence a
    full year is 73 steps. With shorter contexts it degrades to persistence, which is
    reported rather than hidden.
    """

    name = "seasonal_naive"

    def __init__(self, period: int = 73) -> None:
        self.period = period

    def predict(self, window: ForecastWindow) -> np.ndarray:
        context = window.target_context
        horizon = window.horizon
        point = np.empty((context.shape[0], horizon))

        for i, series in enumerate(context):
            for h in range(horizon):
                index = len(series) - self.period + h
                value = series[index] if 0 <= index < len(series) else np.nan
                if not np.isfinite(value):
                    finite = series[np.isfinite(series)]
                    value = finite[-1] if finite.size else np.nan
                point[i, h] = value

        return self._broadcast(point)


class GDDLogisticGrowth(Baseline):
    """Extrapolate a logistic growth curve fitted against accumulated heat, not time.

    A physically-motivated baseline rather than a statistical one: canopy expansion
    before closure tracks accumulated temperature fairly deterministically (absent a
    management event), which is exactly where `LastValue`/`LinearTrend` are weakest —
    see docs/research/forecasting.md's green_up phase table (MASE ~9-17 there, ~0.7 in
    `stable`). Needs `gdd_cumulative` as a selected past covariate (`FeatureSpec.
    past_covariates` + `features.GREEN_UP_COVARIATES`); returns NaN, scored as
    unscorable rather than raising, when it is not present — the same degrade
    `evaluate.py` already handles for a forecaster that cannot answer.

    Fits `L / (1 + exp(-k*(gdd - gdd_mid)))` per target row via the standard
    logistic-to-linear substitution `log(y/(L-y)) = k*gdd - k*gdd_mid`, which turns a
    3-parameter nonlinear fit into an ordinary least-squares line (`np.polyfit`, same
    tool `LinearTrend` already uses) once the ceiling `L` is fixed from the context's
    own observed maximum. This is a curve *shape*, not a calibrated crop model — no
    literature parameter table, no sowing date, no water/nutrient limitation. It is
    the shape a WOFOST/APSIM-style thermal-time phenology component assumes for the
    green-up segment specifically, at a fraction of the integration cost (see
    docs/adr/0008-homemade-tirex2-finetuning.md's sibling research on process-based
    models for why running one of those directly was not chosen here).

    Designed for unbounded-growth targets (LAI, biomass) rather than bounded indices
    (NDVI) that saturate independently of GDD — see ADR-0004 on that distinction.
    Future GDD is never read from a covariate (it would not exist in a live forecast
    anyway): it is extrapolated from the context's own recent accumulation rate, the
    same "only use what is knowable now" discipline `LinearTrend` follows for the
    target itself.

    First measurement (12 points, n=28 green_up, docs/research/forecasting.md "Stand
    der Umsetzung") is negative — worse than every other baseline, including in
    green_up, and badly wrong in senescence (a pure growth curve structurally cannot
    represent a decline). Left unrefined pending the wider `history`-stratum sample:
    n=28 is exactly the kind of count this project's own docs warn against concluding
    from.
    """

    name = "gdd_logistic"

    #: Headroom above the context's observed maximum, so the fitted ceiling is never
    #: equal to an observed value (which would make the logit transform blow up).
    ceiling_headroom = 0.95
    min_fit_points = 4

    def predict(self, window: ForecastWindow) -> np.ndarray:
        horizon = window.horizon
        point = np.full((window.target_context.shape[0], horizon), np.nan)

        if window.past_context is None or "gdd_cumulative" not in window.past_covariate_names:
            return self._broadcast(point)
        gdd_index = window.past_covariate_names.index("gdd_cumulative")
        gdd = window.past_context[gdd_index]

        gdd_finite = np.flatnonzero(np.isfinite(gdd))
        context_length = window.context_length
        if gdd_finite.size >= 2:
            first, last = gdd_finite[0], gdd_finite[-1]
            rate = (gdd[last] - gdd[first]) / max(last - first, 1)
            steps_ahead = context_length - last + np.arange(horizon)
            gdd_horizon = gdd[last] + rate * steps_ahead
        else:
            gdd_horizon = None

        for i, series in enumerate(window.target_context):
            point[i, :] = self._predict_one(series, gdd, gdd_horizon, horizon)

        return self._broadcast(point)

    def _predict_one(
        self, series: np.ndarray, gdd: np.ndarray, gdd_horizon: np.ndarray | None, horizon: int
    ) -> np.ndarray:
        finite = np.isfinite(series) & np.isfinite(gdd)
        fallback_value = series[np.isfinite(series)]
        fallback = fallback_value[-1] if fallback_value.size else np.nan

        if gdd_horizon is None or finite.sum() < self.min_fit_points:
            return np.full(horizon, fallback)

        y, x = series[finite], gdd[finite]
        if np.ptp(x) < 1e-6 or np.nanmax(y) <= 0:
            return np.full(horizon, fallback)

        ceiling = np.nanmax(y) / self.ceiling_headroom
        y_clipped = np.clip(y, 1e-6, ceiling - 1e-6)
        logit = np.log(y_clipped / (ceiling - y_clipped))
        slope, intercept = np.polyfit(x, logit, 1)

        z = slope * gdd_horizon + intercept
        return np.asarray(ceiling / (1.0 + np.exp(-z)), dtype=float)


class DoubleLogisticPhenology(Baseline):
    """Fit the whole seasonal curve — rise *and* fall — and extrapolate it.

    The forecaster to reach for when TiRex-2 is not an option. Everything else in this
    module is a naive rule; this is a model, and it is the standard one for land-surface
    phenology (a double sigmoid: one logistic climbing out of bare soil, one subtracting
    the senescence).

    It exists because `GDDLogisticGrowth` failed for a structural reason rather than a
    tuning one. Measured on 4434 windows it was the worst baseline of all — LAI MAE
    1.478 against 0.823 for persistence, 2.457 in senescence — with a bias of +0.79,
    because a single growth logistic has no descending branch and therefore keeps
    growing wherever the real stand ripens. docs/research/forecasting.md names the fix
    in as many words: a double-sigmoid or Beta-Richards shape with a senescence half.

        y(t) = base + amplitude * [ sigmoid(k_rise * (t - t_rise))
                                    - sigmoid(k_fall * (t - t_fall)) ]

    Six parameters against a context of 24 steps that is typically 60 % observed is a
    fragile fit, so it is seeded from `crop_cycle.detect_cycle` — the rise, peak and
    collapse already measured on this very series — and bounded rather than started
    from nothing. Where the fit does not converge it degrades to the last observed
    value instead of returning a confident curve, the same contract `GDDLogisticGrowth`
    follows.

    Unlike the GDD baseline this needs no covariates at all: it reads the target's own
    history. That is deliberate — a fallback forecaster should not depend on the
    weather pipeline being up.
    """

    name = "double_logistic"

    min_fit_points = 8
    #: Steepness bounds, in units of 1/step. Below this the curve is a straight line
    #: and the fit is unidentifiable; above it, a step function through the noise.
    slope_bounds = (0.02, 2.0)

    def __init__(self, fit_steps: int | None = None) -> None:
        #: Fit only the trailing `fit_steps` of the context. One double sigmoid
        #: describes one season, so restricting a six-year context to the last 36
        #: steps (180 days) looked like the obvious repair — and measured worse on the
        #: same 369 winter-wheat windows at every origin (MAE 1.82 -> 2.06 in April,
        #: 1.73 -> 2.22 in May, 1.33 -> 1.37 in June; 73 steps is worse still in
        #: April and June). 180 days back from mid-April
        #: is the autumn emergence and the winter dip, which the curve then reads as
        #: this season's rise and fall. Off by default; on season horizons the
        #: reference is the climatology, not this curve.
        self.fit_steps = fit_steps

    def predict(self, window: ForecastWindow) -> np.ndarray:
        horizon = window.horizon
        point = np.full((window.target_context.shape[0], horizon), np.nan)
        for row, series in enumerate(window.target_context):
            recent = series if self.fit_steps is None else series[-self.fit_steps :]
            point[row, :] = self._predict_one(recent, horizon)
        return self._broadcast(point)

    @staticmethod
    def _curve(
        t: np.ndarray,
        base: float,
        amplitude: float,
        t_rise: float,
        k_rise: float,
        t_fall: float,
        k_fall: float,
    ) -> np.ndarray:
        rise = 1.0 / (1.0 + np.exp(-np.clip(k_rise * (t - t_rise), -50, 50)))
        fall = 1.0 / (1.0 + np.exp(-np.clip(k_fall * (t - t_fall), -50, 50)))
        return np.asarray(base + amplitude * (rise - fall), dtype=float)

    def _predict_one(self, series: np.ndarray, horizon: int) -> np.ndarray:
        finite = np.isfinite(series)
        observed = series[finite]
        fallback = observed[-1] if observed.size else np.nan
        if observed.size < self.min_fit_points:
            return np.full(horizon, fallback)

        t = np.flatnonzero(finite).astype(float)
        y = observed
        context_length = series.size
        future = np.arange(context_length, context_length + horizon, dtype=float)

        base = float(np.percentile(y, 10))
        peak = float(y.max())
        amplitude = peak - base
        if amplitude <= 0:
            return np.full(horizon, fallback)
        peak_t = float(t[int(np.argmax(y))])

        seed = [base, amplitude, max(t[0], peak_t - 6.0), 0.3, peak_t + 6.0, 0.3]
        lower = [
            base - amplitude,
            0.1 * amplitude,
            t[0] - 20.0,
            self.slope_bounds[0],
            t[0],
            self.slope_bounds[0],
        ]
        upper = [
            base + 0.5 * amplitude,
            3.0 * amplitude,
            future[-1],
            self.slope_bounds[1],
            future[-1] + 40.0,
            self.slope_bounds[1],
        ]
        seed = [min(max(value, lo), hi) for value, lo, hi in zip(seed, lower, upper, strict=True)]

        try:
            from scipy.optimize import curve_fit

            params, _ = curve_fit(self._curve, t, y, p0=seed, bounds=(lower, upper), maxfev=4000)
        except (RuntimeError, ValueError, ImportError):
            # A non-converging fit is a normal outcome on a short, cloudy context.
            return np.full(horizon, fallback)

        predicted = self._curve(future, *params)
        if not np.all(np.isfinite(predicted)):
            return np.full(horizon, fallback)
        # The retrieval cannot go below bare ground; a fitted tail that dives past it
        # is the extrapolation running away, not the stand.
        floor = min(base, float(np.min(y)))
        return np.asarray(np.clip(predicted, floor, None), dtype=float)


class SeasonalClimatology(Baseline):
    """What this crop usually looks like on this date, in other fields and seasons.

    The reference every long-horizon forecast has to beat, and the one this module
    lacked while the season backtest asked for forecasts three and a half months out.
    Persistence and a context mean are short-horizon references; a forecast from
    15 April to 31 July crosses green-up, peak and harvest, and the honest question
    is whether a model knows more about *this* field than the crop's calendar does.

    Fitted, not derived from the window: `fit` pools every observed value of the
    target within `half_width_days` of each day of the year, over a set of curves
    from **other seasons** (the caller decides which — never the scored one), and
    stores the nine quantile levels per day. The fan is therefore the spread across
    fields and years, which makes this a probabilistic baseline with a real CRPS
    rather than a point forecast scored as maximally overconfident.

    It ignores the context entirely. `AnchoredClimatology` is the version that
    starts from where the field is.
    """

    name = "climatology"

    #: Fewer pooled observations than this and a day's quantiles are noise; the day
    #: is left NaN rather than reported with confidence it does not have.
    min_samples = 20

    def __init__(self, tables: Mapping[str, np.ndarray]) -> None:
        #: target -> `(366, n_levels)` quantiles, row `doy - 1`.
        self.tables = dict(tables)

    @classmethod
    def fit(
        cls,
        curves: Mapping[str, Sequence[pd.Series]],
        half_width_days: int = 10,
        max_half_width_days: int = 30,
    ) -> SeasonalClimatology:
        """One quantile table per target from observed series with a DatetimeIndex.

        NaN in a curve is "not observed" and contributes nothing. Pooling over a
        ±`half_width_days` window, circular across the new year, is what makes the
        table usable at a daily resolution from a few hundred clear scenes.

        A day with fewer than `min_samples` in that window widens it in 5-day steps up
        to ±`max_half_width_days` before it is left NaN. For a crop with few fields a
        cloudy month otherwise punches a hole into the middle of its season, and every
        forecast across it loses those steps. Days that fill at the base width are
        unaffected.
        """
        widths = [
            *range(half_width_days, max_half_width_days, 5),
            max(half_width_days, max_half_width_days),
        ]
        tables: dict[str, np.ndarray] = {}
        for target, series_list in curves.items():
            days: list[np.ndarray] = []
            values: list[np.ndarray] = []
            for series in series_list:
                finite = series.dropna()
                if finite.empty:
                    continue
                days.append(pd.DatetimeIndex(finite.index).dayofyear.to_numpy())
                values.append(finite.to_numpy(dtype=float))
            table = np.full((366, N_LEVELS), np.nan)
            if days:
                day = np.concatenate(days)
                value = np.concatenate(values)
                for row in range(366):
                    distance = np.abs(day - (row + 1))
                    distance = np.minimum(distance, 366 - distance)
                    for width in widths:
                        pooled = value[distance <= width]
                        if pooled.size >= cls.min_samples:
                            table[row] = np.quantile(pooled, QUANTILE_LEVELS)
                            break
            tables[target] = table
        return cls(tables)

    def quantiles_on(self, target: str, dates: pd.DatetimeIndex) -> np.ndarray:
        """`(len(dates), n_levels)` climatological quantiles, NaN for an unfitted target."""
        table = self.tables.get(target)
        if table is None:
            return np.full((len(dates), N_LEVELS), np.nan)
        return np.asarray(table[pd.DatetimeIndex(dates).dayofyear.to_numpy() - 1])

    def predict(self, window: ForecastWindow) -> np.ndarray:
        dates = window.timestamps[window.context_length :]
        return np.stack(
            [self.quantiles_on(target, dates).T for target in window.target_names], axis=0
        )


class AnchoredClimatology(Baseline):
    """Climatology that starts from the field's last observation and relaxes to it.

    The field's departure from the crop calendar at its last clear scene is carried
    forward and decays with an e-folding time `timescale_days` — the anomaly follows
    an Ornstein-Uhlenbeck process around the climatological median. The fan follows
    from the same process: zero width at the anchor, widening as
    `sqrt(1 - exp(-2 lag / timescale))` towards the full climatological spread. So a
    forecast for next week is mostly this field, and one for the end of July mostly
    the crop.

    Lags are counted from the last *observed* step, not from the context's end: when
    the context closes on a cloud gap the anchor is older than the forecast date, and
    pretending otherwise is the trailing fill `FeatureSpec.extrapolate_context_tail`
    exists to avoid.

    `timescale_days` is a parameter, not a constant: `fit_timescale` picks it on
    windows from the climatology's own seasons, never on the scored ones.
    """

    name = "climatology_anchored"

    def __init__(self, climatology: SeasonalClimatology, timescale_days: float = 30.0) -> None:
        self.climatology = climatology
        self.timescale_days = timescale_days

    def predict(self, window: ForecastWindow) -> np.ndarray:
        horizon_dates = pd.DatetimeIndex(window.timestamps[window.context_length :])
        out = np.full((len(window.target_names), N_LEVELS, window.horizon), np.nan)
        for row, target in enumerate(window.target_names):
            fan = self.climatology.quantiles_on(target, horizon_dates)  # (H, levels)
            context = window.target_context[row]
            seen = np.flatnonzero(np.isfinite(context) & (window.observed_context > 0))
            if seen.size == 0:
                out[row] = fan.T
                continue
            last = int(seen[-1])
            anchor_date = pd.DatetimeIndex([window.timestamps[last]])
            anchor_median = self.climatology.quantiles_on(target, anchor_date)[0, MEDIAN_INDEX]
            anomaly = context[last] - anchor_median
            if not np.isfinite(anomaly):
                out[row] = fan.T
                continue
            lag_days = (horizon_dates - anchor_date[0]).days.to_numpy(dtype=float)
            decay = np.exp(-lag_days / self.timescale_days)
            median = fan[:, MEDIAN_INDEX]
            spread = np.sqrt(1.0 - decay**2)
            quantiles = (median + anomaly * decay)[:, None] + (fan - median[:, None]) * spread[
                :, None
            ]
            out[row] = quantiles.T
        return out

    @classmethod
    def fit_timescale(
        cls,
        climatology: SeasonalClimatology,
        windows: Sequence[ForecastWindow],
        candidates: Sequence[float] = (10.0, 20.0, 30.0, 45.0, 60.0, 90.0, 150.0),
    ) -> AnchoredClimatology:
        """The candidate with the lowest median-forecast MAE over `windows`.

        Selected on MAE because the median is what the timescale moves; the fan's
        width follows from it. Pass windows from the seasons the climatology was
        fitted on — choosing the timescale on the scored windows would tune the
        baseline on its own test.
        """
        best_scale, best_error = candidates[0], float("inf")
        for scale in candidates:
            model = cls(climatology, scale)
            errors = []
            for window in windows:
                median = model.predict(window)[:, MEDIAN_INDEX, :]
                truth = window.target_horizon
                valid = np.isfinite(truth) & np.isfinite(median)
                if valid.any():
                    errors.append(float(np.mean(np.abs(truth[valid] - median[valid]))))
            error = float(np.mean(errors)) if errors else float("inf")
            if error < best_error:
                best_scale, best_error = scale, error
        return cls(climatology, best_scale)


#: Instantiated in the order they are reported. `DoubleLogisticPhenology` is in here
#: rather than opt-in because it is the answer to "what do we run when TiRex-2 is not
#: available" — a default that has to be remembered is not a fallback.
DEFAULT_BASELINES: tuple[Baseline, ...] = (
    LastValue(),
    DoubleLogisticPhenology(),
    ContextMean(),
    LinearTrend(),
)

__all__ = [
    "DEFAULT_BASELINES",
    "AnchoredClimatology",
    "Baseline",
    "ContextMean",
    "DoubleLogisticPhenology",
    "GDDLogisticGrowth",
    "LastValue",
    "LinearTrend",
    "SeasonalClimatology",
    "SeasonalNaive",
]
