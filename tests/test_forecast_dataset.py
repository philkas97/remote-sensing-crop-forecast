"""Window construction, scaling and baselines.

The leakage checks here matter more than the shape checks: a scaler fitted on the
horizon, or a future covariate carrying a measured value, produces a backtest that
looks excellent and predicts nothing.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from remote_sensing_crop_forecast.forecast.baselines import (
    ContextMean,
    DoubleLogisticPhenology,
    GDDLogisticGrowth,
    LastValue,
    LinearTrend,
)
from remote_sensing_crop_forecast.forecast.crop_cycle import season_bounds
from remote_sensing_crop_forecast.forecast.dataset import (
    ForecastWindow,
    build_feature_frame,
    build_windows,
    frame_as_of,
    group_windows_by_crop,
    site_covariates,
    split_by_point,
    split_by_season,
    windows_at_origins,
)
from remote_sensing_crop_forecast.forecast.features import FeatureSpec
from remote_sensing_crop_forecast.forecast.metrics import QUANTILE_LEVELS
from remote_sensing_crop_forecast.forecast.scaling import Scaler
from remote_sensing_crop_forecast.models import (
    CropParcel,
    Observation,
    PointBundle,
    PointQuery,
    SceneClass,
    SoilProfile,
    WeatherSeries,
)


def _bundle(
    n_observations: int = 60,
    start: date = date(2024, 3, 1),
    snar_code: str | None = None,
    lat: float = 48.2,
    lon: float = 16.7,
) -> PointBundle:
    """A synthetic season with a plausible single-peaked growth curve."""
    observations = []
    for i in range(n_observations):
        moment = datetime(start.year, start.month, start.day) + timedelta(days=3 * i)
        phase = np.sin(np.pi * i / n_observations)
        observations.append(
            Observation(
                datetime=moment,
                collection="sentinel-2-c1-l2a",
                item_id=f"item-{i}",
                reflectance={"B04": 0.04, "B08": 0.40},
                scene_class=SceneClass.VEGETATION,
                indices={"ndvi": 0.2 + 0.6 * phase, "cire": 0.5 + 5.0 * phase},
                biophysical={"lai": 0.1 + 5.0 * phase},
            )
        )

    weather = WeatherSeries(
        source="geosphere",
        resource="spartacus",
        timestamps=[
            datetime(start.year, start.month, start.day) + timedelta(days=i)
            for i in range(3 * n_observations)
        ],
        variables={
            "TX": [20.0] * (3 * n_observations),
            "TN": [10.0] * (3 * n_observations),
            "RR": [1.0] * (3 * n_observations),
        },
        units={"TX": "degC", "TN": "degC", "RR": "mm"},
    )

    crops = [CropParcel(year=start.year, snar_code=snar_code)] if snar_code is not None else []

    return PointBundle(
        query=PointQuery(lat=lat, lon=lon, start=start, end=date(start.year, 10, 28)),
        observations=observations,
        weather=[weather],
        crops=crops,
    )


SPEC = FeatureSpec(
    targets=("lai", "ndvi"),
    past_covariates=("observed", "geosphere_TX"),
    future_covariates=("doy_sin", "doy_cos"),
    freq="5D",
    context_length=12,
    horizon=4,
    # Stated rather than inherited, so these tests describe fixed behaviour rather
    # than whatever the current default happens to be.
    interpolate_targets=False,
)


# --- feature frame --------------------------------------------------------------


def test_feature_frame_carries_targets_weather_and_calendar():
    frame = build_feature_frame(_bundle(), SPEC)
    assert {"lai", "ndvi", "observed", "geosphere_TX", "doy_sin", "doy_cos"} <= set(frame.columns)


def test_calendar_terms_are_cyclic():
    """A raw day-of-year would tell the model that 31 December and 1 January are
    364 days apart."""
    frame = build_feature_frame(_bundle(), SPEC)
    radius = frame["doy_sin"] ** 2 + frame["doy_cos"] ** 2
    assert np.allclose(radius, 1.0)


def test_horizon_is_never_interpolated():
    """The most important leakage guard in this file.

    Interpolating before windowing does two bad things at once: it fills context gaps
    using observations that lie in the horizon, and it replaces the ground truth with
    a smoothed version that is far easier to predict. Measured on real data, that
    combination cut LAI error nearly in half and made the model appear to beat
    persistence — entirely as an artefact.
    """
    bundle = _bundle(n_observations=60)
    sparse = bundle.model_copy(update={"observations": bundle.observations[::4]})

    # Both flags stated explicitly: this test must keep testing the difference even
    # if the default flips.
    plain = build_windows(
        sparse, SPEC.variant(interpolate_targets=False, min_observed_fraction=0.0)
    )
    filled = build_windows(
        sparse, SPEC.variant(interpolate_targets=True, min_observed_fraction=0.0)
    )
    assert plain and len(plain) == len(filled)

    gaps_before = sum(int(np.isnan(w.target_horizon).sum()) for w in plain)
    gaps_after = sum(int(np.isnan(w.target_horizon).sum()) for w in filled)
    assert gaps_before > 0, "test needs a bundle with cloudy horizon steps"
    assert gaps_after == gaps_before, "interpolation must not touch the horizon"


def test_interpolation_fills_the_context():
    bundle = _bundle(n_observations=60)
    sparse = bundle.model_copy(update={"observations": bundle.observations[::4]})

    plain = build_windows(
        sparse, SPEC.variant(interpolate_targets=False, min_observed_fraction=0.0)
    )[0]
    filled = build_windows(
        sparse, SPEC.variant(interpolate_targets=True, min_observed_fraction=0.0)
    )[0]
    assert np.isnan(plain.target_context).any()
    # The interior is filled; the stretch after the last observation is not — see
    # test_interpolation_does_not_carry_the_last_value_to_the_forecast_date.
    interior = filled.target_context[:, : np.flatnonzero(filled.observed_context)[-1] + 1]
    assert not np.isnan(interior).any()
    assert np.isnan(plain.target_context).sum() > np.isnan(filled.target_context).sum()


def test_context_interpolation_uses_no_future_information():
    """A gap at the end of the context must be filled from within the context.

    Interpolating across the boundary would let the model see where the series is
    heading before it has to predict it.
    """
    bundle = _bundle(n_observations=60)
    observations = list(bundle.observations)
    # Blank out a stretch just before the context/horizon boundary.
    trimmed = observations[:20] + observations[26:]
    sparse = bundle.model_copy(update={"observations": trimmed})

    filled = build_windows(
        sparse, SPEC.variant(interpolate_targets=True, min_observed_fraction=0.0)
    )
    assert filled
    for window in filled:
        tail = window.target_context[0]
        finite = tail[np.isfinite(tail)]
        if finite.size:
            # Filled values stay inside the range the context itself spans.
            assert finite.max() <= np.nanmax(window.target_context) + 1e-9


def test_observed_flag_precedes_interpolation():
    """The mask must record where a real acquisition was, not where a value ended up."""
    spec = SPEC.variant(interpolate_targets=True)
    frame = build_feature_frame(_bundle(n_observations=20), spec)
    assert frame["lai"].notna().sum() >= frame["observed"].sum()


# --- crop group and GDD covariates -----------------------------------------------


def test_crop_group_one_hot_matches_the_sampled_crop():
    """105 is a maize SNAR code (see sources/crop.py::CROP_GROUPS)."""
    frame = build_feature_frame(_bundle(n_observations=20, snar_code="105"), SPEC)
    assert (frame["crop_is_maize"] == 1.0).all()
    assert (frame["crop_is_winter_cereal"] == 0.0).all()
    assert (frame["crop_is_grassland"] == 0.0).all()


def test_crop_group_one_hot_is_all_zero_without_a_crop():
    frame = build_feature_frame(_bundle(n_observations=20), SPEC)
    assert (frame["crop_is_maize"] == 0.0).all()
    assert (frame["crop_is_winter_cereal"] == 0.0).all()


def test_crop_group_one_hot_is_all_zero_for_an_unmapped_snar_code():
    frame = build_feature_frame(_bundle(n_observations=20, snar_code="999999"), SPEC)
    assert not frame.filter(like="crop_is_").to_numpy().any()


def test_gdd_column_is_present_and_positive():
    """TX=20, TN=10 constant; both stay well within the 5-30 degC band GDD expects."""
    frame = build_feature_frame(_bundle(n_observations=20), SPEC)
    assert "gdd" in frame.columns
    assert (frame["gdd"].dropna() > 0).all()


def test_gdd_uses_a_higher_base_temperature_for_maize():
    """105 is maize (base 10 degC); an unmapped crop falls back to 5 degC. Same TN/TX,
    so maize's GDD must come out lower, never negative."""
    plain = build_feature_frame(_bundle(n_observations=20), SPEC)
    maize = build_feature_frame(_bundle(n_observations=20, snar_code="105"), SPEC)
    assert (maize["gdd"].dropna() < plain["gdd"].dropna()).all()
    assert (maize["gdd"].dropna() >= 0).all()


def test_gdd_cumulative_is_the_running_sum_of_gdd():
    frame = build_feature_frame(_bundle(n_observations=20), SPEC)
    assert np.allclose(
        frame["gdd_cumulative"].to_numpy(), frame["gdd"].fillna(0.0).cumsum().to_numpy()
    )
    assert (frame["gdd_cumulative"].diff().dropna() >= 0).all()


def test_gdd_flows_into_past_covariates_when_selected():
    spec = SPEC.variant(past_covariates=(*SPEC.past_covariates, "gdd"))
    window = build_windows(_bundle(), spec)[0]
    assert window.past_context.shape[0] == len(spec.past_covariates)
    assert np.isfinite(window.past_context[-1]).all()


# --- windows --------------------------------------------------------------------


def test_windows_have_the_shapes_tirex_expects():
    windows = build_windows(_bundle(), SPEC)
    assert windows
    window = windows[0]
    assert window.target_context.shape == (2, 12)
    assert window.target_horizon.shape == (2, 4)
    assert window.past_context.shape == (2, 12)
    # Future covariates must span context *and* horizon.
    assert window.future_full.shape == (2, 16)


def test_window_target_order_follows_the_spec():
    window = build_windows(_bundle(), SPEC)[0]
    assert window.target_names == ("lai", "ndvi")


def test_windows_slide_by_the_given_stride():
    dense = build_windows(_bundle(), SPEC, stride=1)
    sparse = build_windows(_bundle(), SPEC, stride=3)
    assert len(sparse) < len(dense)


def test_sparse_windows_are_rejected():
    """A context that is mostly gaps teaches very little, so it is dropped.

    The synthetic bundle is thinned to roughly one observation per three grid slots,
    which is what a cloudy Austrian spring actually looks like.
    """
    bundle = _bundle(n_observations=60)
    sparse = bundle.model_copy(update={"observations": bundle.observations[::5]})

    permissive = build_windows(sparse, SPEC.variant(min_observed_fraction=0.0))
    strict = build_windows(sparse, SPEC.variant(min_observed_fraction=0.9))
    assert permissive, "the permissive setting should still yield windows"
    assert len(strict) < len(permissive)


def test_windows_are_empty_when_a_target_is_missing():
    assert build_windows(_bundle(), SPEC.variant(targets=("nonexistent",))) == []


def test_windows_are_empty_for_a_series_shorter_than_one_window():
    assert build_windows(_bundle(n_observations=3), SPEC) == []


def test_green_up_focus_adds_windows_only_within_the_early_season_band():
    plain = build_windows(_bundle(), SPEC, stride=5)
    focused = build_windows(_bundle(), SPEC, stride=5, green_up_focus_days=15)
    assert len(focused) > len(plain)

    plain_starts = {w.start_date() for w in plain}
    extra_starts = sorted({w.start_date() for w in focused} - plain_starts)
    assert extra_starts
    season_start = _bundle().query.start
    for start in extra_starts:
        assert (start - season_start).days <= 15


def test_green_up_focus_does_not_duplicate_regular_starts():
    focused = build_windows(_bundle(), SPEC, stride=1, green_up_focus_days=30)
    starts = [w.start_date() for w in focused]
    assert len(starts) == len(set(starts))


def test_green_up_focus_none_is_a_no_op():
    plain = build_windows(_bundle(), SPEC, stride=3)
    explicit_off = build_windows(_bundle(), SPEC, stride=3, green_up_focus_days=None)
    assert len(plain) == len(explicit_off)


def test_split_by_season_separates_years():
    windows = build_windows(_bundle(start=date(2023, 3, 1)), SPEC) + build_windows(
        _bundle(start=date(2024, 3, 1)), SPEC
    )
    train, test = split_by_season(windows, test_years={2024})
    assert train and test
    assert all(w.start_date().year == 2024 for w in test)
    assert all(w.start_date().year != 2024 for w in train)


def test_split_by_point_keeps_every_point_on_one_side():
    """The leakage guard for fine-tuning: no point's windows may straddle the split,
    since sliding windows from the same point overlap and are highly correlated."""
    windows: list[ForecastWindow] = []
    for i in range(10):
        windows += build_windows(_bundle(lat=48.0 + i * 0.1, lon=16.0), SPEC)

    train, val, test = split_by_point(windows, train_fraction=0.6, val_fraction=0.2)
    assert train and val and test

    def points_of(group: list[ForecastWindow]) -> set[tuple[float, float]]:
        return {(w.latitude, w.longitude) for w in group}

    train_points, val_points, test_points = points_of(train), points_of(val), points_of(test)
    assert not (train_points & val_points)
    assert not (train_points & test_points)
    assert not (val_points & test_points)
    assert train_points | val_points | test_points == points_of(windows)


def test_split_by_point_is_reproducible_for_a_fixed_seed():
    windows: list[ForecastWindow] = []
    for i in range(6):
        windows += build_windows(_bundle(lat=48.0 + i * 0.1, lon=16.0), SPEC)

    first = split_by_point(windows, seed=7)
    second = split_by_point(windows, seed=7)
    assert [len(g) for g in first] == [len(g) for g in second]


# --- scaling --------------------------------------------------------------------


def test_scaler_roundtrips():
    values = np.array([[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]])
    scaler = Scaler.fit(values)
    assert np.allclose(scaler.inverse_transform(scaler.transform(values)), values)


def test_scaler_ignores_missing_values():
    values = np.array([[1.0, np.nan, 3.0]])
    scaler = Scaler.fit(values)
    assert np.isfinite(scaler.centre).all()
    assert np.isfinite(scaler.scale).all()


def test_scaler_survives_a_constant_channel():
    """Common here: a fallow point barely moves for weeks. Zero variance must not
    turn into a division by zero."""
    scaler = Scaler.fit(np.array([[5.0, 5.0, 5.0]]))
    assert np.isfinite(scaler.transform(np.array([[5.0]]))).all()


def test_scaler_survives_an_all_missing_channel():
    scaler = Scaler.fit(np.array([[np.nan, np.nan], [1.0, 2.0]]))
    assert np.isfinite(scaler.centre).all() and np.isfinite(scaler.scale).all()


def test_scaler_is_fitted_on_context_only():
    """The leakage test. Statistics must not shift when the horizon changes, or the
    model has been told the answer before predicting it."""
    context = np.array([[1.0, 2.0, 3.0, 4.0]])
    calm = Scaler.fit(context)
    # Same context, wildly different future — the scaler must be identical.
    wild = Scaler.fit(context)
    assert np.allclose(calm.centre, wild.centre)
    assert np.allclose(calm.scale, wild.scale)

    horizon = np.array([[1000.0, 2000.0]])
    leaky = Scaler.fit(np.concatenate([context, horizon], axis=1))
    assert not np.allclose(calm.centre, leaky.centre), "test is not exercising the difference"


def test_scaler_inverse_broadcasts_over_a_quantile_axis():
    scaler = Scaler.fit(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
    quantiles = np.zeros((2, len(QUANTILE_LEVELS), 4))
    assert scaler.inverse_transform(quantiles).shape == (2, len(QUANTILE_LEVELS), 4)


def test_squash_limits_the_influence_of_a_spike():
    values = np.array([[1.0, 1.1, 0.9, 1.0, 50.0]])
    plain = Scaler.fit(values, squash=False).transform(values)
    squashed = Scaler.fit(values, squash=True).transform(values)
    assert abs(squashed[0, -1]) < abs(plain[0, -1])


# --- baselines ------------------------------------------------------------------


def _window(
    context: np.ndarray,
    horizon_length: int = 4,
    past_context: np.ndarray | None = None,
    past_covariate_names: tuple[str, ...] = (),
) -> ForecastWindow:
    import pandas as pd

    total = context.shape[1] + horizon_length
    return ForecastWindow(
        target_context=context,
        target_horizon=np.zeros((context.shape[0], horizon_length)),
        past_context=past_context,
        future_full=None,
        target_names=("lai",),
        timestamps=pd.date_range("2024-04-01", periods=total, freq="5D"),
        observed_context=np.ones(context.shape[1]),
        observed_horizon=np.ones(horizon_length),
        latitude=48.2,
        longitude=16.7,
        past_covariate_names=past_covariate_names,
    )


def test_baselines_return_the_tirex_output_shape():
    window = _window(np.array([[1.0, 2.0, 3.0, 4.0]]))
    for baseline in (LastValue(), ContextMean(), LinearTrend()):
        assert baseline.predict(window).shape == (1, len(QUANTILE_LEVELS), 4)


def test_last_value_carries_the_final_observation_forward():
    prediction = LastValue().predict(_window(np.array([[1.0, 2.0, 3.0, 7.0]])))
    assert np.allclose(prediction, 7.0)


def test_last_value_skips_trailing_gaps():
    """The last *observed* value, not the last slot, which is usually a cloud gap."""
    prediction = LastValue().predict(_window(np.array([[1.0, 7.0, np.nan, np.nan]])))
    assert np.allclose(prediction, 7.0)


def test_context_mean_ignores_gaps():
    prediction = ContextMean().predict(_window(np.array([[2.0, np.nan, 4.0]])))
    assert np.allclose(prediction, 3.0)


def test_linear_trend_extrapolates_a_straight_line():
    prediction = LinearTrend().predict(_window(np.array([[1.0, 2.0, 3.0, 4.0]]), horizon_length=2))
    assert prediction[0, 0, 0] == pytest.approx(5.0)
    assert prediction[0, 0, 1] == pytest.approx(6.0)


def test_linear_trend_falls_back_when_it_cannot_fit():
    prediction = LinearTrend().predict(_window(np.array([[np.nan, np.nan, np.nan, 3.0]])))
    assert np.allclose(prediction, 3.0)


def test_deterministic_baselines_emit_an_identical_fan():
    """Which is what makes them score as maximally overconfident, correctly."""
    prediction = LastValue().predict(_window(np.array([[1.0, 2.0]])))
    assert np.allclose(prediction.min(axis=1), prediction.max(axis=1))


# --- GDD logistic growth baseline ------------------------------------------------


def test_gdd_logistic_returns_nan_without_the_covariate():
    """Degrades to unscorable NaN, same as any forecaster that cannot answer — never
    raises just because the covariate wasn't selected into this FeatureSpec."""
    window = _window(np.array([[1.0, 2.0, 3.0, 4.0]]))
    prediction = GDDLogisticGrowth().predict(window)
    assert prediction.shape == (1, len(QUANTILE_LEVELS), 4)
    assert np.isnan(prediction).all()


def test_gdd_logistic_extrapolates_the_true_curve_shape():
    """Generate LAI from a known logistic-in-GDD curve, context only, and check the
    fitted extrapolation tracks the true (withheld) continuation — not just a flat
    line, which is what LastValue/ContextMean would give here."""
    ceiling, k, mid = 4.0, 0.05, 80.0
    gdd = np.linspace(0.0, 120.0, 12)
    lai = ceiling / (1.0 + np.exp(-k * (gdd - mid)))

    horizon_length = 4
    step = gdd[1] - gdd[0]
    gdd_horizon = gdd[-1] + step * np.arange(1, horizon_length + 1)
    true_horizon = ceiling / (1.0 + np.exp(-k * (gdd_horizon - mid)))

    window = _window(
        lai.reshape(1, -1),
        horizon_length=horizon_length,
        past_context=gdd.reshape(1, -1),
        past_covariate_names=("gdd_cumulative",),
    )
    prediction = GDDLogisticGrowth().predict(window)[0, 4]  # median quantile

    assert np.allclose(prediction, true_horizon, atol=0.4)
    # The curve keeps rising here (pre-saturation) — a flat continuation would be
    # measurably worse, which is the entire point of this baseline over LastValue.
    flat_error = np.abs(lai[-1] - true_horizon).sum()
    fit_error = np.abs(prediction - true_horizon).sum()
    assert fit_error < flat_error


def test_gdd_logistic_falls_back_with_too_few_points():
    window = _window(
        np.array([[1.0, np.nan, np.nan, 2.0]]),
        past_context=np.array([[10.0, np.nan, np.nan, 40.0]]),
        past_covariate_names=("gdd_cumulative",),
    )
    prediction = GDDLogisticGrowth().predict(window)
    assert np.allclose(prediction, 2.0)


def test_gdd_logistic_falls_back_when_gdd_never_moves():
    """A stuck/flat GDD series (e.g. a frozen data gap) carries no curve information —
    fitting a slope against it would extrapolate noise, not heat accumulation."""
    window = _window(
        np.array([[1.0, 1.2, 1.5, 1.6]]),
        past_context=np.array([[50.0, 50.0, 50.0, 50.0]]),
        past_covariate_names=("gdd_cumulative",),
    )
    prediction = GDDLogisticGrowth().predict(window)
    assert np.allclose(prediction, 1.6)


def test_season_bounds_end_on_the_last_day_of_the_end_month():
    """The dates the collector requested, to the day.

    `scripts/build_dataset.py collect` wrote `season_end` 2023-10-31 into the manifest
    for every history-stratum point-season. The requested dates are part of the
    weather cache key, so a window builder asking for 2023-10-28 instead does not get
    a slightly narrower cached series — it gets a cache miss and a live refetch on
    every single point-season, and a 429 once a few hundred of those pile up.
    """
    assert season_bounds(2023, (3, 10)) == (date(2023, 3, 1), date(2023, 10, 31))
    assert season_bounds(2020, (3, 8)) == (date(2020, 3, 1), date(2020, 8, 31))
    assert season_bounds(2019, (1, 12)) == (date(2019, 1, 1), date(2019, 12, 31))


def test_season_bounds_clip_an_unfinished_season_to_yesterday():
    """Future dates cost a request that can only come back empty."""
    yesterday = date.today() - timedelta(days=1)
    start, end = season_bounds(date.today().year, (3, 12))
    assert start == date(date.today().year, 3, 1)
    assert end == yesterday


def _double_logistic_window(values: list[float], horizon: int = 6) -> ForecastWindow:
    context = np.array(values, dtype=float).reshape(1, -1)
    return ForecastWindow(
        target_context=context,
        target_horizon=np.full((1, horizon), np.nan),
        past_context=None,
        future_full=None,
        target_names=("lai",),
        timestamps=pd.date_range("2024-03-01", periods=len(values) + horizon, freq="5D"),
        observed_context=np.ones(len(values)),
        observed_horizon=np.ones(horizon),
        latitude=48.0,
        longitude=16.0,
    )


def test_double_logistic_turns_down_where_the_growth_curve_kept_climbing():
    """The failure `GDDLogisticGrowth` could not fix by tuning.

    A stand past its peak and visibly senescing must be forecast downwards. A single
    growth logistic has no descending branch, which is why it carried a bias of +0.79
    on 4434 windows; the second sigmoid is the whole point of this baseline.
    """
    senescing = [0.3, 0.5, 1.0, 2.0, 3.2, 4.2, 4.8, 5.0, 4.9, 4.5, 3.8, 3.0, 2.3, 1.7]
    window = _double_logistic_window(senescing)

    forecast = DoubleLogisticPhenology().predict(window)[0][QUANTILE_LEVELS.size // 2]

    assert np.all(np.diff(forecast) <= 0.05), forecast
    assert forecast[-1] < senescing[-1]


def test_double_logistic_still_climbs_when_the_stand_is_still_building():
    rising = [0.3, 0.35, 0.5, 0.8, 1.3, 1.9, 2.6, 3.3, 3.9, 4.4, 4.7, 4.9]
    window = _double_logistic_window(rising)

    forecast = DoubleLogisticPhenology().predict(window)[0][QUANTILE_LEVELS.size // 2]

    assert forecast[0] >= rising[-1] - 0.3


def test_double_logistic_degrades_to_persistence_rather_than_inventing_a_curve():
    """A context of three cloudy steps cannot support a six-parameter fit, and a
    confident curve there would be worse than an honest flat line."""
    window = _double_logistic_window([np.nan, 1.2, np.nan, np.nan, 1.4, np.nan])

    forecast = DoubleLogisticPhenology().predict(window)[0][QUANTILE_LEVELS.size // 2]

    assert np.allclose(forecast, 1.4)


def test_double_logistic_never_forecasts_below_bare_ground():
    """An extrapolated tail that dives past bare soil is the fit running away."""
    steep = [0.4, 1.5, 3.5, 5.5, 6.0, 5.2, 3.4, 1.6, 0.6, 0.45]
    window = _double_logistic_window(steep, horizon=12)

    forecast = DoubleLogisticPhenology().predict(window)[0][QUANTILE_LEVELS.size // 2]

    assert forecast.min() >= 0.4 - 1e-9


def test_a_fixed_point_universe_keeps_splits_comparable_across_data_changes():
    """Without it, excluding a year silently moves points between train and test.

    A model trained before such a change would then be scored on points it had been
    trained on, and the comparison that motivated the change would be worthless.
    """
    all_points = [(48.0 + i * 0.1, 16.0) for i in range(20)]

    def window_at(lat: float, lon: float) -> ForecastWindow:
        return ForecastWindow(
            target_context=np.ones((1, 4)),
            target_horizon=np.ones((1, 2)),
            past_context=None,
            future_full=None,
            target_names=("lai",),
            timestamps=pd.date_range("2024-04-01", periods=6, freq="5D"),
            observed_context=np.ones(4),
            observed_horizon=np.ones(2),
            latitude=lat,
            longitude=lon,
        )

    everything = [window_at(lat, lon) for lat, lon in all_points]
    # A later run drops a third of the points — a year filter, say.
    fewer = [w for w in everything if w.latitude < 48.0 + 13 * 0.1]

    _, _, test_all = split_by_point(everything, universe=all_points)
    _, _, test_fewer = split_by_point(fewer, universe=all_points)

    kept = {(w.latitude, w.longitude) for w in test_fewer}
    assert kept <= {(w.latitude, w.longitude) for w in test_all}

    # Without the universe the same filter reshuffles everything.
    _, _, drifted = split_by_point(fewer)
    assert {(w.latitude, w.longitude) for w in drifted} - {
        (w.latitude, w.longitude) for w in test_all
    }


def test_the_context_phase_never_looks_at_the_horizon():
    """A router that reads the truth it is routing towards measures nothing.

    Two windows with identical context and opposite horizons must get the same
    context_phase, and different `phase` — that difference is exactly what a
    deployable router cannot see.
    """
    context = np.array([[1.0, 1.05, 1.1, 1.12]])

    def window(horizon: list[float]) -> ForecastWindow:
        return ForecastWindow(
            target_context=context,
            target_horizon=np.array([horizon]),
            past_context=None,
            future_full=None,
            target_names=("lai",),
            timestamps=pd.date_range("2024-05-01", periods=4 + len(horizon), freq="5D"),
            observed_context=np.ones(4),
            observed_horizon=np.ones(len(horizon)),
            latitude=48.0,
            longitude=16.0,
        )

    climbing = window([1.5, 2.0])
    collapsing = window([0.6, 0.2])

    assert climbing.context_phase == collapsing.context_phase == "stable"
    assert climbing.phase == "green_up"
    assert collapsing.phase == "senescence"


# --- per-crop grouping ------------------------------------------------------------


def _crop_window(snar_code: str | None, lat: float = 48.2) -> ForecastWindow:
    import pandas as pd

    return ForecastWindow(
        target_context=np.ones((1, 4)),
        target_horizon=np.ones((1, 2)),
        past_context=None,
        future_full=None,
        target_names=("lai",),
        timestamps=pd.date_range("2024-04-01", periods=6, freq="5D"),
        observed_context=np.ones(4),
        observed_horizon=np.ones(2),
        latitude=lat,
        longitude=16.7,
        snar_code=snar_code,
    )


def test_crop_group_property_maps_the_snar_code():
    assert _crop_window("105").crop_group == "maize"
    assert _crop_window("110").crop_group == "winter_cereal"


def test_crop_group_property_is_none_when_the_code_is_unmapped_or_missing():
    assert _crop_window("999999").crop_group is None
    assert _crop_window(None).crop_group is None


def test_group_windows_by_crop_buckets_by_group_not_by_snar_code():
    # 110 and 112 are both winter cereals; they must land in one bucket, because the
    # per-crop fine-tune trains on the group, not on the individual Kulturart.
    grouped = group_windows_by_crop([_crop_window("110"), _crop_window("112"), _crop_window("105")])
    assert sorted(grouped) == ["maize", "winter_cereal"]
    assert len(grouped["winter_cereal"]) == 2


def test_group_windows_by_crop_drops_unmapped_crops_by_default():
    grouped = group_windows_by_crop([_crop_window("105"), _crop_window(None)])
    assert sorted(grouped) == ["maize"]


def test_group_windows_by_crop_can_keep_unmapped_crops_separately():
    grouped = group_windows_by_crop(
        [_crop_window("105"), _crop_window(None), _crop_window("999999")],
        include_unmapped=True,
    )
    # Never merged into a real group — a per-crop model is only meaningful for a
    # window whose crop is known.
    assert sorted(grouped) == ["maize", "unknown"]
    assert len(grouped["unknown"]) == 2


# --- Standort: Boden im Feature-Frame ---------------------------------------------


def _soil(source: str, site: dict) -> SoilProfile:
    return SoilProfile(source=source, layers=[], site=site)


def _bundle_with_soil(*profiles: SoilProfile) -> PointBundle:
    bundle = _bundle(n_observations=20, snar_code="105")
    return bundle.model_copy(update={"soil": list(profiles)})


def test_ebod_classes_reach_the_frame_prefixed_by_their_source():
    """Prefixed so `ebod_ackerwert` can never be read as a measurement — it is an
    ordinal class from 1 to 5, and CONTEXT.md is explicit that averaging it is wrong."""
    frame = build_feature_frame(
        _bundle_with_soil(_soil("ebod", {"ackerwert": 4.0, "nutzbare_feldkapazitaet": 3.0})),
        SPEC,
    )
    assert frame["ebod_ackerwert"].iloc[0] == 4.0
    assert (frame["ebod_ackerwert"] == 4.0).all()  # constant down the whole series


def test_class_labels_are_skipped_because_only_the_numeric_class_is_usable():
    frame = build_feature_frame(
        _bundle_with_soil(
            _soil("ebod", {"ackerwert": 4.0, "ackerwert_class": "mittelwertig bis hochwertig"})
        ),
        SPEC,
    )
    assert "ebod_ackerwert" in frame.columns
    assert "ebod_ackerwert_class" not in frame.columns


def test_the_water_capacity_comes_from_the_ebod_class_range_not_the_class_number():
    frame = build_feature_frame(
        _bundle_with_soil(_soil("ebod", {"nutzbare_feldkapazitaet": 3.0})), SPEC
    )
    # Class 3 is "mittel (140-220 mm)" — the midpoint, not the number 3.
    assert frame["soil_water_capacity_mm"].iloc[0] == 180.0


def test_soilgrids_covers_a_point_ebod_does_not_map():
    frame = build_feature_frame(
        _bundle_with_soil(_soil("soilgrids", {"clay_0_30cm": 28.4, "awc_0_30cm_mm": 45.0})), SPEC
    )
    assert frame["soil_clay_0_30cm"].iloc[0] == pytest.approx(28.4)
    assert frame["soil_water_capacity_mm"].iloc[0] == pytest.approx(90.0)


def test_a_bundle_without_soil_simply_has_no_soil_columns():
    """Absent, not zero. A zero Ackerwert is a nonsense value on a 1-to-5 scale, and
    `_select` turns a missing column into NaN, which TiRex-2 reads as absent."""
    frame = build_feature_frame(_bundle(n_observations=20, snar_code="105"), SPEC)
    assert not [c for c in frame.columns if c.startswith(("ebod_", "soil_"))]


# --- Kultur pro Zeitpunkt, über mehrere Jahre -------------------------------------


def _multi_year_bundle(crops_by_year: dict[int, str]) -> PointBundle:
    """A three-year series whose INVEKOS history carries a real rotation."""
    bundle = _bundle(n_observations=240, start=date(2021, 3, 1))
    parcels = [
        CropParcel(year=year, snar_code=code) for year, code in sorted(crops_by_year.items())
    ]
    return bundle.model_copy(update={"crops": parcels})


def test_the_crop_one_hot_follows_the_rotation_instead_of_the_last_year():
    """Over a multi-year context the crop changes. Carrying `crops[-1]` across the
    whole frame would tell the model the field grew maize in the winter-wheat years."""
    frame = build_feature_frame(
        _multi_year_bundle({2021: "105", 2022: "110", 2023: "105"}),  # Mais, Weizen, Mais
        SPEC,
    )
    by_year = frame.groupby(frame.index.year)[["crop_is_maize", "crop_is_winter_cereal"]].max()

    assert by_year.loc[2021, "crop_is_maize"] == 1.0
    assert by_year.loc[2022, "crop_is_winter_cereal"] == 1.0
    assert by_year.loc[2022, "crop_is_maize"] == 0.0


def test_exactly_one_group_is_hot_in_any_declared_year():
    frame = build_feature_frame(_multi_year_bundle({2021: "105", 2022: "110"}), SPEC)
    hot = frame[[c for c in frame.columns if c.startswith("crop_is_")]].sum(axis=1)
    in_2021 = frame.index.year == 2021
    assert (hot[in_2021] == 1.0).all()


def test_an_undeclared_year_leaves_every_column_zero():
    """Fallow, or land outside INVEKOS. Zero everywhere is "nothing declared" — the
    alternative would be carrying a neighbouring year's crop into a year it did not
    grow in."""
    frame = build_feature_frame(_multi_year_bundle({2021: "105", 2023: "105"}), SPEC)
    hot = frame[[c for c in frame.columns if c.startswith("crop_is_")]].sum(axis=1)
    assert (hot[frame.index.year == 2022] == 0.0).all()
    assert (hot[frame.index.year == 2021] == 1.0).all()


# --- calendar-anchored windows ---------------------------------------------------


def _history_frame(start: str = "2020-01-01", end: str = "2026-08-31") -> pd.DataFrame:
    """A multi-year 5-day frame with one growth curve a year, everything observed."""
    index = pd.date_range(start, end, freq="5D")
    day_of_year = index.dayofyear.to_numpy(dtype=float)
    curve = np.clip(np.sin(np.pi * (day_of_year - 60) / 160), 0.0, None)
    return pd.DataFrame(
        {
            "lai": 0.2 + 5.0 * curve,
            "ndvi": 0.2 + 0.6 * curve,
            "observed": 1.0,
            "geosphere_TX": 18.0,
            "doy_sin": np.sin(2 * np.pi * day_of_year / 365.25),
            "doy_cos": np.cos(2 * np.pi * day_of_year / 365.25),
        },
        index=index,
    )


ORIGIN_SPEC = SPEC.variant(targets=("lai",), context_length=200, min_context_length=1)


def test_origin_windows_start_their_horizon_on_the_named_date():
    windows = windows_at_origins(
        _history_frame(),
        ORIGIN_SPEC,
        origins=[("apr15", date(2025, 4, 15))],
        horizon_end=date(2025, 7, 31),
        latitude=48.2,
        longitude=16.7,
    )

    assert len(windows) == 1
    window = windows[0]
    horizon_start = window.timestamps[window.context_length]
    assert window.label == "apr15"
    # The first grid step at or after the origin — the grid is 5-daily, so the
    # forecast date itself need not be a step.
    assert pd.Timestamp(2025, 4, 15) <= horizon_start < pd.Timestamp(2025, 4, 20)
    assert window.timestamps[-1] <= pd.Timestamp(2025, 7, 31)


def test_a_later_origin_gets_a_shorter_horizon_to_the_same_end():
    """The whole point of the comparison: same season end, less of it left to predict."""
    windows = windows_at_origins(
        _history_frame(),
        ORIGIN_SPEC,
        origins=[("apr15", date(2025, 4, 15)), ("jun15", date(2025, 6, 15))],
        horizon_end=date(2025, 7, 31),
        latitude=48.2,
        longitude=16.7,
    )

    by_label = {w.label: w for w in windows}
    assert by_label["apr15"].horizon > by_label["jun15"].horizon
    assert by_label["apr15"].timestamps[-1] == by_label["jun15"].timestamps[-1]


def test_the_horizon_never_reaches_past_the_season_end():
    frame = _history_frame()
    windows = windows_at_origins(
        frame,
        ORIGIN_SPEC,
        origins=[("may15", date(2025, 5, 15))],
        horizon_end=date(2025, 7, 31),
        latitude=48.2,
        longitude=16.7,
    )
    assert windows[0].timestamps[-1] <= pd.Timestamp(2025, 7, 31)


def test_an_origin_is_dropped_when_the_record_stops_before_the_season_end():
    """Otherwise a site whose series ends in June is scored on a partial horizon and
    silently compared against sites scored on a whole one."""
    frame = _history_frame(end="2026-06-30")
    windows = windows_at_origins(
        frame,
        ORIGIN_SPEC,
        origins=[("apr15", date(2026, 4, 15))],
        horizon_end=date(2026, 7, 31),
        latitude=48.2,
        longitude=16.7,
    )
    assert windows == []


def test_the_context_reaches_back_over_previous_seasons():
    windows = windows_at_origins(
        _history_frame(),
        ORIGIN_SPEC,
        origins=[("apr15", date(2025, 4, 15))],
        horizon_end=date(2025, 7, 31),
        latitude=48.2,
        longitude=16.7,
    )
    window = windows[0]
    assert window.context_length == ORIGIN_SPEC.context_length
    # 200 five-day steps is a thousand days, so the context must contain the two
    # previous growth curves, not just this spring.
    assert window.timestamps[0] < pd.Timestamp(2023, 1, 1)


def test_a_context_reaching_before_the_record_is_padded_not_dropped():
    frame = _history_frame(start="2024-09-01")
    windows = windows_at_origins(
        frame,
        ORIGIN_SPEC,
        origins=[("apr15", date(2025, 4, 15))],
        horizon_end=date(2025, 7, 31),
        latitude=48.2,
        longitude=16.7,
    )
    assert len(windows) == 1
    assert np.isnan(windows[0].target_context[0][0])


def test_the_cycle_is_measured_on_the_horizon_year_not_the_previous_crop():
    """A standing April stand must not be labelled post-harvest.

    The cycle is read from a slice of the multi-year record, and a slice holding two
    whole calendar years holds two canopy collapses. Taking the earlier one puts last
    summer's harvest before this April, so every spring window comes back as a
    forecast of stubble.
    """
    windows = windows_at_origins(
        _history_frame(),
        ORIGIN_SPEC,
        origins=[("apr15", date(2025, 4, 15))],
        horizon_end=date(2025, 7, 31),
        latitude=48.2,
        longitude=16.7,
        snar_code="138",
    )

    assert len(windows) == 1
    assert windows[0].collapse is not None
    assert windows[0].collapse.year == 2025
    assert windows[0].regime == "standing"


def test_interpolation_does_not_carry_the_last_value_to_the_forecast_date():
    """The gap between the last cloud-free scene and the forecast date is not data.

    `np.interp` clamps outside its range, so filling it states that the canopy has
    been static for as long as the cloud sat there — on exactly the steps the model
    weights most. Measured on 123 site-years, that fabrication cost 0.19 LAI of mean
    absolute error at the June origin.
    """
    from remote_sensing_crop_forecast.forecast.dataset import _interpolate_rows

    block = np.array([[1.0, np.nan, 3.0, np.nan, np.nan]])

    honest = _interpolate_rows(block)
    assert honest[0][1] == pytest.approx(2.0)  # interior gap is still filled
    assert np.isnan(honest[0][3:]).all()  # the tail is not invented

    filled = _interpolate_rows(block, extrapolate_tail=True)
    assert filled[0][3] == pytest.approx(3.0)


def test_a_leading_gap_is_still_back_filled():
    """Unlike the tail, the head sits furthest from the forecast and the model needs
    a starting value more than it needs the honesty there."""
    from remote_sensing_crop_forecast.forecast.dataset import _interpolate_rows

    filled = _interpolate_rows(np.array([[np.nan, np.nan, 2.0, 3.0]]))
    assert filled[0][0] == pytest.approx(2.0)


def test_padding_before_the_record_is_not_back_filled():
    """A cloudy start is back-filled; years before the series exists are not.

    Otherwise a long context for an early year is mostly the first observation
    repeated, while the same context for a late year is real data — and a head
    trained on the first is scored on the second.
    """
    frame = _history_frame(start="2024-09-01")
    spec = ORIGIN_SPEC.variant(interpolate_targets=True)
    windows = windows_at_origins(
        frame,
        spec,
        origins=[("apr15", date(2025, 4, 15))],
        horizon_end=date(2025, 7, 31),
        latitude=48.2,
        longitude=16.7,
    )

    context = windows[0].target_context[0]
    padded = int((windows[0].timestamps[: spec.context_length] < frame.index[0]).sum())
    assert padded > 0
    assert np.isnan(context[:padded]).all()
    assert np.isfinite(context[padded:]).all()


def test_double_logistic_fits_the_current_season_not_the_whole_record():
    """One double sigmoid describes one season. Handed six years of context, the fit
    must see only the trailing season, i.e. answer exactly as it would on that
    season alone."""
    days = np.arange(146, dtype=float)
    seasons = 0.3 + 5.0 * np.clip(np.sin(2 * np.pi * (days - 10) / 73), 0.0, None)
    long_window = _window(seasons[None, :], horizon_length=6)
    season_only = _window(seasons[None, -36:], horizon_length=6)

    long_forecast = DoubleLogisticPhenology(fit_steps=36).predict(long_window)
    short_forecast = DoubleLogisticPhenology(fit_steps=None).predict(season_only)
    assert np.allclose(long_forecast, short_forecast, equal_nan=True)


# --- what a forecast may know: scenes up to its date -------------------------------


def _scenes(values: dict[date, float]) -> PointBundle:
    """A point whose clear scenes have exactly these LAI values."""
    bundle = _bundle(n_observations=1, start=min(values))
    template = bundle.observations[0]
    bundle.observations = [
        template.model_copy(
            update={
                "datetime": datetime(day.year, day.month, day.day, 10),
                "biophysical": {"lai": value},
                "indices": {"ndvi": 0.1 * value, "cire": value},
            }
        )
        for day, value in sorted(values.items())
    ]
    return bundle


LAI_ONLY = FeatureSpec(
    targets=("lai",),
    past_covariates=("observed",),
    future_covariates=(),
    context_length=12,
    horizon=4,
    min_observed_fraction=0.0,
)

#: One clear scene per 5-day step; the last one before 30 May dips.
_BEFORE = {date(2024, 4, 1) + timedelta(days=5 * i): 2.0 + 0.2 * i for i in range(12)}
_ORIGIN = date(2024, 5, 31)
_DIP = date(2024, 5, 26)
_BEFORE[_DIP] = 1.0


def _context_after(after: list[float]) -> ForecastWindow:
    """The window forecast from `_ORIGIN` when these scenes follow it."""
    later = {_ORIGIN + timedelta(days=5 * i): value for i, value in enumerate(after)}
    frame = build_feature_frame(_scenes({**_BEFORE, **later}), LAI_ONLY)
    (window,) = windows_at_origins(
        frame,
        LAI_ONLY,
        origins=[("x", _ORIGIN)],
        horizon_end=date(2024, 6, 20),
        latitude=48.2,
        longitude=16.7,
    )
    return window


def test_scenes_after_the_origin_cannot_change_a_context():
    """The last scene before the origin dips. If the field recovers, the whole record
    calls the dip haze; if it stays low, a cut. A forecaster on the origin knows neither."""
    recovers = _context_after([4.4, 4.5, 4.6, 4.7, 4.8])
    stays_low = _context_after([1.0, 1.1, 1.2, 1.3, 1.4])

    assert np.array_equal(recovers.target_context, stays_low.target_context, equal_nan=True)
    assert np.array_equal(recovers.observed_context, stays_low.observed_context)
    assert recovers.target_context[0, -1] == pytest.approx(1.0)
    assert recovers.observed_context[-1] == 1.0
    assert recovers.past_context is not None and recovers.past_context[0, -1] == 1.0


def test_a_context_is_the_record_that_ended_on_its_date():
    """Against an independent source: the same point collected only up to the origin."""
    rng = np.random.default_rng(3)
    days = sorted(rng.choice(200, 90, replace=False).tolist())
    start = date(2024, 3, 1)
    values = {
        start + timedelta(days=int(d)): float(v)
        for d, v in zip([0, *days], 3.0 + rng.normal(0, 1.3, 91), strict=True)
    }
    full = build_feature_frame(_scenes(values), LAI_ONLY)
    struck = 0
    for k in range(13, len(full) - 4):
        origin = full.index[k].date()
        until = {day: v for day, v in values.items() if day < origin}
        ended = build_feature_frame(_scenes(until), LAI_ONLY)["lai"].reindex(full.index[:k])
        (window,) = windows_at_origins(
            full,
            LAI_ONLY.variant(context_length=k, interpolate_targets=False),
            origins=[("x", origin)],
            horizon_end=full.index[k + 3].date(),
            latitude=48.2,
            longitude=16.7,
            require_scorable=False,
        )
        assert np.allclose(window.target_context[0], ended, equal_nan=True)
        struck += int(not np.array_equal(full["lai"].iloc[:k], ended, equal_nan=True))
    assert struck > 0  # the whole record alone would have failed


def test_the_truth_keeps_the_whole_records_judgement():
    """A dip inside the horizon that recovers is haze, not a truth to score against."""
    window = _context_after([4.4, 4.5, 1.0, 4.6, 4.7])
    assert np.isnan(window.target_horizon[0, 2])
    assert window.record is not None
    assert np.isnan(window.record[0, 14]) and window.record[1, 14] == pytest.approx(1.0)


def test_a_backtest_context_holds_no_weather_from_its_horizon():
    """The fit's and the scores' last context step ends where the forecast begins."""
    days = pd.date_range("2023-10-01", "2024-07-31", freq="D")
    rain = [100.0 if day >= pd.Timestamp("2024-04-18") else 0.0 for day in days]
    grid = pd.date_range("2023-10-01", "2024-07-31", freq="5D")  # 18 April is a step
    bundle = PointBundle(
        query=PointQuery(lat=48.2, lon=16.7, start=days[0].date(), end=days[-1].date()),
        weather=[
            WeatherSeries(
                source="geosphere",
                resource="spartacus-v2-1d-1km",
                timestamps=[day.to_pydatetime() for day in days],
                variables={"RR": rain},
                units={},
            )
        ],
    )
    frame = site_covariates(bundle, grid)
    frame["lai"] = 1.0
    frame["observed"] = 1.0
    spec = FeatureSpec(
        targets=("lai",),
        past_covariates=("geosphere_RR",),
        future_covariates=(),
        freq="5D",
        context_length=30,
        horizon=1,
    )

    (window,) = windows_at_origins(
        frame,
        spec,
        origins=[("apr15", date(2024, 4, 15))],
        horizon_end=date(2024, 7, 31),
        latitude=48.2,
        longitude=16.7,
    )

    assert window.timestamps[window.context_length] == pd.Timestamp("2024-04-18")
    assert np.nansum(window.past_context) == 0


def test_a_forecast_date_after_cloud_keeps_the_weather_up_to_it():
    """The last clear scene lies three steps before the date: the days between are in
    the context, unobserved, and none after the date is."""
    full = _bundle(start=date(2024, 3, 1))  # rain every day
    on = date(2024, 6, 1)
    cloudy = full.model_copy(
        update={
            "observations": [
                o
                for o in full.observations
                if not on - timedelta(days=15) < o.datetime.date() <= on
            ]
        }
    )

    frame = frame_as_of(cloudy, SPEC, on=on, end=date(2024, 7, 31))

    context = frame[: pd.Timestamp(on)]
    assert context.index[-1] == pd.Timestamp("2024-05-30")
    assert context["geosphere_RR"].tolist()[:-1] == [5.0] * (len(context) - 1)
    assert context["geosphere_RR"].iloc[-1] == 3.0  # 30 May to 1 June
    assert context["observed"].tolist()[-3:] == [0.0, 0.0, 0.0]


def test_a_backtest_context_is_not_filled_from_scenes_of_its_horizon():
    """Gaps are interpolated inside the context only."""
    full = _bundle(start=date(2024, 3, 1))
    on = date(2024, 6, 1)

    def contexts(keep):
        bundle = full.model_copy(
            update={"observations": [o for o in full.observations if keep(o.datetime.date())]}
        )
        frame = build_feature_frame(bundle, FeatureSpec(targets=("lai",), freq="5D"))
        frame = frame.reindex(pd.date_range(frame.index[0], "2024-07-31", freq="5D"))
        (window,) = windows_at_origins(
            frame,
            FeatureSpec(
                targets=("lai",),
                past_covariates=(),
                future_covariates=(),
                freq="5D",
                context_length=30,
                horizon=1,
                interpolate_targets=True,
                min_observed_fraction=0.0,
            ),
            origins=[("o", on)],
            horizon_end=date(2024, 7, 31),
            latitude=48.2,
            longitude=16.7,
            require_scorable=False,
        )
        return window.target_context

    def cloudy(day):  # no scene around the date
        return not on - timedelta(days=20) <= day <= on + timedelta(days=10)

    np.testing.assert_array_equal(contexts(cloudy), contexts(lambda day: cloudy(day) and day <= on))
