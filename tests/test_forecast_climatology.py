"""Climatology baselines and the paired interval the season report draws on.

Offline: the climatology is fitted from synthetic curves, and the window it predicts
is built by hand, so nothing here needs weights or the network.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from remote_sensing_crop_forecast.forecast.baselines import AnchoredClimatology, SeasonalClimatology
from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow
from remote_sensing_crop_forecast.forecast.evaluate import paired_bootstrap
from remote_sensing_crop_forecast.forecast.metrics import MEDIAN_INDEX, QUANTILE_LEVELS


def _shape(dates: pd.DatetimeIndex, level: float) -> np.ndarray:
    """LAI that rises through spring and collapses in July."""
    doy = dates.dayofyear.to_numpy(dtype=float)
    shape = np.where((doy > 60) & (doy < 200), np.sin(np.pi * (doy - 60) / 140), 0.0)
    return np.asarray(0.3 + level * np.clip(shape, 0.0, None))


def _curve(year: int, level: float) -> pd.Series:
    index = pd.date_range(f"{year - 1}-10-01", f"{year}-08-31", freq="5D")
    return pd.Series(_shape(index, level), index=index)


def _climatology(levels: tuple[float, ...] = (4.0, 5.0, 6.0)) -> SeasonalClimatology:
    curves = [_curve(year, level) for year in (2020, 2021, 2023) for level in levels]
    return SeasonalClimatology.fit({"lai": curves})


def _window(context_values: np.ndarray, start: str, horizon: int) -> ForecastWindow:
    timestamps = pd.date_range(start, periods=context_values.size + horizon, freq="5D")
    return ForecastWindow(
        target_context=context_values[None, :],
        target_horizon=np.full((1, horizon), 1.0),
        past_context=None,
        future_full=None,
        target_names=("lai",),
        timestamps=timestamps,
        observed_context=np.isfinite(context_values).astype(float),
        observed_horizon=np.ones(horizon),
        latitude=48.2,
        longitude=16.7,
    )


def test_climatology_reads_the_crop_calendar_not_the_context():
    climatology = _climatology()
    window = _window(np.full(10, 9.9), "2025-03-01", horizon=6)

    quantiles = climatology.predict(window)

    assert quantiles.shape == (1, len(QUANTILE_LEVELS), 6)
    # Mid-season the middle of three fields at LAI 4/5/6 is the 5 one, whatever the
    # context said: 9.9 appears nowhere in the answer.
    dates = pd.DatetimeIndex(window.timestamps[window.context_length :])
    assert np.allclose(quantiles[0, MEDIAN_INDEX], _shape(dates, 5.0), atol=0.6)
    assert (np.diff(quantiles[0], axis=0) >= -1e-9).all()  # quantiles never cross


def test_climatology_fan_is_the_spread_across_fields():
    narrow = _climatology(levels=(5.0, 5.0, 5.0))
    wide = _climatology(levels=(3.0, 5.0, 7.0))
    dates = pd.DatetimeIndex(["2025-05-15"])
    width = lambda c: float(np.ptp(c.quantiles_on("lai", dates)[0]))  # noqa: E731
    assert width(wide) > width(narrow)


def test_a_cloudy_month_in_a_small_crop_widens_the_pool_instead_of_leaving_a_hole():
    # Eight fields, every scene in June lost to cloud: at ±10 days mid-June pools
    # nothing, and before the fix the season had a NaN hole there.
    curves = []
    for year in (2020, 2021, 2023):
        for level in (4.0, 5.0, 6.0):
            curve = _curve(year, level)
            curve[(curve.index.month == 6) & (curve.index.day > 5)] = np.nan
            curves.append(curve)
    dates = pd.DatetimeIndex(["2025-06-18"])

    narrow = SeasonalClimatology.fit({"lai": curves}, max_half_width_days=10)
    widened = SeasonalClimatology.fit({"lai": curves})

    assert np.isnan(narrow.quantiles_on("lai", dates)).all()
    assert np.isfinite(widened.quantiles_on("lai", dates)).all()
    # An odd base width still reaches the full maximum.
    assert np.isfinite(
        SeasonalClimatology.fit({"lai": curves}, half_width_days=12).quantiles_on("lai", dates)
    ).all()
    # A day that fills at the base width is the same either way.
    may = pd.DatetimeIndex(["2025-05-10"])
    assert np.allclose(narrow.quantiles_on("lai", may), widened.quantiles_on("lai", may))


def test_an_unfitted_target_is_nan_not_zero():
    climatology = _climatology()
    assert np.isnan(climatology.quantiles_on("ndvi", pd.DatetimeIndex(["2025-05-15"]))).all()


def test_anchored_climatology_starts_at_the_field_and_relaxes_to_the_crop():
    climatology = _climatology()
    context = np.full(10, np.nan)
    context[-1] = 0.5  # a weak field: far below the climatology at its last scene
    window = _window(context, "2025-03-15", horizon=16)

    model = AnchoredClimatology(climatology, timescale_days=15.0)
    median = model.predict(window)[0, MEDIAN_INDEX]
    plain = climatology.predict(window)[0, MEDIAN_INDEX]

    # Below the crop at first, and the gap shrinks with the lag.
    gaps = plain - median
    assert gaps[0] > 0.5
    assert gaps[-1] < 0.05 * gaps[0]


def test_anchored_fan_widens_from_the_anchor():
    climatology = _climatology(levels=(3.0, 5.0, 7.0))
    context = np.full(10, 2.0)
    window = _window(context, "2025-02-15", horizon=12)

    quantiles = AnchoredClimatology(climatology, timescale_days=30.0).predict(window)[0]
    width = quantiles[-1] - quantiles[0]
    assert width[0] < width[-1]


def test_anchor_lag_counts_from_the_last_observation_not_the_context_end():
    """A context closing on a cloud gap has an older anchor than the forecast date."""
    climatology = _climatology()
    recent = np.full(10, 1.0)
    stale = recent.copy()
    stale[-4:] = np.nan  # the last three weeks before the forecast were cloudy

    model = AnchoredClimatology(climatology, timescale_days=15.0)
    gap_recent = (
        climatology.predict(_window(recent, "2025-03-15", 10))[0, MEDIAN_INDEX]
        - (model.predict(_window(recent, "2025-03-15", 10))[0, MEDIAN_INDEX])
    )
    gap_stale = (
        climatology.predict(_window(stale, "2025-03-15", 10))[0, MEDIAN_INDEX]
        - (model.predict(_window(stale, "2025-03-15", 10))[0, MEDIAN_INDEX])
    )
    # The stale anchor has had longer to decay, so less of the field survives.
    assert abs(gap_stale[0]) < abs(gap_recent[0])


def test_the_timescale_is_chosen_on_the_windows_it_is_given():
    climatology = _climatology()
    # Fields that stay exactly one LAI unit below the crop all season reward the
    # slowest decay on offer.
    windows = []
    for start in ("2025-03-15", "2025-04-15"):
        timestamps = pd.date_range(start, periods=30, freq="5D")
        context_dates, horizon_dates = timestamps[:10], timestamps[10:]
        crop = climatology.quantiles_on("lai", timestamps)[:, MEDIAN_INDEX]
        window = _window(crop[:10] - 1.0, start, horizon=20)
        windows.append(
            ForecastWindow(
                **{
                    **window.__dict__,
                    "target_horizon": (crop[10:] - 1.0)[None, :],
                }
            )
        )
        assert len(context_dates) == 10 and len(horizon_dates) == 20

    model = AnchoredClimatology.fit_timescale(climatology, windows, candidates=(5.0, 500.0))
    assert model.timescale_days == 500.0


def test_paired_bootstrap_brackets_a_consistent_gain():
    rng = np.random.default_rng(1)
    differences = 0.1 + 0.01 * rng.standard_normal(100)
    mean, low, high = paired_bootstrap(differences)
    assert low < mean < high
    assert low > 0.0
    assert mean == pytest.approx(0.1, abs=0.01)


def test_paired_bootstrap_spans_zero_for_noise():
    rng = np.random.default_rng(2)
    _, low, high = paired_bootstrap(rng.standard_normal(30))
    assert low < 0.0 < high


def test_paired_bootstrap_of_nothing_is_nan():
    assert all(np.isnan(v) for v in paired_bootstrap([np.nan]))


# --- telling a forecaster the crop calendar ----------------------------------------


def test_residual_wrapper_returns_the_calendar_for_a_field_on_the_calendar():
    """A field that sits exactly on the crop curve has zero departure; persistence of
    zero departure is the curve itself, on the horizon's own dates."""
    from remote_sensing_crop_forecast.forecast.baselines import LastValue
    from remote_sensing_crop_forecast.forecast.climatology import (
        ClimatologyResidual,
        climatology_curve,
    )

    climatology = _climatology()
    timestamps = pd.date_range("2025-02-01", periods=26, freq="5D")
    curve = climatology_curve(climatology, "lai", timestamps)
    window = _window(curve[:20].copy(), "2025-02-01", horizon=6)

    wrapped = ClimatologyResidual(LastValue(), climatology)
    median = wrapped.predict(window)[0, MEDIAN_INDEX]

    assert wrapped.name == "last_value-resid"
    assert np.allclose(median, curve[20:], atol=1e-9)


def test_residual_wrapper_carries_a_field_offset_through_the_season():
    from remote_sensing_crop_forecast.forecast.baselines import LastValue
    from remote_sensing_crop_forecast.forecast.climatology import (
        ClimatologyResidual,
        climatology_curve,
    )

    climatology = _climatology()
    timestamps = pd.date_range("2025-02-01", periods=26, freq="5D")
    curve = climatology_curve(climatology, "lai", timestamps)
    window = _window(curve[:20] - 1.0, "2025-02-01", horizon=6)

    median = ClimatologyResidual(LastValue(), climatology).predict(window)[0, MEDIAN_INDEX]
    assert np.allclose(median, curve[20:] - 1.0, atol=1e-9)


def test_climatology_covariate_is_appended_over_context_and_horizon():
    from remote_sensing_crop_forecast.forecast.climatology import (
        CLIMATOLOGY_COVARIATE,
        with_climatology_covariate,
    )

    climatology = _climatology()
    window = _window(np.full(10, 2.0), "2025-03-01", horizon=6)
    calendar = np.ones((2, 16))
    window = ForecastWindow(
        **{**window.__dict__, "future_full": calendar, "future_covariate_names": ("a", "b")}
    )

    [extended] = with_climatology_covariate([window], climatology)

    assert extended.future_full is not None
    assert extended.future_full.shape == (3, 16)
    assert np.array_equal(extended.future_full[:2], calendar)
    assert extended.future_covariate_names == ("a", "b", CLIMATOLOGY_COVARIATE)
    assert np.isfinite(extended.future_full[2]).all()
