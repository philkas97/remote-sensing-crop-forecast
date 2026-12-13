"""Productivity index against the official yields — the building blocks of T10.

The pass criterion itself is read off `scripts/validate_yield.py`'s output, not
asserted here (spec, testing decisions). What is protected here is what decides
whether that output means anything: that a field-season integrates its own crop and
nothing either side of it, and that the within-Bundesland correlation and its
interval are computed the way docs/research/v3-experiments.md states.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from remote_sensing_crop_forecast.yield_validation import season_metrics, within_correlation


def _wheat_site_frame() -> pd.DataFrame:
    """A rotation site: maize before, winter wheat in 2021, a catch crop after.

    5-day grid from August 2020 to October 2021, every step observed. LAI is high in
    August-September 2020 (the previous maize), low through the winter, the wheat
    rises from April, peaks in May, is gone by mid-July, and a catch crop greens up
    in September 2021.
    """
    index = pd.date_range("2020-08-01", "2021-10-31", freq="5D")
    lai = np.full(len(index), 0.3)
    month = index.month
    year = index.year
    lai[(year == 2020) & (month <= 9)] = 4.0  # previous maize
    lai[(year == 2021) & (month == 4)] = 2.0
    lai[(year == 2021) & ((month == 5) | (month == 6))] = 5.0
    lai[(year == 2021) & (month == 9)] = 3.0  # catch crop
    fapar = 1.0 - np.exp(-0.5 * lai)
    return pd.DataFrame(
        {
            "lai": lai,
            "fapar": fapar,
            "ndvi": 0.2 + 0.1 * lai,
            "observed": 1.0,
            "open_meteo_shortwave_radiation_sum": 100.0,
        },
        index=index,
    )


def test_season_metrics_integrate_the_wheat_not_the_crops_either_side():
    metrics = season_metrics(_wheat_site_frame(), year=2021, snar_code="138")

    assert metrics is not None
    assert metrics.start is not None and metrics.end is not None
    # Neither the previous maize (Aug-Sep 2020) nor the catch crop (Sep 2021).
    assert metrics.start >= pd.Timestamp("2021-01-01")
    assert metrics.end <= pd.Timestamp("2021-08-01")
    # The wheat's own APAR: its canopy months, at least April to June, are in.
    wheat_only = 0.48 * 100.0 * (1.0 - np.exp(-2.5)) * 12  # ~two months at LAI 5
    assert metrics.apar_mj is not None and metrics.apar_mj > wheat_only


def test_season_metrics_return_none_for_a_season_without_a_readable_cycle():
    frame = _wheat_site_frame()
    frame["lai"] = 0.3  # bare all year: no emergence, no collapse
    assert season_metrics(frame, year=2021, snar_code="138") is None


def _cells(metric, yields, regions):
    return pd.DataFrame(
        {
            "crop": "winter_wheat",
            "nuts2": regions,
            "year": list(range(2019, 2019 + len(metric))),
            "apar_mj": metric,
            "yield_t_ha": yields,
        }
    )


def test_within_correlation_removes_each_regions_mean_first():
    # Anomalies x = [-1, 0, 1] and y = [-1, 1, 0] in both regions: r = 0.5 by hand.
    # Region B's metric is higher and its yield lower, so the raw r is negative.
    cells = _cells(
        metric=[9, 10, 11, 19, 20, 21],
        yields=[4, 6, 5, 1, 3, 2],
        regions=["AT12"] * 3 + ["AT31"] * 3,
    )
    result = within_correlation(cells, "apar_mj", n_resamples=500, seed=0)

    assert result["r_within"] == pytest.approx(0.5)
    assert result["r_raw"] < 0
    assert result["n_cells"] == 6
    assert result["n_regions"] == 2
    assert result["ci_low"] <= 0.5 <= result["ci_high"]


def test_within_correlation_interval_is_a_point_for_a_perfect_fit():
    cells = _cells(
        metric=[1, 2, 3, 4, 11, 12, 13, 14],
        yields=[5, 6, 7, 8, 1, 2, 3, 4],
        regions=["AT12"] * 4 + ["AT31"] * 4,
    )
    result = within_correlation(cells, "apar_mj", n_resamples=500, seed=0)
    assert result["r_within"] == pytest.approx(1.0)
    assert result["ci_low"] == pytest.approx(1.0)
    assert result["ci_high"] == pytest.approx(1.0)


def test_within_correlation_drops_regions_with_one_cell():
    # AT21 has one cell: its anomaly is an exact zero on both sides and says nothing.
    cells = _cells(
        metric=[9, 10, 11, 19, 20, 21, 50],
        yields=[4, 6, 5, 1, 3, 2, 9],
        regions=["AT12"] * 3 + ["AT31"] * 3 + ["AT21"],
    )
    result = within_correlation(cells, "apar_mj", n_resamples=200, seed=0)
    assert result["n_cells"] == 6
    assert result["r_within"] == pytest.approx(0.5)


def test_within_correlation_interval_spans_zero_for_noise():
    rng = np.random.default_rng(1)
    n = 30
    cells = _cells(
        metric=rng.normal(size=n),
        yields=rng.normal(size=n),
        regions=[f"AT{i % 3}" for i in range(n)],
    )
    result = within_correlation(cells, "apar_mj", n_resamples=1000, seed=0)
    assert result["ci_low"] < 0 < result["ci_high"]
