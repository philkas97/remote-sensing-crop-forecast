"""Sentinel-1 backscatter: the parts that go wrong quietly.

A radar series looks plausible when it is wrong. The tests here guard the three ways
that happens: a token leaking into a cache key so nothing is ever reused, decibels
averaged as if they were linear, and viewing geometry read as crop development.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from remote_sensing_crop_forecast.forecast.dataset import _radar_frame
from remote_sensing_crop_forecast.models import PointBundle, PointQuery, RadarObservation
from remote_sensing_crop_forecast.sources.sentinel1 import Sentinel1Source


def _observation(day: int, vv: float, vh: float, orbit: int = 73) -> RadarObservation:
    return RadarObservation(
        datetime=datetime(2024, 6, day, 5, 0, tzinfo=UTC),
        item_id=f"S1A_{day}",
        backscatter={"vv": vv, "vh": vh},
        relative_orbit=orbit,
        orbit_state="ascending",
    )


def _bundle(observations: list[RadarObservation]) -> PointBundle:
    return PointBundle(
        query=PointQuery(lat=48.2, lon=16.7, start=date(2024, 6, 1), end=date(2024, 6, 30)),
        radar=observations,
    )


def test_the_expiring_token_never_reaches_the_cache_key():
    """The SAS token changes every hour and is part of the URL. Keyed on the URL,
    every run would miss the cache and re-read data already on disk."""
    query = PointQuery(lat=48.2, lon=16.7, start=date(2024, 6, 1), end=date(2024, 6, 30))

    key = Sentinel1Source._pixel_cache_key("S1A_20240619", "vv", query)

    assert key == {"item": "S1A_20240619", "pol": "vv", "lat": 48.2, "lon": 16.7}
    assert not any("token" in str(k).lower() or "sig" in str(k).lower() for k in key)


def test_the_ratio_is_none_rather_than_infinite_on_a_dead_band():
    """A zero or missing polarisation is a processing artefact. Returning a number
    there would put -inf into a covariate the moment anything takes its log."""
    assert _observation(1, vv=0.0, vh=0.01).ratio is None
    assert (
        RadarObservation(
            datetime=datetime(2024, 6, 1, tzinfo=UTC),
            item_id="x",
            backscatter={"vv": 0.05},
        ).ratio
        is None
    )


def test_backscatter_is_averaged_in_power_not_in_decibels():
    """The decibel of a mean is not the mean of decibels, and the difference is not
    academic: two acquisitions at 0.01 and 0.1 average to -12.4 dB in power and
    -15.0 dB in log, which is a whole growth stage apart.
    """
    bundle = _bundle([_observation(3, vv=0.01, vh=0.01), _observation(4, vv=0.1, vh=0.1)])
    # A 5-day grid, so both acquisitions fall in the same bin and really are averaged.
    index = pd.date_range("2024-06-01", periods=2, freq="5D")

    frame = _radar_frame(bundle, index)

    assert frame["s1_vv_db"].iloc[0] == pytest.approx(10 * np.log10(0.055), abs=1e-9)
    assert frame["s1_vv_db"].iloc[0] != pytest.approx(-15.0, abs=0.5)


def test_the_ratio_survives_a_change_of_orbit_that_the_raw_bands_do_not():
    """The reason s1_ratio_db leads the covariate list.

    Same field, same week, two relative orbits: the raw bands move by the viewing
    geometry, the ratio barely does. A model fed raw VV alone would read that as the
    crop changing.
    """
    steep = _observation(3, vv=0.05, vh=0.010, orbit=73)
    shallow = _observation(4, vv=0.20, vh=0.040, orbit=124)

    assert abs(10 * np.log10(shallow.backscatter["vv"] / steep.backscatter["vv"])) == pytest.approx(
        6.02, abs=0.05
    )
    assert 10 * np.log10(shallow.ratio / steep.ratio) == pytest.approx(0.0, abs=0.05)


def test_a_grid_step_with_no_acquisition_is_nan_not_zero():
    """Zero backscatter is a physically meaningful (and absurd) value; absence is not
    a very dark field."""
    bundle = _bundle([_observation(3, vv=0.05, vh=0.01)])
    index = pd.date_range("2024-06-01", periods=2, freq="5D")

    frame = _radar_frame(bundle, index)

    assert np.isfinite(frame["s1_ratio_db"].iloc[0])
    assert np.isnan(frame["s1_ratio_db"].iloc[1])
    assert frame["s1_observed"].tolist() == [1.0, 0.0]


def test_the_frame_carries_the_orbit_so_geometry_can_be_modelled():
    bundle = _bundle([_observation(3, vv=0.05, vh=0.01, orbit=124)])

    frame = _radar_frame(bundle, pd.date_range("2024-06-01", periods=2, freq="5D"))

    assert frame["s1_orbit"].iloc[0] == 124.0
