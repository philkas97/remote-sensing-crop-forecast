"""Crop cycles: where a stand starts, where it stops being one, and which regime a
window belongs to.

The point of these tests is the distinctions, not the arithmetic. Confusing a catch
crop with the declared crop, or a cut with a harvest, is what made a third of the
arable evaluation measure the wrong thing.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.forecast.crop_cycle import (
    MULTI_CUT,
    POST_HARVEST,
    STANDING,
    UNKNOWN,
    CollapseConfig,
    classify_window,
    cycle_bounds,
    detect_canopy_collapse,
    detect_cycle,
    detect_emergence,
    is_autumn_sown,
    vegetation_span,
)


def _series(values: list[float], start: str = "2024-03-01", freq: str = "5D") -> pd.Series:
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq=freq))


def _cereal_season() -> pd.Series:
    """Green-up, closed canopy, then the fortnight where a cereal goes from green to
    stubble. Peak 5.0 over a bare-soil baseline of 0.3."""
    return _series(
        [0.3, 0.4, 0.8, 1.6, 2.8, 4.0, 4.8, 5.0, 4.9, 4.6, 3.4, 1.9, 0.7, 0.4, 0.35, 0.3, 0.3, 0.3]
    )


def test_a_winter_cereal_leaves_the_field_before_its_series_ends():
    collapse = detect_canopy_collapse(_cereal_season())

    assert collapse is not None
    # Baseline 0.3, peak 5.0, so the threshold is 0.3 + 0.35*4.7 = 1.945. The 1.9 step
    # crosses it and the 0.7 after it confirms; the collapse is dated to the crossing.
    assert collapse == pd.Timestamp("2024-04-25")


def test_a_single_cloudy_dip_is_not_a_harvest():
    """One step below the threshold is an artefact the despiker let through. Treating
    it as the end of the crop would truncate a standing stand in mid-season."""
    dip = _cereal_season().copy()
    dip.iloc[8] = 0.4

    assert detect_canopy_collapse(dip) == pd.Timestamp("2024-04-25")


def test_a_stand_that_never_closed_has_no_collapse_to_find():
    """Bare ground and a failed stand look alike, and neither has a cycle end. Better
    to return None than to name an arbitrary date on noise."""
    flat = _series([0.3, 0.35, 0.4, 0.32, 0.3, 0.36, 0.31, 0.3, 0.34])
    assert detect_canopy_collapse(flat) is None


def test_too_few_observations_returns_none_rather_than_guessing():
    assert detect_canopy_collapse(_series([0.3, 2.0, 5.0, 0.4])) is None


def test_the_threshold_scales_with_amplitude_not_with_the_raw_peak():
    """The same curve at a different height must collapse at the same *step*.

    A dense maize canopy peaks near LAI 6 and a thin spring barley near 2. A rule
    written against absolute values would call the barley gone while it is still
    closed, and hold the maize standing well past the combine.
    """
    tall = _cereal_season()
    short = _cereal_season() * 0.4

    collapse_tall = detect_canopy_collapse(tall)
    collapse_short = detect_canopy_collapse(short)

    assert collapse_tall is not None
    assert collapse_tall == collapse_short


def test_gaps_do_not_shift_the_collapse_earlier():
    """Cloud gaps are the normal state of an optical series; a NaN is not a low value."""
    gappy = _cereal_season().copy()
    gappy.iloc[5] = np.nan
    gappy.iloc[6] = np.nan

    assert detect_canopy_collapse(gappy) == detect_canopy_collapse(_cereal_season())


def test_config_is_a_dial_not_a_constant():
    strict = detect_canopy_collapse(_cereal_season(), CollapseConfig(fraction=0.1))
    loose = detect_canopy_collapse(_cereal_season(), CollapseConfig(fraction=0.6))

    assert strict is not None and loose is not None
    assert loose < strict  # a higher threshold is crossed sooner


def test_winter_crops_start_their_cycle_in_the_previous_autumn():
    """The calendar season could not express this, which is why a winter cereal's
    establishment was missing from every window ever built."""
    start, end = cycle_bounds(2024, "winter_cereal")

    assert start == date(2023, 8, 1)
    # The end is untouched — only the start was wrong, and moving the end would
    # invalidate the cache for every point-season that did not need changing.
    assert end == date(2024, 10, 31)

    spring_start, _ = cycle_bounds(2024, "maize")
    assert spring_start == date(2024, 3, 1)


def test_an_unmapped_crop_still_gets_bounds():
    start, end = cycle_bounds(2024, None)

    assert start == date(2024, 3, 1)
    assert start < end


def test_windows_are_routed_by_regime_not_lumped_together():
    collapse = date(2024, 7, 10)

    assert classify_window(date(2024, 6, 1), "winter_cereal", collapse) == STANDING
    assert classify_window(date(2024, 8, 1), "winter_cereal", collapse) == POST_HARVEST
    # Exactly on the collapse the crop is already gone.
    assert classify_window(collapse, "winter_cereal", collapse) == POST_HARVEST


def test_a_cut_meadow_is_never_called_harvested():
    """Grassland regrows after every cut, so a collapse date would be confidently
    wrong rather than merely missing."""
    assert classify_window(date(2024, 8, 1), "grassland", date(2024, 6, 1)) == MULTI_CUT
    assert classify_window(date(2024, 8, 1), "forage_legume_grass", None) == MULTI_CUT


def test_without_a_collapse_the_regime_is_unknown_not_standing():
    """Silently defaulting to `standing` would put bare-ground windows back into the
    number this whole module exists to protect."""
    assert classify_window(date(2024, 8, 1), "winter_cereal", None) == UNKNOWN


def test_autumn_sowing_is_decided_by_crop_not_by_group():
    """`oilseed` holds WINTERRAPS next to SOJABOHNEN, SONNENBLUMEN and ÖLKÜRBIS.
    Deciding by group put 44 of 51 sampled oilseed seasons into a cycle opening eight
    months before they were sown."""
    rape_start, _ = cycle_bounds(2024, "oilseed", "301")
    soy_start, _ = cycle_bounds(2024, "oilseed", "308")

    assert rape_start == date(2023, 8, 1)
    assert soy_start == date(2024, 3, 1)

    # Every code in winter_cereal is autumn-sown, so the group alone settles it.
    assert cycle_bounds(2024, "winter_cereal")[0] == date(2023, 8, 1)
    assert is_autumn_sown("winter_cereal") is True
    assert is_autumn_sown("oilseed", "308") is False


def test_windows_carry_their_regime_and_can_be_restricted_to_the_standing_crop():
    """The point of the whole cycle exercise: a window forecasting stubble must be
    labelled as such, and must be excludable in one argument."""
    from remote_sensing_crop_forecast.forecast.dataset import build_windows
    from remote_sensing_crop_forecast.forecast.features import FeatureSpec
    from remote_sensing_crop_forecast.models import (
        CropParcel,
        Observation,
        PointBundle,
        PointQuery,
        SceneClass,
    )

    # A wheat season: green-up, closed canopy, harvest in July, then bare ground.
    curve = [0.3, 0.6, 1.4, 2.6, 3.8, 4.6, 5.0, 4.8, 4.2, 2.6, 1.0, 0.4, 0.3, 0.3, 0.3, 0.3]
    dates = pd.date_range("2024-03-04", periods=len(curve), freq="10D")
    observations = [
        Observation(
            datetime=stamp.to_pydatetime(),
            collection="sentinel-2-c1-l2a",
            item_id=f"item-{i}",
            reflectance={"B04": 0.04, "B08": 0.40},
            scene_class=SceneClass.VEGETATION,
            biophysical={"lai": value},
        )
        for i, (stamp, value) in enumerate(zip(dates, curve, strict=True))
    ]
    bundle = PointBundle(
        query=PointQuery(lat=48.2, lon=16.7, start=dates[0].date(), end=dates[-1].date()),
        observations=observations,
        crops=[CropParcel(year=2024, snar_code="138", crop_name="WINTERWEICHWEIZEN")],
    )

    spec = FeatureSpec(targets=("lai",), freq="10D", context_length=4, horizon=2)
    windows = build_windows(bundle, spec, require_scorable=False)

    assert windows, "no windows built"
    regimes = {w.regime for w in windows}
    assert regimes <= {"standing", "post_harvest", "multi_cut", "unknown"}
    # The season runs well past harvest, so both regimes must be represented.
    assert "post_harvest" in regimes

    restricted = build_windows(bundle, spec, require_scorable=False, restrict_to_cycle=True)
    assert 0 < len(restricted) < len(windows)
    assert all(w.regime == "standing" for w in restricted)
    assert all(w.collapse is not None for w in restricted)


# --- Vegetationsspanne: Auflauf bis Ernte -----------------------------------------


def _cycle_series(rise_at: int, fall_at: int, n: int = 40, peak: float = 5.0):
    """Bare ground, a linear rise, a plateau, then a collapse back to bare ground."""
    import numpy as np

    values = np.full(n, 0.2)
    values[rise_at:fall_at] = np.linspace(0.2, peak, fall_at - rise_at)
    values[fall_at:] = 0.25
    return pd.Series(values, index=pd.date_range("2024-03-01", periods=n, freq="5D"))


def test_emergence_is_earlier_than_canopy_closure():
    """The whole point of the second threshold: it recovers the early growth that the
    closure threshold calls 'not yet the crop'."""
    series = _cycle_series(rise_at=6, fall_at=26)

    emergence = detect_emergence(series)
    closure = detect_cycle(series).start

    assert emergence is not None and closure is not None
    assert emergence < closure


def test_vegetation_span_brackets_the_stand():
    series = _cycle_series(rise_at=6, fall_at=26)
    span = vegetation_span(series)

    assert span is not None
    start, end = span
    # Emergence after the bare-ground stretch, collapse after the peak.
    assert start >= series.index[5]
    assert end > start


def test_vegetation_span_is_none_when_nothing_ever_grew():
    """Bare ground all season. Guessing a span here would admit windows over a field
    that never carried the declared crop."""
    flat = pd.Series(0.2, index=pd.date_range("2024-03-01", periods=40, freq="5D"))
    assert vegetation_span(flat) is None


def test_vegetation_span_is_none_without_a_collapse():
    """A stand still standing at the end of the record has no measurable harvest."""
    import numpy as np

    rising = pd.Series(
        np.linspace(0.2, 5.0, 40), index=pd.date_range("2024-03-01", periods=40, freq="5D")
    )
    assert vegetation_span(rising) is None
