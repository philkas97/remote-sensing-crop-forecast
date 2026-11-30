"""Die Bodenwasserbilanz — die Stelle, an der Boden und Wetter gekoppelt werden.

Reine Funktionen, alles offline. Was hier festgehalten wird, ist vor allem: dieselbe
Witterung muss auf verschiedenen Böden verschiedene Antworten geben, sonst ist die
ganze Kopplung nur eine umbenannte Niederschlagsbilanz.
"""

from __future__ import annotations

import numpy as np
import pytest

from remote_sensing_crop_forecast.water_balance import (
    DEFAULT_CAPACITY_MM,
    EBOD_NFK_CLASS_MM,
    WaterCapacity,
    run_balance,
    soil_water_capacity,
)


def test_the_austrian_survey_wins_over_the_global_model():
    capacity = soil_water_capacity(
        ebod_site={"nutzbare_feldkapazitaet": 3.0},
        soilgrids_site={"awc_0_30cm_mm": 45.0},
    )
    assert capacity.millimetres == EBOD_NFK_CLASS_MM[3]
    assert capacity.source == "ebod_nfk_class"


def test_soilgrids_covers_the_points_ebod_does_not():
    # eBOD maps agricultural land only, so a point outside it has no class.
    capacity = soil_water_capacity(ebod_site={}, soilgrids_site={"awc_0_30cm_mm": 45.0})
    assert capacity.millimetres == pytest.approx(90.0)
    assert capacity.source.startswith("soilgrids")


def test_a_missing_soil_falls_back_and_says_so():
    # The provenance is the point: a run that mostly falls back has no soil coupling,
    # and its stress series is a relabelled precipitation deficit.
    capacity = soil_water_capacity(None, None)
    assert capacity.millimetres == DEFAULT_CAPACITY_MM
    assert capacity.source == "default"


def test_the_nfk_class_is_read_as_a_range_not_as_a_number():
    """`nutzbare_feldkapazitaet` is an ordinal class whose label carries the mm range.
    Using the class number itself would be the Ackerwert mistake in a new place."""
    assert soil_water_capacity({"nutzbare_feldkapazitaet": 1.0}).millimetres == 40.0
    assert soil_water_capacity({"nutzbare_feldkapazitaet": 5.0}).millimetres == 340.0
    # And an out-of-range class is not silently coerced.
    assert soil_water_capacity({"nutzbare_feldkapazitaet": 9.0}).source == "default"


def test_the_same_weather_stresses_a_sandy_soil_sooner_than_a_deep_one():
    """The whole reason this module exists. Identical rain and demand, two soils."""
    rain = np.zeros(40)
    et0 = np.full(40, 4.0)

    sandy = run_balance(rain, et0, WaterCapacity(90.0, "ebod"))
    deep = run_balance(rain, et0, WaterCapacity(260.0, "ebod"))

    first_stress_sandy = int(np.argmax(sandy.stress_days > 0))
    first_stress_deep = int(np.argmax(deep.stress_days > 0))
    assert first_stress_sandy < first_stress_deep


def test_the_store_never_exceeds_capacity():
    """Rain above field capacity drains past the roots — it is gone, not banked."""
    balance = run_balance(np.full(20, 50.0), np.full(20, 1.0), WaterCapacity(100.0, "ebod"))
    assert np.nanmax(balance.soil_water_mm) <= 100.0


def test_the_store_never_goes_negative():
    balance = run_balance(np.zeros(60), np.full(60, 8.0), WaterCapacity(100.0, "ebod"))
    assert np.nanmin(balance.soil_water_mm) >= 0.0


def test_stress_days_reset_when_the_soil_refills():
    et0 = np.full(30, 5.0)
    rain = np.zeros(30)
    rain[20] = 200.0  # a thunderstorm that refills the bucket

    balance = run_balance(rain, et0, WaterCapacity(150.0, "ebod"))
    assert balance.stress_days[19] > 0
    assert balance.stress_days[20] == 0


def test_a_gap_in_the_weather_is_carried_not_treated_as_dry():
    """A day we know nothing about must not manufacture a drought."""
    rain = np.zeros(10)
    rain[4] = np.nan
    balance = run_balance(rain, np.full(10, 3.0), WaterCapacity(100.0, "ebod"))

    assert np.isnan(balance.soil_water_mm[4])
    # The store carries across the gap rather than restarting or draining through it.
    assert balance.soil_water_mm[5] == pytest.approx(balance.soil_water_mm[3] - 3.0)


def test_relative_available_is_comparable_across_soils():
    """mm are not comparable between a 90 mm and a 260 mm soil; the share is."""
    rain, et0 = np.zeros(10), np.full(10, 2.0)
    sandy = run_balance(rain, et0, WaterCapacity(90.0, "ebod"))
    deep = run_balance(rain, et0, WaterCapacity(260.0, "ebod"))

    assert sandy.relative_available[0] == pytest.approx(deep.relative_available[0], abs=0.05)
    assert sandy.relative_available[-1] < deep.relative_available[-1]


def test_the_crop_coefficient_scales_demand():
    rain, et0 = np.zeros(20), np.full(20, 4.0)
    reference = run_balance(rain, et0, WaterCapacity(200.0, "ebod"))
    thirsty = run_balance(rain, et0, WaterCapacity(200.0, "ebod"), crop_coefficient=1.2)
    assert thirsty.soil_water_mm[-1] < reference.soil_water_mm[-1]


def test_stress_is_reported_in_days_not_in_array_elements():
    """The same drought, stepped daily and stepped in 5-day bins, must report the
    same duration — otherwise the number is not comparable between runs."""
    daily = run_balance(np.zeros(30), np.full(30, 4.0), WaterCapacity(100.0, "ebod"))
    # Same 30 days as six 5-day bins: rain and demand are totals per step.
    binned = run_balance(np.zeros(6), np.full(6, 20.0), WaterCapacity(100.0, "ebod"), step_days=5.0)
    assert binned.stress_days[-1] == pytest.approx(daily.stress_days[-1], abs=5.0)
    assert binned.stress_days[-1] > 20.0  # not 6, which is what counting elements gives
