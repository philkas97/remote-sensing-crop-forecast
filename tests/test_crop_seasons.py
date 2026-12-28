"""Which season a day belongs to, and from when a crop's forecasts were scored."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from remote_sensing_crop_forecast.forecast import correction, phenology
from remote_sensing_crop_forecast.forecast.crops import CROP_CALENDARS

WHEAT, MAIZE = CROP_CALENDARS["winter_wheat"], CROP_CALENDARS["grain_maize"]


@pytest.mark.parametrize(
    ("day", "start"),
    [
        (date(2025, 5, 15), date(2024, 10, 1)),
        (date(2025, 9, 30), date(2024, 10, 1)),
        (date(2025, 11, 10), date(2025, 10, 1)),  # this autumn's sowing, not last year's
    ],
)
def test_winter_wheat_in_november_is_the_stand_just_sown(day, start):
    assert WHEAT.season_began(day) == start
    # The weather sums of the correction's trees start with the same season.
    assert correction.season_start("winter_wheat", pd.Timestamp(day)) == pd.Timestamp(start)
    assert phenology.season_start("winter_wheat", pd.Timestamp(day)) == pd.Timestamp(start)


def test_a_spring_crops_season_is_its_calendar_year():
    assert MAIZE.season_began(date(2025, 11, 10)) == date(2025, 1, 1)
    assert correction.season_start("grain_maize", pd.Timestamp("2025-11-10")) == pd.Timestamp(
        "2025-01-01"
    )


def test_the_first_scored_origin_is_the_first_named_one_of_the_season():
    assert WHEAT.first_scored_origin(date(2025, 2, 1)) == date(2025, 4, 15)
    assert WHEAT.first_scored_origin(date(2025, 11, 10)) == date(2026, 4, 15)
    assert MAIZE.first_scored_origin(date(2025, 2, 1)) == date(2025, 6, 1)


@pytest.mark.parametrize(
    ("day", "since", "end"),
    [
        (date(2024, 5, 15), None, date(2024, 7, 31)),
        (date(2024, 8, 10), None, date(2024, 7, 31)),  # stubble: that season is over
        (date(2024, 11, 20), None, date(2025, 7, 31)),  # just sown
        (date(2024, 11, 20), date(2024, 10, 1), date(2025, 7, 31)),
        # A range that holds the summer before is about the season harvested then: the
        # web app's default, 1 March to 28 October.
        (date(2024, 10, 28), date(2024, 3, 1), date(2024, 7, 31)),
        # A series of several seasons that is past New Year is about the running one.
        (date(2025, 5, 15), date(2023, 3, 1), date(2025, 7, 31)),
    ],
)
def test_the_season_a_winter_crop_ends_in(day, since, end):
    assert WHEAT.season_ends(day, since=since) == end


def test_a_spring_crops_season_ends_in_its_calendar_year():
    assert MAIZE.season_ends(date(2025, 11, 10), since=date(2025, 3, 1)) == date(2025, 9, 30)
