"""Event scoring (v3 T7): the rule detector against the hand labels.

Small known frames in, scores out: which labels the detector found, which of its
events no label backs, how far off its dates are, how long detection took and how
much of that was cloud, and what the restart did to the forecast.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from remote_sensing_crop_forecast.forecast.baselines import SeasonalClimatology
from remote_sensing_crop_forecast.forecast.correction import FEATURES, TreeEnsemble
from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow
from remote_sensing_crop_forecast.forecast.event_labels import EventLabel
from remote_sensing_crop_forecast.forecast.event_scoring import (
    cloud_gap_days,
    delay_scores,
    detection_scores,
    first_detection,
    match_events,
    radar_needed,
    restart_scores,
    split_halves,
)
from remote_sensing_crop_forecast.forecast.events import Event
from remote_sensing_crop_forecast.forecast.season_model import CropProfile, CropSeasonModel

MEADOW = "sites/meadow/2024"
SOY = "sites/soy/2024"
WHEAT = "wheat/wheat/2024"


def _label(key: str, crop: str, kind: str, day: str | None, confidence: str = "high") -> EventLabel:
    return EventLabel(key, crop, kind, day, confidence, "test", "2026-12-13")


def _event(kind, occurred: str, detected: str | None = None) -> Event:
    reaction = {"cut": "restart", "harvest": "end"}.get(kind, "flag")
    seen = date.fromisoformat(occurred)
    return Event(kind, seen, date.fromisoformat(detected) if detected else seen, reaction)


LABELS = [
    _label(MEADOW, "grassland_forage", "cut", "2024-05-20", "high"),
    _label(MEADOW, "grassland_forage", "cut", "2024-07-01", "low"),
    _label(SOY, "soybean", "resowing_bare", "2024-07-10", "medium"),
    _label(SOY, "soybean", "harvest", "2024-09-20", "medium"),
    _label(WHEAT, "winter_wheat", "none", None, "high"),
]
DETECTIONS = {
    MEADOW: [
        _event("cut", "2024-05-25"),  # 5 days after the first label: found
        _event("cut", "2024-07-26"),  # 25 days after a low-confidence label: found
        _event("cut", "2024-09-05"),  # no label: a false detection
    ],
    SOY: [
        _event("resowing", "2024-07-25"),  # 15 days, medium: found
        _event("harvest", "2024-08-27"),  # 24 days early, medium: missed, and false
    ],
    WHEAT: [_event("unexplained_drop", "2024-05-01")],  # nothing labelled: false
}


def test_a_label_is_found_by_a_detection_of_its_type_within_its_confidences_tolerance():
    labels, detections = match_events(LABELS, DETECTIONS)

    found = labels.set_index(["key", "type", "date"])["found"]
    assert found[(MEADOW, "cut", date(2024, 5, 20))]
    assert found[(MEADOW, "cut", date(2024, 7, 1))]
    assert found[(SOY, "resowing_bare", date(2024, 7, 10))]
    assert not found[(SOY, "harvest", date(2024, 9, 20))]
    # `none` is no event: nothing to find.
    assert set(labels["type"]) == {"cut", "resowing_bare", "harvest"}

    errors = labels.set_index(["key", "type"])["error_days"].dropna().sort_values()
    assert errors.tolist() == [5, 15, 25]

    false = detections[~detections["matched"]]
    assert sorted(zip(false["key"], false["type"], strict=True)) == [
        (MEADOW, "cut"),
        (SOY, "harvest"),
        (WHEAT, "unexplained_drop"),
    ]


def test_one_detection_finds_one_label_the_closest():
    # Two labelled cuts ten days apart and one detected cut between them: it finds the
    # nearer label, and the other stays missed.
    labels = [
        _label(MEADOW, "grassland_forage", "cut", "2024-05-10", "medium"),
        _label(MEADOW, "grassland_forage", "cut", "2024-05-20", "medium"),
    ]

    scored, detections = match_events(labels, {MEADOW: [_event("cut", "2024-05-17")]})

    assert scored.set_index("date")["found"].to_dict() == {
        date(2024, 5, 10): False,
        date(2024, 5, 20): True,
    }
    assert detections["matched"].tolist() == [True]


SEASONS = {MEADOW: "grassland_forage", SOY: "soybean", WHEAT: "winter_wheat"}


def test_scores_per_type_count_found_labels_and_false_detections_per_field_season():
    scores = detection_scores(*match_events(LABELS, DETECTIONS), SEASONS)

    assert scores.loc["cut", ["labels", "found"]].tolist() == [2, 2]
    assert scores.loc["harvest", ["labels", "found"]].tolist() == [1, 0]
    assert scores.loc["resowing_bare", "share"] == 1.0
    assert np.isnan(scores.loc["unexplained_drop", "share"])
    # Cuts can only happen on the one meadow; the other types on the two arable fields.
    assert scores.loc["cut", ["seasons", "false"]].tolist() == [1, 1]
    assert scores.loc["harvest", "false_per_season"] == 0.5
    assert scores.loc["unexplained_drop", "false_per_season"] == 0.5
    assert scores.loc["resowing_bare", "false_per_season"] == 0.0
    assert scores.loc["cut", "error_median"] == 15.0
    assert scores.loc["cut", "error_mae"] == 15.0
    # Two labels decide nothing about 80 %.
    assert scores.loc["cut", "lo"] < 0.8 <= scores.loc["cut", "hi"]
    assert scores.loc["cut", "verdict"] == "undecided"


def test_scores_on_confident_labels_leave_the_uncertain_ones_out_but_call_nothing_false():
    """The low-confidence cut does not count towards the share found or the date error.
    The detection that found it is still not a false one: there was an event there."""
    matched = match_events(LABELS, DETECTIONS)

    scores = detection_scores(*matched, SEASONS, confidences=("high", "medium"))

    assert scores.loc["cut", ["labels", "found"]].tolist() == [1, 1]
    assert scores.loc["cut", "error_mae"] == 5.0
    assert scores.loc["cut", ["seasons", "false"]].tolist() == [1, 1]
    assert scores.loc["harvest", ["labels", "found", "false"]].tolist() == [1, 0, 1]


def _many(found: int, total: int) -> tuple[list[EventLabel], dict[str, list[Event]]]:
    labels, detections = [], {}
    for i in range(total):
        key = f"sites/field{i:02d}/2024"
        labels.append(_label(key, "winter_wheat", "harvest", "2024-07-10"))
        detections[key] = [_event("harvest", "2024-07-12")] if i < found else []
    return labels, detections


def test_a_type_passes_80_percent_only_when_its_interval_lies_above_it():
    labels, detections = _many(30, 30)
    seasons = {label.key: label.crop_key for label in labels}
    passing = detection_scores(*match_events(labels, detections), seasons)
    assert passing.loc["harvest", "verdict"] == "passes"

    labels, detections = _many(10, 30)
    scores = detection_scores(*match_events(labels, detections), seasons)
    assert scores.loc["harvest", "share"] == pytest.approx(1 / 3)
    assert scores.loc["harvest", "hi"] < 0.8
    assert scores.loc["harvest", "verdict"] == "below"


def test_the_labels_split_into_two_seeded_halves_even_per_crop():
    seasons = {f"sites/f{i:02d}/2024": "winter_wheat" for i in range(7)}
    seasons |= {f"sites/g{i:02d}/2024": "grassland_forage" for i in range(4)}

    halves = split_halves(seasons, seed=1)

    assert set(halves) == set(seasons) and set(halves.values()) == {"tuning", "held_out"}
    for crop, total in (("winter_wheat", 7), ("grassland_forage", 4)):
        held_out = sum(halves[k] == "held_out" for k, c in seasons.items() if c == crop)
        assert held_out in (total // 2, total - total // 2)
    # The same seed gives the same halves, whatever order the seasons come in.
    assert split_halves(dict(reversed(list(seasons.items()))), seed=1) == halves
    assert split_halves(seasons, seed=2) != halves


def _soy_shape(index: pd.DatetimeIndex) -> np.ndarray:
    """Bare until day 140, a canopy peaking mid-July, bare again from day 255: the
    calendar's canopy collapses around 30 August."""
    doy = np.asarray(index.dayofyear, float)
    return np.clip(np.sin(np.pi * (doy - 140) / 115), 0, None) * ((doy > 140) & (doy < 255))


def _soy_model() -> CropSeasonModel:
    curves = []
    for year in range(2019, 2024):
        index = pd.date_range(f"{year}-01-01", f"{year}-10-31", freq="5D")
        curves += [pd.Series(0.3 + level * _soy_shape(index), index=index) for level in (3, 4, 5)]
    climatology = SeasonalClimatology.fit({"lai": curves})
    return CropSeasonModel({"soybean": CropProfile("soybean", climatology, 20.0)})


def _soy_field(end: str, overrides: dict[str, float | None]) -> tuple[list[date], np.ndarray]:
    first = date(2024, 3, 1)
    dates = [
        first + timedelta(days=5 * i)
        for i in range((date.fromisoformat(end) - first).days // 5 + 1)
    ]
    values = 0.3 + 4.0 * _soy_shape(pd.DatetimeIndex(dates))
    for day, value in overrides.items():
        values[dates.index(date.fromisoformat(day))] = np.nan if value is None else value
    return dates, values


def test_a_harvest_behind_clouds_is_detected_late_and_the_clouds_are_most_of_the_delay():
    # Harvested on 23 August; 28 August and 2 September are cloudy, and the second
    # bare scene that confirms the harvest comes on 7 September.
    after = {"2024-08-23": 0.4, "2024-08-28": None, "2024-09-02": None, "2024-09-07": 0.4}
    dates, values = _soy_field("2024-09-12", after | {"2024-09-12": 0.4})
    profile = _soy_model().profiles["soybean"]

    detected = first_detection(dates, values, profile, "harvest", date(2024, 8, 23), 10)

    assert detected == date(2024, 9, 7)
    observed = np.isfinite(values)
    assert cloud_gap_days(date(2024, 8, 23), detected, dates, observed) == 10
    # A labelled date between grid steps counts the steps after it.
    assert cloud_gap_days(date(2024, 8, 21), detected, dates, observed) == 10
    # Nothing of the type near the label: never detected.
    assert (
        first_detection(dates, values, profile, "unexplained_drop", date(2024, 8, 23), 10) is None
    )


def test_an_event_is_detected_on_the_series_as_it_was_known_that_day():
    # Bare on 23 and 28 August, then a scene at 3.0 on 2 September: the whole record
    # strikes 28 August as haze, but on that day it confirmed the harvest.
    after = {"2024-08-23": 0.4, "2024-08-28": 0.4, "2024-09-02": 3.0, "2024-09-07": 0.4}
    dates, known = _soy_field("2024-09-12", after | {"2024-09-12": 0.4})
    record = known.copy()
    record[dates.index(date(2024, 8, 28))] = np.nan
    profile = _soy_model().profiles["soybean"]

    online = first_detection(dates, record, profile, "harvest", date(2024, 8, 23), 10, known=known)

    assert online == date(2024, 8, 28)


def _delays(rows: list[tuple[str, int, int]]) -> pd.DataFrame:
    return pd.DataFrame(
        [(f"sites/f{i}/2024", kind, d, g) for i, (kind, d, g) in enumerate(rows)],
        columns=["key", "type", "delay_days", "gap_days"],
    )


def test_radar_is_needed_when_detection_is_slow_and_mostly_waits_for_clear_sky():
    slow = _delays([("cut", 5, 0), ("cut", 15, 10), ("harvest", 20, 15), ("harvest", 30, 20)])

    scores = delay_scores(slow)

    assert scores.loc["all", "events"] == 4
    assert scores.loc["all", "median_delay"] == 17.5
    assert scores.loc["all", "cloud_share"] == pytest.approx(45 / 70)
    assert scores.loc["cut", "median_delay"] == 10.0
    assert scores.loc["all", "lo"] <= 17.5 <= scores.loc["all", "hi"]
    assert radar_needed(scores)


def test_radar_is_not_needed_when_detection_is_quick_or_not_held_up_by_clouds():
    # Quick: median 7.5 days, although most of it is cloud.
    assert not radar_needed(delay_scores(_delays([("cut", 5, 5), ("cut", 10, 10)])))
    # Slow, but the rules wait for clear scenes that came: a third of it is cloud. A
    # detection before the labelled date counts as no delay and no cloud.
    slow_clear = _delays([("harvest", 15, 5), ("harvest", 30, 10), ("harvest", -5, 0)])
    scores = delay_scores(slow_clear)
    assert scores.loc["all", "median_delay"] == 15.0
    assert scores.loc["all", "cloud_share"] == pytest.approx(15 / 45)
    assert not radar_needed(scores)


def _grass_model() -> CropSeasonModel:
    """Grassland green from April to October at about LAI 3.3, with a correction
    that lifts a field whose season maximum so far exceeds 3.0 by 1.5: it reads what
    the forecast still remembers of the uncut sward."""
    curves = []
    for year in range(2019, 2024):
        index = pd.date_range(f"{year}-01-01", f"{year}-10-31", freq="5D")
        doy = np.asarray(index.dayofyear, float)
        shape = np.clip(np.sin(np.pi * (doy - 70) / 240), 0, None) * ((doy > 70) & (doy < 310))
        curves += [pd.Series(0.3 + level * shape, index=index) for level in (3, 4, 5)]
    tree = {
        "feature": np.array([FEATURES.index("season_max"), 0, 0]),
        "threshold": np.array([3.0, 0.0, 0.0]),
        "missing_left": np.array([True, False, False]),
        "left": np.array([1, 0, 0]),
        "right": np.array([2, 0, 0]),
        "leaf": np.array([False, True, True]),
        "value": np.array([0.0, 0.0, 1.5]),
    }
    profile = CropProfile("grassland_forage", SeasonalClimatology.fit({"lai": curves}), 20.0)
    return CropSeasonModel(
        {"grassland_forage": profile}, correction=TreeEnsemble(baseline=0.0, trees=[tree])
    )


class _ZeroTirex:
    def predict_batch(self, windows):
        return [np.zeros((1, 9, w.horizon)) for w in windows]


def _grass_window(context: dict[str, float | None], truth: list[float]) -> ForecastWindow:
    """A meadow observed from 1 March to 4 June 2024 (`context` overrides its usual
    LAI 3.8), forecast three steps ahead against `truth`."""
    first = date(2024, 3, 1)
    days = [first + timedelta(days=5 * i) for i in range(20 + len(truth))]
    values = np.array([context.get(d.isoformat(), 3.8) for d in days[:20]], dtype=float)
    values = np.where(np.array([v is None for v in values]), np.nan, values)
    return ForecastWindow(
        target_context=values[None, :],
        target_horizon=np.array([truth]),
        past_context=None,
        future_full=None,
        target_names=("lai",),
        timestamps=pd.DatetimeIndex(days),
        observed_context=np.isfinite(values).astype(float),
        observed_horizon=np.ones(len(truth)),
        latitude=48.0,
        longitude=16.0,
        snar_code="701",
        label="jun05",
    )


def test_after_a_cut_the_restarted_forecast_is_scored_against_v2s_on_the_same_window():
    # Cut on 25 May (0.8), regrowing; the sward then regrows slowly to 2.6.
    cut = {"2024-05-25": 0.8, "2024-05-30": 1.2, "2024-06-04": 1.7}
    regrowth = [2.0, 2.3, 2.6]
    uncut = _grass_window({}, [3.8, 3.8, 3.8])

    scores = restart_scores([_grass_window(cut, regrowth), uncut], _grass_model(), _ZeroTirex())

    # Only the window after the cut is scored, once as v2 and once restarted.
    assert sorted(scores["arm"]) == ["restart", "v2"]
    assert set(scores["event"]) == {"cut"} and set(scores["crop_key"]) == {"grassland_forage"}
    assert set(scores["event_date"]) == {date(2024, 5, 25)}
    mae = scores.set_index("arm")["mae"]
    # v2 keeps the uncut sward in view and lifts the forecast by 1.5; the restart does not.
    assert mae["restart"] < mae["v2"] - 1.0
    for column in ("lat", "lon", "origin", "label", "crps", "coverage_80"):
        assert column in scores.columns
