"""Event labels (T5): the sample, the page record, the labels file and the spot-check."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from remote_sensing_crop_forecast.forecast.baselines import SeasonalClimatology
from remote_sensing_crop_forecast.forecast.event_labels import (
    EventLabel,
    FieldSeason,
    draw_sample,
    draw_spot_check,
    label_summary,
    read_labels,
    season_record,
    write_labels,
)


def _seasons(counts: dict[str, int]) -> list[FieldSeason]:
    out = []
    for crop, n in counts.items():
        for i in range(n):
            out.append(
                FieldSeason(
                    dataset="sites",
                    site_id=f"{crop}-{i}",
                    year=2019 + i % 8,
                    snar_code="138",
                    crop_key=crop,
                    crop_name=crop.upper(),
                    lat=48.0,
                    lon=15.0,
                    bundesland="Niederösterreich",
                )
            )
    return out


def test_sample_spreads_evenly_over_crop_groups_and_fills_from_the_large_ones() -> None:
    pool = _seasons({"winter_wheat": 100, "grain_maize": 100, "pulses": 5})

    sample = draw_sample(pool, n_total=60, seed=7)

    counts = Counter(season.crop_key for season in sample)
    # Pulses has only 5: all of them, and the other two share the rest equally.
    assert counts == {"pulses": 5, "winter_wheat": 28, "grain_maize": 27} or counts == {
        "pulses": 5,
        "winter_wheat": 27,
        "grain_maize": 28,
    }
    assert len({season.key for season in sample}) == 60


def test_sample_is_reproducible_from_its_seed_and_changes_with_it() -> None:
    pool = _seasons({"winter_wheat": 50, "grain_maize": 50, "soybean": 50})

    first = draw_sample(pool, n_total=30, seed=1)
    again = draw_sample(list(reversed(pool)), n_total=30, seed=1)
    other = draw_sample(pool, n_total=30, seed=2)

    assert [s.key for s in first] == [s.key for s in again]
    assert {s.key for s in first} != {s.key for s in other}


def _wheat(year: int = 2021) -> FieldSeason:
    return FieldSeason(
        dataset="wheat",
        site_id="abc",
        year=year,
        snar_code="138",
        crop_key="winter_wheat",
        crop_name="WINTERWEICHWEIZEN",
        lat=48.2,
        lon=16.1,
        bundesland="Niederösterreich",
    )


def test_season_record_holds_the_crop_season_with_only_clear_observations() -> None:
    dates = pd.date_range("2020-06-01", "2021-12-31", freq="5D")
    frame = pd.DataFrame({"lai": np.linspace(0.0, 3.0, len(dates)), "observed": 1.0}, index=dates)
    cloudy = dates[(dates >= "2021-05-01")][0]
    frame.loc[cloudy, "observed"] = 0.0  # interpolated, not seen
    # A flat calendar: 1.0 at 10 %, 2.0 at the median, 3.0 at 90 % on every day.
    table = np.tile(np.linspace(1.0, 3.0, 9), (366, 1))
    climatology = SeasonalClimatology({"lai": table})

    record = season_record(_wheat(), frame, climatology)

    # Winter wheat 2021: from 1 October 2020 to the end of August 2021.
    assert "2020-10-01" <= record["dates"][0] < "2020-10-06"
    assert "2021-08-26" < record["dates"][-1] <= "2021-08-31"
    index = record["dates"].index(cloudy.date().isoformat())
    assert record["lai"][index] is None
    assert record["lai"][index - 1] is not None
    assert record["band"]["p10"][0] == 1.0
    assert record["band"]["p50"][0] == 2.0
    assert record["band"]["p90"][0] == 3.0
    assert record["key"] == "wheat/abc/2021"
    assert record["crop_key"] == "winter_wheat"


def _label(**overrides: object) -> EventLabel:
    fields: dict[str, object] = {
        "key": "wheat/abc/2021",
        "crop_key": "winter_wheat",
        "type": "harvest",
        "date": "2021-07-14",
        "confidence": "high",
        "labeller": "claude",
        "labelled_on": "2026-12-13",
        "note": "collapse from 4.1 to 0.6 between 9 and 19 July",
    }
    fields.update(overrides)
    return EventLabel(**fields)  # type: ignore[arg-type]


def test_labels_file_round_trips_several_events_per_field_season(tmp_path: Path) -> None:
    labels = [
        _label(),
        _label(key="sites/g1/2022", crop_key="grassland_forage", type="cut", date="2022-05-20"),
        _label(key="sites/g1/2022", crop_key="grassland_forage", type="cut", date="2022-07-02"),
        _label(key="sites/m1/2023", crop_key="grain_maize", type="none", date=None, note=""),
    ]
    path = tmp_path / "event_labels.csv"

    write_labels(path, labels)

    read = read_labels(path)
    assert len(read) == len(labels)
    assert set(read) == set(labels)


def test_spot_check_draws_field_seasons_not_rows_reproducibly() -> None:
    labels = [
        _label(key=f"sites/g{i}/2022", crop_key="grassland_forage", type="cut", date=day)
        for i in range(40)
        for day in ("2022-05-20", "2022-07-02")
    ]

    drawn = draw_spot_check(labels, n=30, seed=3)

    assert len(drawn) == 30 == len(set(drawn))
    assert set(drawn) <= {label.key for label in labels}
    assert drawn == draw_spot_check(list(reversed(labels)), n=30, seed=3)


def test_summary_counts_events_and_field_seasons_per_crop_group() -> None:
    labels = [
        _label(),
        _label(key="wheat/b/2022", type="none", date=None),
        _label(key="sites/g1/2022", crop_key="grassland_forage", type="cut", date="2022-05-20"),
        _label(key="sites/g1/2022", crop_key="grassland_forage", type="cut", date="2022-07-02"),
    ]

    summary = label_summary(labels)

    assert summary.loc["winter_wheat", "field_seasons"] == 2
    assert summary.loc["winter_wheat", "harvest"] == 1
    assert summary.loc["winter_wheat", "none"] == 1
    assert summary.loc["grassland_forage", "cut"] == 2
    assert summary.loc["grassland_forage", "field_seasons"] == 1
    assert summary.loc["total", "field_seasons"] == 3
    assert summary.loc["total", "cut"] == 2
    assert summary.loc["total", "unexplained_drop"] == 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"type": "hail"},  # a cause is never a type
        {"date": None},  # an event needs its date
        {"type": "none", "date": "2021-07-14"},  # nothing happened, on no date
        {"confidence": "certain"},
        {"date": "14.07.2021"},
    ],
)
def test_a_malformed_label_is_refused(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        _label(**overrides)
