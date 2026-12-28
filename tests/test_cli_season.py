"""`rscf season` for a past date: nothing after `--date` reaches the forecast."""

from __future__ import annotations

import sys
from datetime import date, datetime, timedelta

import numpy as np
from typer.testing import CliRunner

from remote_sensing_crop_forecast import cli
from remote_sensing_crop_forecast.models import (
    CropParcel,
    Observation,
    PointBundle,
    PointQuery,
    SceneClass,
    WeatherSeries,
)

# Not a step of the grid that starts on 1 October: its step holds 2 to 6 June.
ON = date(2024, 6, 3)


def _bundle(last: date) -> PointBundle:
    """A wheat field with cloud before `ON`; after it, a crash and a downpour."""
    first = date(2023, 10, 1)
    days = [first + timedelta(days=i) for i in range((last - first).days + 1)]
    scenes = [
        day for i, day in enumerate(days) if i % 5 == 0 and not ON - timedelta(20) <= day <= ON
    ] + ([ON + timedelta(1)] if last > ON else [])
    return PointBundle(
        query=PointQuery(lat=48.2, lon=16.7, start=first, end=date(2024, 7, 31)),
        observations=[
            Observation(
                datetime=datetime(day.year, day.month, day.day),
                collection="sentinel-2-c1-l2a",
                item_id=str(day),
                reflectance={},
                scene_class=SceneClass.VEGETATION,
                biophysical={
                    "lai": 0.3 if day > ON else float(0.5 + 4 * np.sin(np.pi * i / 70) ** 2)
                },
            )
            for i, day in enumerate(sorted(scenes))
        ],
        weather=[
            WeatherSeries(
                source="geosphere",
                resource="spartacus-v2-1d-1km",
                timestamps=[datetime(d.year, d.month, d.day) for d in days],
                variables={
                    "TN": [8.0] * len(days),
                    "TX": [18.0] * len(days),
                    "RR": [100.0 if d > ON else 1.0 for d in days],
                },
                units={},
            )
        ],
        crops=[CropParcel(year=2024, snar_code="138")],
    )


def _run(monkeypatch, bundle: PointBundle) -> list[list[str]]:
    class _Invekos:
        def fetch(self, query):
            return [CropParcel(year=2024, snar_code="138", crop_name="WW")]

    class _Collector:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def collect(self, query, **kwargs):
            return bundle

    monkeypatch.setattr(cli, "InvekosSource", _Invekos)
    monkeypatch.setattr(cli, "PointCollector", _Collector)
    monkeypatch.setitem(sys.modules, "tirex2", None)  # the anchored calendar alone
    result = CliRunner().invoke(
        cli.app, ["season", "--lat", "48.2", "--lon", "16.7", "--date", str(ON)]
    )
    assert result.exit_code == 0, result.output
    return [line.split() for line in result.output.splitlines() if line[:3] == "202"]


def test_a_past_forecast_reads_nothing_from_after_its_date(monkeypatch):
    whole = _run(monkeypatch, _bundle(date(2024, 7, 31)))
    known = _run(monkeypatch, _bundle(ON))

    assert whole[0][0] == "2024-06-07"  # the first step after the date
    # date, p10, p50, p90, usual; only the truth column may know the later record
    assert [row[:5] for row in whole] == [row[:5] for row in known]
    assert any(row[5] != "." for row in whole)


SOWN = date(2024, 11, 20)


def _season_on(monkeypatch, on: date, crops: dict[int, str], published: bool = False):
    """`rscf season --date on` at a point with `crops` declared; `published` says
    whether INVEKOS has the declaration of the season after `on`'s year."""

    class _Invekos:
        def fetch(self, query):
            return [
                CropParcel(year=year, snar_code=code, crop_name=code)
                for year, code in crops.items()
                if query.start.year <= year <= query.end.year
            ]

        def is_published(self, year):
            return published or year in crops

    class _Collector:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def collect(self, query, **kwargs):
            return _bundle(on)

    monkeypatch.setattr(cli, "InvekosSource", _Invekos)
    monkeypatch.setattr(cli, "PointCollector", _Collector)
    monkeypatch.setitem(sys.modules, "tirex2", None)
    return CliRunner().invoke(
        cli.app, ["season", "--lat", "48.2", "--lon", "16.7", "--date", str(on)]
    )


def test_a_just_sown_winter_crop_is_forecast_to_its_own_harvest(monkeypatch):
    result = _season_on(monkeypatch, SOWN, {2024: "138", 2025: "138"})

    assert result.exit_code == 0, result.output
    assert "forecast from 2024-11-20 to 2025-07-31" in result.output


def test_a_declaration_not_published_yet_is_said_so(monkeypatch):
    result = _season_on(monkeypatch, SOWN, {2024: "138"})

    assert result.exit_code == 1
    assert "2024-07-31" in result.output
    assert "not published the 2025 declaration yet" in result.output


def test_after_harvest_a_spring_crop_next_year_leaves_the_season_ended(monkeypatch):
    result = _season_on(monkeypatch, SOWN, {2024: "138", 2025: "105"})

    assert result.exit_code == 1
    assert "season ended on 2024-07-31" in result.output
    assert "published" not in result.output


def test_a_spring_crop_still_standing_in_october_keeps_its_season(monkeypatch):
    # Sugar beet stands into the autumn; winter wheat follows it in the declaration.
    result = _season_on(monkeypatch, date(2024, 10, 5), {2024: "651", 2025: "138"})

    assert result.exit_code == 0, result.output
    assert "to 2024-" in result.output
