"""A field's weather, soil and crop rotation, kept on disk (ticket P9b).

The forecast map and the field forecast need the site's weather and soil over whole
seasons. Each response is cached already, but assembling the bundle again took 7 s in a
fresh process (eBOD tiles decoded again, an Open-Meteo request that ends in the future
refused and repeated every time). `PointCollector.collect_site` keeps the bundle per
point and years: a repeat request, in this process or another, fetches nothing. A
season still running is assembled again after a few hours (`JsonCache.get_range`), and a
bundle short of a source the forecast needs is not kept at all.

Offline: every source is a stub.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

from remote_sensing_crop_forecast.collect import PointCollector
from remote_sensing_crop_forecast.config import Settings
from remote_sensing_crop_forecast.models import (
    CropParcel,
    PointQuery,
    SoilProfile,
    WeatherSeries,
)

#: 14 December 2026, 10:00 UTC.
NOW = datetime(2026, 12, 14, 10, tzinfo=UTC).timestamp()
HOUR = 3600.0
NEEDED = frozenset({"geosphere", "ebod", "invekos"})


class _Clock:
    def __init__(self) -> None:
        self.now = NOW

    def __call__(self) -> float:
        return self.now


class _Calls:
    def __init__(self) -> None:
        self.names: list[str] = []


def _collector(tmp_path: Any, clock: _Clock, calls: _Calls, failing: str | None = None):
    collector = PointCollector(Settings(cache_dir=tmp_path / "cache"), clock=clock)

    def source(name: str, value: Any) -> Any:
        def fetch(query: PointQuery, *args: Any, **kwargs: Any) -> Any:
            calls.names.append(name)
            if name == failing:
                raise OSError(f"{name} down")
            return value

        return fetch

    weather = WeatherSeries(
        source="geosphere",
        resource="spartacus-v2-1d-1km",
        timestamps=[datetime(2025, 5, 1, tzinfo=UTC)],
        variables={"TN": [8.0], "TX": [21.0], "RR": [2.5]},
        units={"TN": "degC", "TX": "degC", "RR": "mm"},
    )
    collector.geosphere.fetch_daily = source("geosphere", weather)  # type: ignore[method-assign]
    collector.open_meteo.fetch_daily = source("open_meteo", weather)  # type: ignore[method-assign]
    collector.soilgrids.fetch = source("soilgrids", SoilProfile(source="soilgrids"))  # type: ignore[method-assign]
    collector.ebod.fetch = source("ebod", SoilProfile(source="ebod", site={"ackerwert": 3.0}))  # type: ignore[method-assign]
    collector.invekos.fetch = source("invekos", [CropParcel(year=2025, snar_code="138")])  # type: ignore[method-assign]
    return collector


def _query(last_year: int) -> PointQuery:
    return PointQuery(
        lat=47.20491, lon=14.63426, start=date(2018, 1, 1), end=date(last_year, 12, 31)
    )


def test_a_site_once_collected_is_not_fetched_again_by_another_process(tmp_path):
    clock, calls = _Clock(), _Calls()
    first = _collector(tmp_path, clock, calls).collect_site(_query(2025), NEEDED)
    assert {"geosphere", "ebod", "invekos"} <= set(calls.names)

    clock.now += 20 * 24 * HOUR
    again = _Calls()
    second = _collector(tmp_path, clock, again).collect_site(_query(2025), NEEDED)
    assert again.names == []
    assert second == first
    assert second.soil[-1].site == {"ackerwert": 3.0}


def test_a_running_season_is_collected_again_after_some_hours(tmp_path):
    clock = _Clock()
    _collector(tmp_path, clock, _Calls()).collect_site(_query(2026), NEEDED)

    clock.now += 5 * HOUR
    soon = _Calls()
    _collector(tmp_path, clock, soon).collect_site(_query(2026), NEEDED)
    assert soon.names == []

    clock.now += 2 * HOUR
    later = _Calls()
    _collector(tmp_path, clock, later).collect_site(_query(2026), NEEDED)
    assert "geosphere" in later.names


def test_a_site_short_of_a_needed_source_is_not_kept(tmp_path):
    clock = _Clock()
    bundle = _collector(tmp_path, clock, _Calls(), failing="ebod").collect_site(
        _query(2025), NEEDED
    )
    assert "ebod" in bundle.errors

    again = _Calls()
    _collector(tmp_path, clock, again).collect_site(_query(2025), NEEDED)
    assert "ebod" in again.names


def test_a_source_the_forecast_does_without_does_not_stop_the_site_being_kept(tmp_path):
    # Open-Meteo's archive refuses an end date in the future, so a running season
    # never has it; the correction does not read it.
    clock = _Clock()
    _collector(tmp_path, clock, _Calls(), failing="open_meteo").collect_site(_query(2025), NEEDED)

    again = _Calls()
    _collector(tmp_path, clock, again).collect_site(_query(2025), NEEDED)
    assert again.names == []
