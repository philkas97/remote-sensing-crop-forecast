"""The scene search of a field read, kept on disk (ticket P9b).

A forecast map reads a field from 1 August 2018 to the forecast date, and the STAC
searches behind that read (Collection 1, the 2022 fill, the mirror) took 36-114 s of
every request. They are now searched one calendar year at a time and kept per field
footprint and year: a repeat request, or one from a fresh process, searches nothing,
and a later forecast date searches only its own year again. A year still open when it
was searched is searched again after a few hours (`JsonCache.get_range`).

Offline: the STAC clients are stubs, and no scene has assets, so nothing is read.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

from remote_sensing_crop_forecast.cache import JsonCache
from remote_sensing_crop_forecast.config import Settings
from remote_sensing_crop_forecast.field import FieldExtractor
from remote_sensing_crop_forecast.sources.mirror import PlanetaryMirror

C1 = "sentinel-2-c1-l2a"
FILL = "sentinel-2-l2a"
FIELD = {
    "type": "Polygon",
    "coordinates": [
        [[16.700, 48.200], [16.701, 48.200], [16.701, 48.201], [16.700, 48.201], [16.700, 48.200]]
    ],
}
#: 14 December 2026, 10:00 UTC.
NOW = datetime(2026, 12, 14, 10, tzinfo=UTC).timestamp()
HOUR = 3600.0


def _item(collection: str, day: str) -> dict[str, Any]:
    return {
        "id": f"{collection}-{day}",
        "collection": collection,
        "properties": {
            "datetime": f"{day}T10:00:00Z",
            "eo:cloud_cover": 10.0,
            "s2:product_uri": f"S2A_MSIL2A_{day.replace('-', '')}T100000_N0511_R122_T33UXP_x",
            "view:incidence_angle": 5.0,
            "view:azimuth": 100.0,
        },
        "links": [{"rel": "self", "href": "https://example.org/item"}],
        "assets": {},
    }


SCENES = {
    C1: [_item(C1, f"{year}-06-01") for year in (2019, 2020, 2021, 2023, 2024, 2025, 2026)]
    + [_item(C1, "2026-05-18"), _item(C1, "2026-12-12")],
    FILL: [_item(FILL, "2022-06-01")],
}


class _Search:
    def __init__(self, items: list[dict[str, Any]]) -> None:
        self._items = items

    def items(self) -> list[Any]:
        return [type("I", (), {"to_dict": lambda self, p=p: p})() for p in self._items]


class _Client:
    """Earth Search: items of a collection whose day lies in the datetime range."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def search(self, collections: list[str], datetime: str, **kwargs: Any) -> _Search:
        self.calls.append((collections[0], datetime))
        start, end = datetime.split("/")
        return _Search(
            [
                dict(i)
                for i in SCENES.get(collections[0], [])
                if start <= i["properties"]["datetime"][:10] <= end
            ]
        )


class _Clock:
    def __init__(self) -> None:
        self.now = NOW

    def __call__(self) -> float:
        return self.now


class _Process:
    """One process: its own extractor and STAC client, over the shared disk cache."""

    def __init__(self, tmp_path: Any, clock: _Clock, mirror: PlanetaryMirror | None = None):
        settings = Settings(cache_dir=tmp_path / "cache", s2_fill_collection=FILL)
        self.extractor = FieldExtractor(
            settings, cache=JsonCache(settings, clock=clock), mirror=mirror
        )
        self.client = _Client()
        self.extractor.sentinel2._client = self.client

    def read(self, start: date, end: date, **kwargs: Any) -> Any:
        return self.extractor.extract(FIELD, start, end, cell_size_m=10.0, **kwargs)


def test_a_repeat_read_from_a_fresh_process_searches_nothing(tmp_path):
    clock = _Clock()
    first = _Process(tmp_path, clock)
    grid = first.read(date(2018, 8, 1), date(2026, 5, 15))
    assert grid.scene_count == 7  # 2019-2025, the 2022 one from the fill collection
    assert (FILL, "2022-01-01/2022-12-31") in first.client.calls

    clock.now += 30 * 24 * HOUR
    second = _Process(tmp_path, clock)
    again = second.read(date(2018, 8, 1), date(2026, 5, 15))
    assert second.client.calls == []
    assert again.scene_count == grid.scene_count


def test_a_later_forecast_date_searches_only_its_own_year_again(tmp_path):
    clock = _Clock()
    _Process(tmp_path, clock).read(date(2018, 8, 1), date(2026, 5, 15))

    later = _Process(tmp_path, clock)
    grid = later.read(date(2018, 8, 1), date(2026, 5, 20))
    assert later.client.calls == [(C1, "2026-01-01/2026-05-20")]
    assert grid.scene_count == 8  # the 18 May scene joins


def test_a_read_up_to_today_searches_the_open_year_again_after_some_hours(tmp_path):
    clock = _Clock()
    _Process(tmp_path, clock).read(date(2018, 8, 1), date(2026, 12, 14))

    clock.now += 5 * HOUR
    soon = _Process(tmp_path, clock)
    soon.read(date(2018, 8, 1), date(2026, 12, 14))
    assert soon.client.calls == []

    clock.now += 2 * HOUR
    later = _Process(tmp_path, clock)
    later.read(date(2018, 8, 1), date(2026, 12, 14))
    assert later.client.calls == [(C1, "2026-01-01/2026-12-14")]


def test_the_search_reports_its_progress_year_by_year(tmp_path):
    seen: list[tuple[int, int]] = []
    _Process(tmp_path, _Clock()).read(
        date(2018, 8, 1),
        date(2026, 5, 15),
        search_progress=lambda done, total: seen.append((done, total)),
    )
    assert seen == [(done, 9) for done in range(10)]  # 2018-2026, from nothing to all


def _pc(day: str) -> dict[str, Any]:
    product = f"S2A_MSIL2A_{day.replace('-', '')}T100000_N0511_R122_T33UXP_x"
    return {
        "id": product,
        "properties": {"datetime": f"{day}T10:00:00Z", "s2:product_uri": product},
        "assets": {
            "SCL": {"href": f"pc/{day}/SCL.tif", "roles": ["data"]},
            "B04": {"href": f"pc/{day}/B04.tif"},
            "visual": {"href": f"pc/{day}/TCI.tif"},
        },
    }


class _MirrorSearch:
    def __init__(self, fail: bool = False) -> None:
        self.calls: list[tuple[date, date]] = []
        self.fail = fail

    def __call__(self, bounds: Any, start: date, end: date) -> list[dict[str, Any]]:
        self.calls.append((start, end))
        if self.fail:
            raise OSError("mirror down")
        return [_pc("2024-06-01")] if start <= date(2024, 6, 1) <= end else []


def _scenes_of(process: _Process, start: date, end: date) -> list[dict[str, Any]]:
    """The scenes a read would read, as the extractor found them."""
    return process.extractor._search(FIELD_BOUNDS, start, end, None)


FIELD_BOUNDS = (16.700, 48.200, 16.701, 48.201)


def test_the_mirror_twins_are_kept_with_the_scenes(tmp_path):
    clock = _Clock()
    search = _MirrorSearch()
    first = _Process(tmp_path, clock, PlanetaryMirror(search=search))
    found = _scenes_of(first, date(2024, 1, 1), date(2024, 12, 31))
    assert found[0]["rscf:mirror"] == {
        "scl": "pc/2024-06-01/SCL.tif",
        "B04": "pc/2024-06-01/B04.tif",
    }

    again = _MirrorSearch()
    second = _Process(tmp_path, clock, PlanetaryMirror(search=again))
    assert _scenes_of(second, date(2024, 1, 1), date(2024, 12, 31)) == found
    assert again.calls == []


def test_a_mirror_that_could_not_be_searched_is_searched_again_next_time(tmp_path):
    clock = _Clock()
    down = _MirrorSearch(fail=True)
    found = _scenes_of(
        _Process(tmp_path, clock, PlanetaryMirror(search=down)),
        date(2024, 1, 1),
        date(2024, 12, 31),
    )
    assert "rscf:mirror" not in found[0]  # read from Collection 1, slowly but right

    back = _MirrorSearch()
    found = _scenes_of(
        _Process(tmp_path, clock, PlanetaryMirror(search=back)),
        date(2024, 1, 1),
        date(2024, 12, 31),
    )
    assert back.calls == [(date(2024, 1, 1), date(2024, 12, 31))]
    assert "rscf:mirror" in found[0]
