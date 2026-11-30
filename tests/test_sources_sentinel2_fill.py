"""The 2022 fill collection: searched only for its years, converted per item.

Offline: the STAC client is a stub that records what was asked of it.
"""

from __future__ import annotations

from datetime import date

import pytest

from remote_sensing_crop_forecast.config import Settings
from remote_sensing_crop_forecast.models import PointQuery
from remote_sensing_crop_forecast.sources.sentinel2 import Sentinel2Source


class _Item:
    def __init__(self, payload):
        self.payload = payload

    def to_dict(self):
        return self.payload


class _Search:
    def __init__(self, items):
        self._items = items

    def items(self):
        return [_Item(i) for i in self._items]


class _Client:
    def __init__(self):
        self.calls = []

    def search(self, collections, datetime, **kwargs):
        self.calls.append((collections[0], datetime))
        year = datetime[:4]
        return _Search(
            [
                {
                    "id": f"{collections[0]}-{year}",
                    "collection": collections[0],
                    "properties": {"datetime": f"{year}-06-01T10:00:00Z"},
                }
            ]
        )


def _source(fill: str | None) -> tuple[Sentinel2Source, _Client]:
    source = Sentinel2Source(settings=Settings(s2_fill_collection=fill), cache=object())
    client = _Client()
    source._client = client  # the lazy STAC client, replaced
    return source, client


def test_without_a_fill_collection_only_collection_1_is_searched():
    source, client = _source(None)
    source.search_items(
        PointQuery(lat=48.2, lon=16.7, start=date(2021, 1, 1), end=date(2023, 12, 31))
    )
    assert [c for c, _ in client.calls] == ["sentinel-2-c1-l2a"]


def test_the_fill_collection_is_searched_for_its_years_only():
    source, client = _source("sentinel-2-l2a")
    items = source.search_items(
        PointQuery(lat=48.2, lon=16.7, start=date(2021, 3, 1), end=date(2023, 12, 31))
    )
    assert client.calls == [
        ("sentinel-2-c1-l2a", "2021-03-01/2023-12-31"),
        ("sentinel-2-l2a", "2022-01-01/2022-12-31"),
    ]
    assert [i["collection"] for i in items] == ["sentinel-2-c1-l2a", "sentinel-2-l2a"]
    # A range that misses 2022 never touches the fill collection.
    client.calls.clear()
    source.search_items(
        PointQuery(lat=48.2, lon=16.7, start=date(2023, 1, 1), end=date(2023, 6, 1))
    )
    assert [c for c, _ in client.calls] == ["sentinel-2-c1-l2a"]


@pytest.mark.parametrize(
    ("collection", "properties", "offset"),
    [
        ("sentinel-2-c1-l2a", {}, -1000.0),
        ("sentinel-2-l2a", {"earthsearch:boa_offset_applied": True}, 0.0),
        ("sentinel-2-l2a", {"s2:processing_baseline": "04.00"}, -1000.0),
        ("sentinel-2-l2a", {"s2:processing_baseline": "03.01"}, 0.0),
    ],
)
def test_each_item_gets_its_own_offset(collection, properties, offset):
    source, _ = _source("sentinel-2-l2a")
    item = {"collection": collection, "properties": properties}
    assert source.offset_for(item) == offset
    assert source._to_reflectance(2000.0, source.offset_for(item)) == pytest.approx(
        (2000.0 + offset) / 10000.0
    )
