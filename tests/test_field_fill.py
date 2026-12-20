"""The 2022 fill collection in whole-field reads, as in point reads (ticket P1b).

Collection 1 has no summer 2022. The point series fill it from `sentinel-2-l2a`
(`--fill-2022`); a field read must do the same, or 2022 drops out of the pixel data as
a fit season. Offline: the STAC client is a stub, the window reads are stubbed.
"""

from __future__ import annotations

import time
from datetime import date, timedelta

import numpy as np
import pytest

from remote_sensing_crop_forecast.cache import JsonCache
from remote_sensing_crop_forecast.config import Settings
from remote_sensing_crop_forecast.field import FieldExtractor
from remote_sensing_crop_forecast.sources.sentinel2 import TransientReadError

C1 = "sentinel-2-c1-l2a"
FILL = "sentinel-2-l2a"
BOUNDS = (16.70, 48.20, 16.701, 48.201)


def _item(collection: str, day: str, **props) -> dict:
    return {
        "id": f"{collection}-{day}",
        "collection": collection,
        "properties": {
            "datetime": f"{day}T10:00:00Z",
            "eo:cloud_cover": 10.0,
            "s2:product_uri": f"S2A_MSIL2A_{day.replace('-', '')}T100000_N0500_R122_T33UXP_x",
            "view:sun_elevation": 60.0,
            "view:sun_azimuth": 150.0,
            **props,
        },
        "assets": {},
    }


class _Search:
    def __init__(self, items):
        self._items = items

    def items(self):
        return [type("I", (), {"to_dict": lambda self, p=p: p})() for p in self._items]


class _Client:
    def __init__(self, by_collection):
        self.by_collection = by_collection
        self.calls = []

    def search(self, collections, datetime, **kwargs):
        self.calls.append((collections[0], datetime))
        start, end = datetime.split("/")
        return _Search(
            [
                i
                for i in self.by_collection.get(collections[0], [])
                if start <= i["properties"]["datetime"][:10] <= end
            ]
        )


def _extractor(fill: str | None, by_collection) -> tuple[FieldExtractor, _Client]:
    settings = Settings(s2_fill_collection=fill, cache_enabled=False)
    extractor = FieldExtractor(settings, cache=JsonCache(settings))
    client = _Client(by_collection)
    extractor.sentinel2._client = client
    return extractor, client


SCENES = {
    C1: [
        _item(C1, "2021-06-01", **{"view:incidence_angle": 5.0, "view:azimuth": 100.0}),
        _item(C1, "2023-06-01", **{"view:incidence_angle": 7.0, "view:azimuth": 100.0}),
    ],
    FILL: [_item(FILL, "2022-06-01"), _item(FILL, "2021-06-01")],
}


def test_without_a_fill_collection_a_field_read_searches_collection_1_only():
    extractor, client = _extractor(None, SCENES)
    items = extractor._search(BOUNDS, date(2021, 1, 1), date(2023, 12, 31), None)
    assert {c for c, _ in client.calls} == {C1}
    assert [i["collection"] for i in items] == [C1, C1]


def test_the_fill_collection_supplies_its_years_with_borrowed_view_angles():
    extractor, client = _extractor(FILL, SCENES)
    items = extractor._search(BOUNDS, date(2021, 1, 1), date(2023, 12, 31), None)
    assert (FILL, "2022-01-01/2022-12-31") in client.calls
    assert [(i["collection"], i["properties"]["datetime"][:4]) for i in items] == [
        (C1, "2021"),
        (FILL, "2022"),
        (C1, "2023"),
    ]
    filled = items[1]["properties"]
    assert filled["view:incidence_angle"] == pytest.approx(6.0)


def test_a_fill_scene_takes_its_own_offset():
    """Collection 1 needs the -1000 DN offset; a fill item that says its offset is
    already applied must not get it twice."""
    extractor, _ = _extractor(FILL, SCENES)
    reads = {"scl": 4.0, "B04": 1500.0, "B08": 4000.0}

    def read_window(href, bounds, shape, cache_id=None, on_lost=None):
        return np.full(shape, reads[href])

    extractor.sentinel2.read_window = read_window
    assets = {"scl": {"href": "scl"}, "red": {"href": "B04"}, "nir": {"href": "B08"}}

    def ndvi(item):
        item = {**item, "assets": assets}
        out = extractor._compute_scene_metrics(item, BOUNDS, (2, 2), ["ndvi"])
        return float(out["ndvi"][0, 0])

    c1 = SCENES[C1][0]
    fill = _item(FILL, "2022-06-01", **{"earthsearch:boa_offset_applied": True})
    assert ndvi(c1) == pytest.approx((0.3 - 0.05) / (0.3 + 0.05))
    assert ndvi(fill) == pytest.approx((0.4 - 0.15) / (0.4 + 0.15))


def test_a_field_read_reports_each_scene_as_it_is_read():
    # A multi-year read takes minutes cold; the forecast map streams this to the client.
    extractor, _ = _extractor(None, SCENES)
    extractor._scene_metrics = lambda item, bounds, shape, wanted: None
    seen: list[tuple[int, int]] = []
    box = {
        "type": "Polygon",
        "coordinates": [[[16.70, 48.20], [16.701, 48.20], [16.701, 48.201], [16.70, 48.201]]],
    }

    extractor.extract(
        box,
        date(2021, 1, 1),
        date(2023, 12, 31),
        cell_size_m=10.0,
        metrics=["lai"],
        progress=lambda done, total: seen.append((done, total)),
    )

    assert sorted(seen) == [(1, 2), (2, 2)]


def test_a_field_read_counts_the_reads_the_network_lost():
    # The forecast map does not keep a map made on such a grid.
    scenes = [{**item, "assets": {"scl": {"href": "scl"}}} for item in SCENES[C1]]
    extractor, _ = _extractor(None, {C1: scenes})
    network_down = [True]

    def read(href, bounds, shape):
        if network_down[0]:
            raise TransientReadError("timed out")
        return None  # the window holds no data: nothing was lost

    extractor.sentinel2._read_window_uncached = read
    box = {
        "type": "Polygon",
        "coordinates": [[[16.70, 48.20], [16.701, 48.20], [16.701, 48.201], [16.70, 48.201]]],
    }
    span = (date(2021, 1, 1), date(2023, 12, 31))

    assert extractor.extract(box, *span, cell_size_m=10.0, metrics=["lai"]).lost_reads == 2
    network_down[0] = False
    assert extractor.extract(box, *span, cell_size_m=10.0, metrics=["lai"]).lost_reads == 0


def test_a_field_read_leaves_its_remaining_scenes_when_progress_raises():
    """How the forecast map stops once its client has hung up."""
    scenes = [_item(C1, (date(2021, 1, 1) + timedelta(days=day)).isoformat()) for day in range(200)]
    extractor, _ = _extractor(None, {C1: scenes})
    read: list[str] = []

    def slow(item, bounds, shape, wanted):
        read.append(item["id"])
        time.sleep(0.01)

    extractor._scene_metrics = slow
    box = {
        "type": "Polygon",
        "coordinates": [[[16.70, 48.20], [16.701, 48.20], [16.701, 48.201], [16.70, 48.201]]],
    }

    def hung_up(done: int, total: int) -> None:
        raise RuntimeError("gone")

    with pytest.raises(RuntimeError, match="gone"):
        extractor.extract(
            box, date(2021, 1, 1), date(2021, 12, 31), cell_size_m=10.0, progress=hung_up
        )

    assert 0 < len(read) < 50
