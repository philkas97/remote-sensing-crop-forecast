"""The European mirror of Collection 1 (ticket P1c).

Collection 1 is served from us-west-2, which delivers ~12 kB/s per connection to
Austria; the Planetary Computer serves the same ESA products from West Europe at
~2 MB/s. Where its product is *the same product* (identical `s2:product_uri`, which
carries the processing baseline and generation time), its pixels are bit-identical
and it is read instead. Anything else stays on Collection 1. Offline: stubs only.
"""

from __future__ import annotations

from datetime import date
from urllib.error import URLError

import numpy as np
import pytest

from remote_sensing_crop_forecast.config import Settings
from remote_sensing_crop_forecast.field import FieldExtractor
from remote_sensing_crop_forecast.sources.mirror import PlanetaryMirror

BOUNDS = (16.70, 48.20, 16.701, 48.201)
SAME = "S2B_MSIL2A_20240824T094549_N0511_R079_T33UWP_20240824T122316.SAFE"
REPROCESSED = "S2B_MSIL2A_20240120T100239_N0510_R122_T33UWP_20240120T113505.SAFE"


def _c1(product: str, day: str) -> dict:
    return {
        "id": f"c1-{day}",
        "collection": "sentinel-2-c1-l2a",
        "properties": {"datetime": f"{day}T10:00:00Z", "s2:product_uri": product},
        "assets": {
            "scl": {"href": f"aws/{day}/SCL.tif"},
            "red": {"href": f"aws/{day}/B04.tif"},
            "nir": {"href": f"aws/{day}/B08.tif"},
        },
    }


def _pc(product: str, day: str) -> dict:
    return {
        "id": product.removesuffix(".SAFE"),
        "properties": {"datetime": f"{day}T10:00:00Z", "s2:product_uri": product},
        "assets": {b: {"href": f"pc/{day}/{b}.tif"} for b in ("SCL", "B04", "B08")},
    }


class _Token:
    def __init__(self):
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return f"tok{self.calls}", 1000.0 + 3600.0 * self.calls


def _mirror(pc_items, clock=lambda: 0.0, fail=False):
    def search(bounds, start, end):
        if fail:
            raise OSError("mirror down")
        return pc_items

    token = _Token()
    return PlanetaryMirror(search=search, token=token, clock=clock), token


def test_only_the_identical_product_is_mirrored():
    c1 = [_c1(SAME, "2024-08-24"), _c1(REPROCESSED, "2024-01-20")]
    # The mirror holds the 01-20 scene too, but generated at another time.
    pc = [
        _pc(SAME, "2024-08-24"),
        _pc(REPROCESSED.replace("113505", "132320"), "2024-01-20"),
    ]
    mirror, _ = _mirror(pc)
    hrefs = mirror.match(c1, BOUNDS, date(2024, 1, 1), date(2024, 12, 31))
    assert hrefs == {
        "c1-2024-08-24": {
            "scl": "pc/2024-08-24/SCL.tif",
            "B04": "pc/2024-08-24/B04.tif",
            "B08": "pc/2024-08-24/B08.tif",
        }
    }


def test_a_mirror_that_cannot_be_searched_mirrors_nothing():
    mirror, _ = _mirror([], fail=True)
    assert (
        mirror.match([_c1(SAME, "2024-08-24")], BOUNDS, date(2024, 1, 1), date(2024, 12, 31)) == {}
    )


def test_the_token_is_reused_until_shortly_before_it_expires():
    now = [0.0]
    mirror, token = _mirror([], clock=lambda: now[0])
    assert mirror.sign("pc/x.tif") == "pc/x.tif?tok1"
    now[0] = 3000.0  # token 1 expires at 4600; more than five minutes left
    assert mirror.sign("pc/y.tif") == "pc/y.tif?tok1"
    now[0] = 4400.0  # under five minutes left
    assert mirror.sign("pc/z.tif") == "pc/z.tif?tok2"
    assert token.calls == 2


def test_a_field_read_takes_mirrored_scenes_from_the_mirror_under_the_same_cache_key():
    mirror, _ = _mirror([_pc(SAME, "2024-08-24")])
    extractor = FieldExtractor(Settings(), cache=object(), mirror=mirror)
    reads = []

    def read_window(href, bounds, shape, cache_id=None, on_lost=None):
        reads.append((href.split("?")[0], cache_id))
        return np.full(shape, 4.0 if "SCL" in href else 2000.0)

    extractor.sentinel2.read_window = read_window
    items = [_c1(SAME, "2024-08-24"), _c1(REPROCESSED, "2024-01-20")]
    extractor._attach_mirror(items, mirror.search(BOUNDS, date(2024, 1, 1), date(2024, 12, 31)))
    for item in items:
        extractor._compute_scene_metrics(item, BOUNDS, (2, 2), ["ndvi"])
    assert ("pc/2024-08-24/SCL.tif", "c1-2024-08-24/scl") in reads
    assert ("pc/2024-08-24/B04.tif", "c1-2024-08-24/B04") in reads
    assert ("aws/2024-01-20/B04.tif", "c1-2024-01-20/B04") in reads
    assert not any(h.startswith("aws/2024-08-24") for h, _ in reads)


def test_a_failed_mirror_read_falls_back_to_collection_1():
    mirror, _ = _mirror([_pc(SAME, "2024-08-24")])
    extractor = FieldExtractor(Settings(), cache=object(), mirror=mirror)
    reads = []

    def read_window(href, bounds, shape, cache_id=None, on_lost=None):
        reads.append(href.split("?")[0])
        if href.startswith("pc/") and "B04" in href:
            return None
        return np.full(shape, 4.0 if "SCL" in href.upper() else 2000.0)

    extractor.sentinel2.read_window = read_window
    item = _c1(SAME, "2024-08-24")
    extractor._attach_mirror([item], mirror.search(BOUNDS, date(2024, 1, 1), date(2024, 12, 31)))
    out = extractor._compute_scene_metrics(item, BOUNDS, (2, 2), ["ndvi"])
    assert "aws/2024-08-24/B04.tif" in reads
    assert out is not None and np.isfinite(out["ndvi"]).all()


@pytest.mark.network
def test_the_mirror_returns_the_same_bits_for_the_same_product():
    """2025-07-15, tile 33UWP: the same product on both hosts, read over one window."""
    from remote_sensing_crop_forecast.sources.sentinel2 import (
        Sentinel2Source,
        TransientReadError,
    )

    bounds = (15.8790, 48.2060, 15.8840, 48.2090)
    day = date(2025, 7, 15)
    extractor = FieldExtractor(mirror=PlanetaryMirror())
    items = [
        i
        for i in extractor._search(bounds, day, day, None)
        if "T33UWP" in i["properties"]["s2:product_uri"]
    ]
    assert items and "rscf:mirror" in items[0]
    item = items[0]
    source = Sentinel2Source()
    try:
        aws = source._read_window_uncached(item["assets"]["green"]["href"], bounds, (34, 38))
    except TransientReadError:
        pytest.skip("us-west-2 too slow to deliver the tile: the reason the mirror exists")
    pc = source._read_window_uncached(
        extractor.mirror.sign(item["rscf:mirror"]["B03"]), bounds, (34, 38)
    )
    assert aws is not None and pc is not None
    np.testing.assert_array_equal(aws, pc)


def test_a_slow_host_gets_a_longer_total_read_timeout_but_keeps_the_stall_guard():
    """A whole 1024 x 1024 tile at ~12 kB/s takes two minutes; at the point path's
    30 s it is cut off, retried and lost. The stall guard stays as it is."""
    from remote_sensing_crop_forecast.sources.sentinel2 import _GDAL_ENV, Sentinel2Source

    slow = Sentinel2Source(settings=Settings(s2_read_timeout_s=300), cache=object())
    assert slow.gdal_env["GDAL_HTTP_TIMEOUT"] == "300"
    assert slow.gdal_env["GDAL_HTTP_LOW_SPEED_TIME"] == _GDAL_ENV["GDAL_HTTP_LOW_SPEED_TIME"]
    assert Sentinel2Source(cache=object()).gdal_env["GDAL_HTTP_TIMEOUT"] == "30"


@pytest.mark.parametrize(
    "outage",
    [TimeoutError("The read operation timed out"), URLError(TimeoutError("timed out"))],
    ids=["timeout", "url-error"],
)
def test_a_mirror_url_that_cannot_be_signed_falls_back_to_collection_1(outage):
    # P9c: the SAS token endpoint timed out at scene 277 of 397 and ended a map with a 500.
    def token():
        raise outage

    mirror = PlanetaryMirror(search=lambda *_: [_pc(SAME, "2024-08-24")], token=token)
    extractor = FieldExtractor(Settings(), cache=object(), mirror=mirror)
    reads = []

    def read_window(href, bounds, shape, cache_id=None, on_lost=None):
        reads.append(href)
        return np.full(shape, 4.0 if "SCL" in href.upper() else 2000.0)

    extractor.sentinel2.read_window = read_window
    item = _c1(SAME, "2024-08-24")
    extractor._attach_mirror([item], mirror.search(BOUNDS, date(2024, 1, 1), date(2024, 12, 31)))
    out = extractor._compute_scene_metrics(item, BOUNDS, (2, 2), ["ndvi"])
    assert sorted(reads) == [
        "aws/2024-08-24/B04.tif",
        "aws/2024-08-24/B08.tif",
        "aws/2024-08-24/SCL.tif",
    ]
    assert out is not None and np.isfinite(out["ndvi"]).all()


def test_a_token_that_could_not_be_fetched_is_not_asked_for_again_for_a_minute():
    # Otherwise every band of every scene left waits out the token timeout again.
    now = [0.0]
    calls = []

    def token():
        calls.append(now[0])
        if len(calls) == 1:
            raise TimeoutError("timed out")
        return "tok", 10_000.0

    mirror = PlanetaryMirror(search=lambda *_: [], token=token, clock=lambda: now[0])
    with pytest.raises(TimeoutError):
        mirror.sign("pc/a.tif")
    now[0] = 59.0
    with pytest.raises(OSError):
        mirror.sign("pc/b.tif")
    assert calls == [0.0]
    now[0] = 61.0
    assert mirror.sign("pc/c.tif") == "pc/c.tif?tok"
    assert calls == [0.0, 61.0]
