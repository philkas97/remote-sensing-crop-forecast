"""A network failure is retried and never cached as "no pixel"."""

from __future__ import annotations

from pathlib import Path

import pytest
from rasterio.errors import RasterioIOError

from remote_sensing_crop_forecast.cache import JsonCache
from remote_sensing_crop_forecast.config import Settings
from remote_sensing_crop_forecast.sources import sentinel2
from remote_sensing_crop_forecast.sources.sentinel2 import Sentinel2Source


@pytest.fixture
def source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Sentinel2Source:
    monkeypatch.setattr(sentinel2, "READ_BACKOFF_S", 0.0)
    settings = Settings(cache_dir=tmp_path)
    return Sentinel2Source(settings=settings, cache=JsonCache(settings))


def test_a_failed_read_is_not_cached_and_succeeds_next_time(source, monkeypatch):
    calls = {"n": 0}

    def failing(href, lon, lat):
        calls["n"] += 1
        raise RasterioIOError("HTTP response code: 0")

    monkeypatch.setattr(source, "_read_pixel_once", failing)
    assert source._read_pixel("h", 15.0, 48.0, cache_id="item/B04") is None
    assert calls["n"] == sentinel2.READ_ATTEMPTS

    monkeypatch.setattr(source, "_read_pixel_once", lambda href, lon, lat: 1234.0)
    assert source._read_pixel("h", 15.0, 48.0, cache_id="item/B04") == 1234.0


def test_a_flaky_read_recovers_within_its_attempts(source, monkeypatch):
    answers = iter([OSError("reset"), 42.0])

    def flaky(href, lon, lat):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(source, "_read_pixel_once", flaky)
    assert source._read_pixel("h", 15.0, 48.0, cache_id="item/B08") == 42.0


def test_a_pixel_without_data_is_still_cached(source, monkeypatch):
    monkeypatch.setattr(source, "_read_pixel_once", lambda href, lon, lat: None)
    assert source._read_pixel("h", 15.0, 48.0, cache_id="item/SCL") is None

    def must_not_read(href, lon, lat):
        raise AssertionError("served from the cache")

    monkeypatch.setattr(source, "_read_pixel_once", must_not_read)
    assert source._read_pixel("h", 15.0, 48.0, cache_id="item/SCL") is None


def test_a_window_read_lost_to_the_network_is_told_from_one_without_data(source, monkeypatch):
    """Both return None; only the first is worth asking for again (P8b's map cache)."""
    lost = []
    bounds = (16.7, 48.2, 16.71, 48.21)

    def fails(*_):
        raise sentinel2.TransientReadError("timeout")

    monkeypatch.setattr(source, "_read_window_uncached", fails)
    assert source.read_window("a", bounds, (2, 2), "s/a", on_lost=lambda: lost.append("a")) is None
    monkeypatch.setattr(source, "_read_window_uncached", lambda *_: None)
    assert source.read_window("b", bounds, (2, 2), "s/b", on_lost=lambda: lost.append("b")) is None
    assert lost == ["a"]
