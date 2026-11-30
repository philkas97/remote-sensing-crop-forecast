"""Cache behaviour. This is load-bearing infrastructure, not an optimisation."""

from __future__ import annotations

import json
import os
import time

from remote_sensing_crop_forecast.cache import JsonCache
from remote_sensing_crop_forecast.config import Settings


def _cache(tmp_path, **overrides) -> JsonCache:
    return JsonCache(Settings(cache_dir=tmp_path / "cache", **overrides))


def test_roundtrip(tmp_path):
    cache = _cache(tmp_path)
    cache.set("ns", {"a": 1}, {"value": 42})
    assert cache.get("ns", {"a": 1}) == {"value": 42}


def test_miss_returns_none(tmp_path):
    assert _cache(tmp_path).get("ns", {"nothing": "here"}) is None


def test_key_is_independent_of_parameter_order(tmp_path):
    """Callers build param dicts in whatever order reads well; that must not matter."""
    cache = _cache(tmp_path)
    cache.set("ns", {"lat": 48.2, "lon": 16.7}, "hit")
    assert cache.get("ns", {"lon": 16.7, "lat": 48.2}) == "hit"


def test_namespaces_do_not_collide(tmp_path):
    cache = _cache(tmp_path)
    cache.set("weather", {"p": 1}, "weather-value")
    cache.set("soil", {"p": 1}, "soil-value")
    assert cache.get("weather", {"p": 1}) == "weather-value"
    assert cache.get("soil", {"p": 1}) == "soil-value"


def test_different_params_do_not_collide(tmp_path):
    cache = _cache(tmp_path)
    cache.set("ns", {"lat": 48.2}, "a")
    cache.set("ns", {"lat": 48.3}, "b")
    assert cache.get("ns", {"lat": 48.2}) == "a"
    assert cache.get("ns", {"lat": 48.3}) == "b"


def test_falsy_values_are_cached_not_treated_as_misses(tmp_path):
    """A source legitimately returns empty results; re-fetching those forever would
    defeat the cache for exactly the points that are cheapest to get wrong."""
    cache = _cache(tmp_path)
    cache.set("ns", {"q": "empty"}, [])
    assert cache.get("ns", {"q": "empty"}) == []


def test_disabled_cache_stores_nothing(tmp_path):
    cache = _cache(tmp_path, cache_enabled=False)
    cache.set("ns", {"a": 1}, "value")
    assert cache.get("ns", {"a": 1}) is None


def test_expired_entry_is_a_miss(tmp_path):
    cache = _cache(tmp_path, cache_ttl_days=1)
    cache.set("ns", {"a": 1}, "stale")
    path = cache._path("ns", cache.key("ns", {"a": 1}))
    two_days_ago = time.time() - 2 * 86400
    os.utime(path, (two_days_ago, two_days_ago))
    assert cache.get("ns", {"a": 1}) is None


def test_zero_ttl_never_expires(tmp_path):
    cache = _cache(tmp_path, cache_ttl_days=0)
    cache.set("ns", {"a": 1}, "immortal")
    path = cache._path("ns", cache.key("ns", {"a": 1}))
    long_ago = time.time() - 10_000 * 86400
    os.utime(path, (long_ago, long_ago))
    assert cache.get("ns", {"a": 1}) == "immortal"


def test_corrupt_entry_is_a_miss_not_a_crash(tmp_path):
    """An interrupted write must degrade to a refetch, never take down a backfill."""
    cache = _cache(tmp_path)
    cache.set("ns", {"a": 1}, "good")
    path = cache._path("ns", cache.key("ns", {"a": 1}))
    path.write_text("{ this is not json")
    assert cache.get("ns", {"a": 1}) is None


def test_writes_are_atomic_leaving_no_temp_files(tmp_path):
    cache = _cache(tmp_path)
    cache.set("ns", {"a": 1}, {"v": 1})
    leftovers = list((tmp_path / "cache").rglob("*.tmp"))
    assert leftovers == []


def test_concurrent_writers_on_one_key_do_not_race(tmp_path):
    """Regression: a fixed `<key>.json.tmp` made concurrent writers fail.

    Source fetches are threaded and a backtest can run while a cache-warming job is
    still going, so two writers on one key is ordinary. With a shared temp name the
    first rename removed the file the second was about to rename, and the loser died
    with FileNotFoundError — observed during a real backfill.
    """
    from concurrent.futures import ThreadPoolExecutor

    cache = _cache(tmp_path)
    params = {"same": "key"}

    def write(i: int) -> None:
        cache.set("ns", params, {"writer": i})

    with ThreadPoolExecutor(max_workers=16) as pool:
        errors = [f for f in [pool.submit(write, i) for i in range(64)] if f.exception()]

    assert not errors, f"{len(errors)} writers failed: {errors[0].exception()}"
    # Whoever won, the entry must be complete and readable — never truncated.
    assert "writer" in cache.get("ns", params)
    assert list((tmp_path / "cache").rglob("*.tmp")) == []


def test_a_reader_never_sees_a_partial_entry(tmp_path):
    """Readers and writers overlap constantly; a reader must get either the old
    value or the new one, never half a file."""
    from concurrent.futures import ThreadPoolExecutor

    cache = _cache(tmp_path)
    params = {"key": "contended"}
    payload = {"big": ["x" * 500] * 200}
    cache.set("ns", params, payload)

    def write(_: int) -> None:
        cache.set("ns", params, payload)

    def read(_: int) -> object:
        return cache.get("ns", params)

    with ThreadPoolExecutor(max_workers=16) as pool:
        writers = [pool.submit(write, i) for i in range(32)]
        readers = [pool.submit(read, i) for i in range(32)]
        for future in writers:
            assert future.exception() is None
        for future in readers:
            value = future.result()
            # None is a legitimate miss; anything else must be the whole payload.
            assert value is None or value == payload


def test_entries_are_sharded_to_keep_directories_small(tmp_path):
    cache = _cache(tmp_path)
    for i in range(50):
        cache.set("ns", {"i": i}, i)
    files = list((tmp_path / "cache" / "ns").rglob("*.json"))
    assert len(files) == 50
    # Each entry sits one directory deeper than the namespace, not directly in it.
    assert all(f.parent.parent.name == "ns" for f in files)


def test_stored_payload_is_readable_json(tmp_path):
    """Cache files are debugging artefacts; a human must be able to read them."""
    cache = _cache(tmp_path)
    cache.set("ns", {"a": 1}, {"nested": {"value": [1, 2, 3]}})
    path = cache._path("ns", cache.key("ns", {"a": 1}))
    assert json.loads(path.read_text()) == {"nested": {"value": [1, 2, 3]}}
