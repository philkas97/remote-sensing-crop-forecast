"""Content-addressed on-disk cache for external responses.

Not an optimisation. Every source in this project talks to a free public API with
undocumented rate limits, and building training sets means replaying the same point
queries many times. An uncached run will get the project blocked.

The key is a hash of (namespace, sorted request parameters), so the cache is
independent of dict ordering and of how a caller happened to spell the URL.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from remote_sensing_crop_forecast.config import Settings
from remote_sensing_crop_forecast.config import settings as default_settings


class JsonCache:
    """A flat, sharded directory of JSON payloads keyed by request hash."""

    def __init__(
        self, settings: Settings | None = None, clock: Callable[[], float] = time.time
    ) -> None:
        self._settings = settings or default_settings
        self._root = Path(self._settings.cache_dir)
        self._clock = clock

    @property
    def enabled(self) -> bool:
        return self._settings.cache_enabled

    def key(self, namespace: str, params: dict[str, Any]) -> str:
        payload = json.dumps({"ns": namespace, "params": params}, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()

    def _path(self, namespace: str, key: str) -> Path:
        # Shard by the first two hex chars; a flat directory of a million point
        # queries is painful on every filesystem we care about.
        return self._root / namespace / key[:2] / f"{key}.json"

    def get(self, namespace: str, params: dict[str, Any]) -> Any | None:
        if not self.enabled:
            return None
        path = self._path(namespace, self.key(namespace, params))
        if not path.exists():
            return None
        ttl_seconds = self._settings.cache_ttl_days * 86400
        if ttl_seconds > 0 and (time.time() - path.stat().st_mtime) > ttl_seconds:
            return None
        try:
            with path.open() as fh:
                return json.load(fh)
        except (OSError, json.JSONDecodeError):
            # A truncated entry (interrupted write, full disk) must not be fatal —
            # treat it as a miss and let the caller refetch over it.
            return None

    def set(self, namespace: str, params: dict[str, Any], value: Any) -> None:
        if not self.enabled:
            return
        path = self._path(namespace, self.key(namespace, params))
        path.parent.mkdir(parents=True, exist_ok=True)

        # A unique temp name per writer, not a fixed `<key>.json.tmp`. Two writers
        # racing on one key is normal here — source fetches are threaded, and a
        # backtest can easily run while a cache-warming job is still going — and with
        # a shared temp name the first rename removes the file the second is about to
        # rename, so the loser dies with FileNotFoundError. Observed in practice.
        handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f"{path.stem}.", suffix=".tmp")
        try:
            with os.fdopen(handle, "w") as fh:
                json.dump(value, fh, default=str)
            # Atomic within a filesystem, so a crash never leaves a half-written
            # entry, and a racing writer simply overwrites with identical content.
            os.replace(temporary, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(temporary)
            raise

    # -- results over a date range ---------------------------------------------------

    def get_range(self, namespace: str, params: dict[str, Any], end: date) -> Any | None:
        """A result over a date range ending on `end`, while it is still current.

        A range is *settled* when it ended `cache_settle_days` before the result was
        fetched: nothing more arrives for it, and the entry is served like any other
        (`cache_ttl_days`). A range still open then (it ends today, last week or in
        the future) is missing whatever arrived since, so its result is served for
        `cache_open_range_hours` and then fetched again.
        """
        entry = self.get(namespace, params)
        if not isinstance(entry, dict) or "fetched_at" not in entry:
            return None
        fetched_at = float(entry["fetched_at"])
        if self._settled(end, fetched_at):
            return entry["value"]
        if self._clock() - fetched_at > self._settings.cache_open_range_hours * 3600:
            return None
        return entry["value"]

    def set_range(self, namespace: str, params: dict[str, Any], end: date, value: Any) -> None:
        """Store `value` for `get_range`, stamped with the moment it was fetched."""
        self.set(
            namespace, params, {"fetched_at": self._clock(), "end": end.isoformat(), "value": value}
        )

    def _settled(self, end: date, fetched_at: float) -> bool:
        fetched_day = datetime.fromtimestamp(fetched_at, tz=UTC).date()
        return end < fetched_day - timedelta(days=self._settings.cache_settle_days)
