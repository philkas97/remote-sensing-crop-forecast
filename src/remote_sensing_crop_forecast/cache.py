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
from pathlib import Path
from typing import Any

from remote_sensing_crop_forecast.config import Settings
from remote_sensing_crop_forecast.config import settings as default_settings


class JsonCache:
    """A flat, sharded directory of JSON payloads keyed by request hash."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or default_settings
        self._root = Path(self._settings.cache_dir)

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
