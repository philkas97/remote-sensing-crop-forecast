"""Shared HTTP plumbing for source modules."""

from __future__ import annotations

from types import TracebackType
from typing import Any, Self

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from remote_sensing_crop_forecast.cache import JsonCache
from remote_sensing_crop_forecast.config import Settings
from remote_sensing_crop_forecast.config import settings as default_settings


class SourceError(RuntimeError):
    """An external source could not answer. Callers record it, they do not crash."""


class SourceNotFound(SourceError):
    """A 404: what was asked for does not exist there (yet), which is not an outage."""


class HttpSource:
    """Base class giving a source a cached, retrying JSON GET.

    Retries cover the failure modes these public APIs actually exhibit: transient
    5xx, 429 rate limiting, and connection resets. 4xx other than 429 are not
    retried — a malformed request will stay malformed.
    """

    #: Cache namespace; must be unique per source.
    namespace: str = "generic"

    def __init__(
        self,
        settings: Settings | None = None,
        client: httpx.Client | None = None,
        cache: JsonCache | None = None,
    ) -> None:
        self.settings = settings or default_settings
        self.cache = cache if cache is not None else JsonCache(self.settings)
        self._owns_client = client is None
        self.client = client or httpx.Client(
            timeout=self.settings.http_timeout,
            headers={"User-Agent": self.settings.user_agent},
            follow_redirects=True,
        )

    def __enter__(self) -> Self:
        # Self, not HttpSource: `with InvekosSource() as s` must keep s typed as the
        # subclass, otherwise every source-specific method looks undefined.
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def get_json(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        *,
        cache_key: dict[str, Any] | None = None,
    ) -> Any:
        """Cached GET returning parsed JSON.

        `cache_key` defaults to the URL plus params; pass it explicitly when the
        request contains a volatile element that should not affect cache identity.
        """
        params = params or {}
        key = cache_key if cache_key is not None else {"url": url, **params}

        cached = self.cache.get(self.namespace, key)
        if cached is not None:
            return cached

        payload = self._fetch_json(url, params)
        self.cache.set(self.namespace, key, payload)
        return payload

    def _fetch_json(self, url: str, params: dict[str, Any]) -> Any:
        @retry(
            reraise=True,
            stop=stop_after_attempt(self.settings.http_retries),
            wait=wait_exponential(multiplier=1, min=1, max=30),
            retry=retry_if_exception_type((httpx.TransportError, _Retryable)),
        )
        def _attempt() -> Any:
            response = self.client.get(url, params=params)
            if response.status_code == 429 or response.status_code >= 500:
                raise _Retryable(f"{response.status_code} from {url}: {response.text[:200]}")
            if response.status_code == 404:
                raise SourceNotFound(f"404 from {url}: {response.text[:200]}")
            if response.status_code >= 400:
                raise SourceError(f"{response.status_code} from {url}: {response.text[:200]}")
            return response.json()

        try:
            return _attempt()
        except _Retryable as exc:
            raise SourceError(str(exc)) from exc
        except httpx.TransportError as exc:
            raise SourceError(f"transport error for {url}: {exc}") from exc


class _Retryable(Exception):
    """Internal marker for a response worth retrying."""
