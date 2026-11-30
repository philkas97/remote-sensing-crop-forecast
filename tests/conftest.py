"""Shared fixtures.

Unit tests must not touch the network. Tests that intentionally do are marked
`network` and are excluded by `pytest -m "not network"`.
"""

from __future__ import annotations

from datetime import date

import pytest

from remote_sensing_crop_forecast.config import Settings
from remote_sensing_crop_forecast.models import PointQuery

#: A point verified to sit inside an INVEKOS parcel in the Marchfeld, Lower Austria,
#: under a maize/winter-wheat rotation. Used by the live smoke tests.
MARCHFELD_LAT = 48.217875
MARCHFELD_LON = 16.705794


@pytest.fixture
def marchfeld_query() -> PointQuery:
    return PointQuery(
        lat=MARCHFELD_LAT,
        lon=MARCHFELD_LON,
        start=date(2024, 5, 1),
        end=date(2024, 6, 15),
    )


@pytest.fixture
def offline_settings(tmp_path) -> Settings:
    """Settings pointing the cache at a temp dir, so tests never share state."""
    return Settings(cache_dir=tmp_path / "cache", http_retries=1, http_timeout=5.0)
