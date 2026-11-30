"""Parsing Eurostat `apro_cpshr` into regional yields.

Offline: the payload below is the real response's shape, trimmed to three crops and
two years. What it has to preserve is the two traps documented in
docs/research/yield-target.md and verified live on 2026-09-04 — the empty
`YLD_HUMD_EU_T_HA` cell for Austria, and JSON-stat's sparse flat-index `value` map.
"""

from __future__ import annotations

import pytest

from remote_sensing_crop_forecast.sources.base import SourceError
from remote_sensing_crop_forecast.sources.yield_stats import (
    CROP_GROUP_TO_EUROSTAT,
    EurostatYieldSource,
)

CROPS = ["C1111", "C1500", "C2000"]
STRUCPRO = ["AR_THS_HA", "HPRD_HUMD_EU_THS_T", "YLD_HUMD_EU_T_HA"]
YEARS = ["2022", "2023"]


def _flat(crop: int, struc: int, year: int) -> int:
    """Row-major over freq(1) x crops(3) x strucpro(3) x geo(1) x time(2)."""
    return ((((0 * len(CROPS) + crop) * len(STRUCPRO) + struc) * 1) + 0) * len(YEARS) + year


def _payload(values: dict[int, float]) -> dict:
    return {
        "class": "dataset",
        "id": ["freq", "crops", "strucpro", "geo", "time"],
        "size": [1, len(CROPS), len(STRUCPRO), 1, len(YEARS)],
        "dimension": {
            "freq": {"category": {"index": {"A": 0}}},
            "crops": {"category": {"index": {c: i for i, c in enumerate(CROPS)}}},
            "strucpro": {"category": {"index": {s: i for i, s in enumerate(STRUCPRO)}}},
            "geo": {"category": {"index": {"AT12": 0}}},
            "time": {"category": {"index": {y: i for i, y in enumerate(YEARS)}}},
        },
        # Keys as strings, the way the API serialises them.
        "value": {str(k): v for k, v in values.items()},
    }


#: Winter wheat in both years, grain maize in 2023 only, pulses never — the sparsity
#: the real response has.
FULL = _payload(
    {
        _flat(0, 0, 0): 150.0,  # C1111 area 2022
        _flat(0, 1, 0): 800.0,  # C1111 harvest 2022
        _flat(0, 0, 1): 153.92,  # C1111 area 2023
        _flat(0, 1, 1): 937.74,  # C1111 harvest 2023
        _flat(1, 0, 1): 75.13,  # C1500 area 2023
        _flat(1, 1, 1): 631.3,  # C1500 harvest 2023
    }
)


class _StubSource(EurostatYieldSource):
    """Bypasses HTTP; `_parse` is what these tests are about."""

    def __init__(self, payload: dict) -> None:
        super().__init__()
        self._payload = payload

    def get_json(self, url, params=None, *, cache_key=None):  # type: ignore[override]
        return self._payload


@pytest.fixture
def rows():
    with _StubSource(FULL) as source:
        return source.fetch("AT12", [2022, 2023])


def test_yield_is_divided_out_because_the_published_cell_is_empty(rows):
    wheat_2023 = next(r for r in rows if r.eurostat_crop == "C1111" and r.year == 2023)
    # 937.74 / 153.92 — the figure docs/research/yield-target.md records for AT12.
    assert wheat_2023.yield_t_ha == pytest.approx(6.09, abs=0.01)


def test_the_published_yield_cell_is_never_read(rows):
    # It is absent from `value` entirely in FULL, and the parse still produced rows.
    # Reading it instead of dividing would have yielded nothing at all.
    assert len(rows) == 3


def test_only_reported_cells_become_rows(rows):
    present = {(r.eurostat_crop, r.year) for r in rows}
    assert present == {("C1111", 2022), ("C1111", 2023), ("C1500", 2023)}
    # C2000 is in the catalogue but unreported for this region — never a zero row.
    assert all(r.eurostat_crop != "C2000" for r in rows)


def test_a_missing_area_is_skipped_rather_than_divided_by():
    # Harvest present, area absent: the guard must drop it, not produce an infinity
    # that would poison the mean of whatever region-year cell it lands in.
    payload = _payload({_flat(0, 1, 0): 800.0})
    with _StubSource(payload) as source:
        assert source.fetch("AT12", [2022]) == []


def test_rows_carry_our_crop_group_for_joining_back_to_points(rows):
    wheat = next(r for r in rows if r.eurostat_crop == "C1111")
    assert wheat.crop_group == "winter_cereal"
    assert CROP_GROUP_TO_EUROSTAT["winter_cereal"] == "C1111"


def test_crops_can_be_narrowed_by_the_caller():
    with _StubSource(FULL) as source:
        rows = source.fetch("AT12", [2022, 2023], crops=["C1500"])
    assert [r.eurostat_crop for r in rows] == ["C1500"]


def test_a_payload_of_the_wrong_shape_raises_rather_than_returning_nothing():
    # Silently empty is the dangerous failure here: it looks like "no yield data for
    # this region" and would be read as a finding rather than as a broken request.
    with _StubSource({"not": "jsonstat"}) as source, pytest.raises(SourceError):
        source.fetch("AT12", [2023])
