"""eBOD class-code legends.

The point of these tables is to stop a class code being read as a measurement, so the
tests are mostly about that distinction holding.
"""

from __future__ import annotations

import pytest

from remote_sensing_crop_forecast.ebod_legends import EBOD_LEGENDS, ORDERED_SCALES, describe


def test_ackerwert_five_is_the_top_class_not_five_percent():
    """The mistake this module exists to prevent.

    A Marchfeld chernozem returns `ackerwert = 5`. Read as a score out of a hundred
    that is nearly worthless land; read correctly it is the best class there is.
    """
    assert describe("ackerwert", 5) == "hochwertig"
    assert describe("ackerwert", 1) == "geringwertig"


def test_every_ordered_scale_has_the_class_count_it_claims():
    for field, count in ORDERED_SCALES.items():
        codes = [code for code in EBOD_LEGENDS[field] if 1 <= code <= count]
        assert len(codes) == count, f"{field} should have {count} ordered classes"


def test_ordered_scales_run_from_low_to_high():
    """Code order must match class order, or a colour ramp over it would be wrong."""
    for field in ("ackerwert", "gruenlandwert"):
        assert EBOD_LEGENDS[field][1] == "geringwertig"
        assert EBOD_LEGENDS[field][5] == "hochwertig"


def test_capacity_classes_carry_their_physical_range():
    """These two are ordinal but the labels name real millimetre bands, which is what
    makes them usable as more than a rank."""
    assert "mm" in EBOD_LEGENDS["nutzbare_feldkapazitaet"][3]
    assert "mm" in EBOD_LEGENDS["nitratrueckhalt"][3]


def test_unknown_code_returns_none_rather_than_the_number():
    """Showing the bare code where a label belongs invites exactly the misreading the
    module is here to prevent."""
    assert describe("ackerwert", 99) is None
    assert describe("nonexistent_field", 1) is None
    assert describe("ackerwert", None) is None


def test_float_codes_are_accepted():
    """The vector tiles deliver numbers as floats."""
    assert describe("ackerwert", 5.0) == "hochwertig"


@pytest.mark.parametrize("field", sorted(EBOD_LEGENDS))
def test_every_legend_is_non_empty_and_labelled(field: str):
    legend = EBOD_LEGENDS[field]
    assert legend, f"{field} has no classes"
    assert all(isinstance(code, int) for code in legend)
    assert all(isinstance(label, str) and label.strip() for label in legend.values())


@pytest.mark.network
def test_legends_still_match_what_bfw_publishes():
    """Guards against the tables silently going stale if BFW restyles the map."""
    import json
    import urllib.request

    with urllib.request.urlopen(
        "https://bodenkarte.at/styles/ackerwert.json", timeout=30
    ) as response:
        style = json.load(response)

    published = {
        rule[2]: layer["id"]
        for layer in style.get("layers", [])
        if isinstance(rule := layer.get("filter"), list)
        and len(rule) == 3
        and rule[0] == "=="
        and isinstance(rule[2], int)
    }
    assert published == EBOD_LEGENDS["ackerwert"]
