"""Vegetation indices.

Pure functions over a band -> surface-reflectance mapping. No I/O, no state, no
provider vocabulary: keys are Sentinel-2 band ids ("B04", "B08", ...).

Index choice matters for this project. NDVI saturates once LAI exceeds roughly 3,
which is exactly the mid-season plateau whose dynamics we want to forecast. NDRE and
CIre (red-edge based) keep responding there, and NDMI tracks canopy water, so a
growth model should see all three rather than NDVI alone.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

Bands = Mapping[str, float]


def _ratio(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def _norm_diff(bands: Bands, a: str, b: str) -> float | None:
    """Normalised difference (a - b) / (a + b)."""
    if a not in bands or b not in bands:
        return None
    return _ratio(bands[a] - bands[b], bands[a] + bands[b])


def ndvi(bands: Bands) -> float | None:
    """Normalised Difference Vegetation Index. Saturates at high LAI."""
    return _norm_diff(bands, "B08", "B04")


def ndre(bands: Bands) -> float | None:
    """Red-edge NDVI. Chlorophyll/nitrogen sensitive, resists saturation."""
    return _norm_diff(bands, "B08", "B05")


def ndmi(bands: Bands) -> float | None:
    """Normalised Difference Moisture Index. Canopy water content."""
    return _norm_diff(bands, "B08", "B11")


def ndwi(bands: Bands) -> float | None:
    """McFeeters water index."""
    return _norm_diff(bands, "B03", "B08")


def nbr(bands: Bands) -> float | None:
    """Normalised Burn Ratio. Also picks up severe drought stress and harvest."""
    return _norm_diff(bands, "B08", "B12")


def evi(bands: Bands) -> float | None:
    """Enhanced Vegetation Index. Atmosphere- and soil-resistant, saturates later."""
    if not {"B08", "B04", "B02"} <= bands.keys():
        return None
    nir, red, blue = bands["B08"], bands["B04"], bands["B02"]
    return _ratio(2.5 * (nir - red), nir + 6.0 * red - 7.5 * blue + 1.0)


def evi2(bands: Bands) -> float | None:
    """Two-band EVI, for when the blue band is unreliable."""
    if not {"B08", "B04"} <= bands.keys():
        return None
    nir, red = bands["B08"], bands["B04"]
    return _ratio(2.5 * (nir - red), nir + 2.4 * red + 1.0)


def savi(bands: Bands, soil_factor: float = 0.5) -> float | None:
    """Soil-Adjusted Vegetation Index. Better than NDVI at low cover."""
    if not {"B08", "B04"} <= bands.keys():
        return None
    nir, red = bands["B08"], bands["B04"]
    return _ratio((nir - red) * (1.0 + soil_factor), nir + red + soil_factor)


def msavi2(bands: Bands) -> float | None:
    """Modified SAVI, second variant — no externally tuned soil factor."""
    if not {"B08", "B04"} <= bands.keys():
        return None
    nir, red = bands["B08"], bands["B04"]
    discriminant = (2.0 * nir + 1.0) ** 2 - 8.0 * (nir - red)
    if discriminant < 0:
        return None
    return (2.0 * nir + 1.0 - math.sqrt(discriminant)) / 2.0


def cire(bands: Bands) -> float | None:
    """Red-edge Chlorophyll Index, (NIR / RE1) - 1."""
    if not {"B08", "B05"} <= bands.keys():
        return None
    ratio = _ratio(bands["B08"], bands["B05"])
    return None if ratio is None else ratio - 1.0


def kndvi(bands: Bands) -> float | None:
    """Kernel NDVI, tanh(NDVI^2) — more linear in biomass than NDVI."""
    value = ndvi(bands)
    return None if value is None else math.tanh(value * value)


def nirv(bands: Bands) -> float | None:
    """Near-Infrared Reflectance of vegetation, NIR x NDVI.

    Approximates the share of NIR radiation scattered by the canopy rather than the
    soil, and tracks gross primary productivity closely. Physically better motivated
    than a bare ratio, at the cost of not being dimensionless — it inherits the
    absolute reflectance scale, so it is sensitive to residual atmospheric error.
    """
    value = ndvi(bands)
    if value is None or "B08" not in bands:
        return None
    return bands["B08"] * value


def gcvi(bands: Bands) -> float | None:
    """Green Chlorophyll Vegetation Index, (NIR / GREEN) - 1.

    An unbounded ratio, so it does not saturate the way normalised differences do.
    Widely used for maize and soy leaf-area and nitrogen work.
    """
    ratio = _ratio_of(bands, "B08", "B03")
    return None if ratio is None else ratio - 1.0


def mtci(bands: Bands) -> float | None:
    """MERIS Terrestrial Chlorophyll Index, (RE2 - RE1) / (RE1 - RED).

    Built entirely from the red-edge slope, which is where chlorophyll content shows
    up most directly. Reported among the strongest single-date correlates of cereal
    yield. The denominator approaches zero on bare soil, so it is informative only
    once a canopy exists.
    """
    if not {"B06", "B05", "B04"} <= bands.keys():
        return None
    return _ratio(bands["B06"] - bands["B05"], bands["B05"] - bands["B04"])


def ireci(bands: Bands) -> float | None:
    """Inverted Red-Edge Chlorophyll Index, (RE3 - RED) / (RE1 / RE2).

    The Sentinel-2 specific chlorophyll index from ESA's own index set, using three
    red-edge bands. Unbounded, and designed for canopy chlorophyll content.
    """
    if not {"B07", "B04", "B05", "B06"} <= bands.keys():
        return None
    inner = _ratio(bands["B05"], bands["B06"])
    if inner is None or inner == 0:
        return None
    return (bands["B07"] - bands["B04"]) / inner


def _ratio_of(bands: Bands, a: str, b: str) -> float | None:
    if a not in bands or b not in bands:
        return None
    return _ratio(bands[a], bands[b])


#: Registry consumed by the collection pipeline and the CLI. Adding an index here is
#: the only step needed to have it computed for every observation.
INDEX_FUNCTIONS: dict[str, Callable[[Bands], float | None]] = {
    "ndvi": ndvi,
    "evi": evi,
    "evi2": evi2,
    "savi": savi,
    "msavi2": msavi2,
    "ndre": ndre,
    "cire": cire,
    "ndmi": ndmi,
    "ndwi": ndwi,
    "nbr": nbr,
    "kndvi": kndvi,
    "nirv": nirv,
    "gcvi": gcvi,
    "mtci": mtci,
    "ireci": ireci,
}


def compute_all(bands: Bands) -> dict[str, float]:
    """Every index computable from the bands present. Missing inputs are skipped."""
    result: dict[str, float] = {}
    for name, fn in INDEX_FUNCTIONS.items():
        value = fn(bands)
        if value is not None and math.isfinite(value):
            result[name] = value
    return result


# --- Vectorised path ------------------------------------------------------------
#
# The scalar functions above are the readable definition and stay the reference.
# These compute the same formulas over whole rasters, which is what whole-field
# extraction needs: a Python loop over 40 000 pixels times 20 scenes dominated the
# runtime of a field request, while the arithmetic itself is trivially vectorisable.
#
# Duplicating formulas invites divergence, so `tests/test_indices.py` asserts that
# the two paths agree on the same inputs. That test is the guard, not good intentions.


def _safe_divide(numerator: Any, denominator: Any) -> Any:
    """Elementwise division with zero denominators becoming NaN rather than inf."""
    import numpy as np

    denominator = np.asarray(denominator, dtype=float)
    out = np.full(np.broadcast(numerator, denominator).shape, np.nan)
    np.divide(numerator, denominator, out=out, where=denominator != 0)
    return out


#: Array formulas, keyed exactly as INDEX_FUNCTIONS, each declaring the bands it needs.
ARRAY_FORMULAS: dict[str, tuple[tuple[str, ...], Any]] = {
    "ndvi": (("B08", "B04"), lambda b: _safe_divide(b["B08"] - b["B04"], b["B08"] + b["B04"])),
    "ndre": (("B08", "B05"), lambda b: _safe_divide(b["B08"] - b["B05"], b["B08"] + b["B05"])),
    "ndmi": (("B08", "B11"), lambda b: _safe_divide(b["B08"] - b["B11"], b["B08"] + b["B11"])),
    "ndwi": (("B03", "B08"), lambda b: _safe_divide(b["B03"] - b["B08"], b["B03"] + b["B08"])),
    "nbr": (("B08", "B12"), lambda b: _safe_divide(b["B08"] - b["B12"], b["B08"] + b["B12"])),
    "evi": (
        ("B08", "B04", "B02"),
        lambda b: _safe_divide(
            2.5 * (b["B08"] - b["B04"]),
            b["B08"] + 6.0 * b["B04"] - 7.5 * b["B02"] + 1.0,
        ),
    ),
    "evi2": (
        ("B08", "B04"),
        lambda b: _safe_divide(2.5 * (b["B08"] - b["B04"]), b["B08"] + 2.4 * b["B04"] + 1.0),
    ),
    "savi": (
        ("B08", "B04"),
        lambda b: _safe_divide((b["B08"] - b["B04"]) * 1.5, b["B08"] + b["B04"] + 0.5),
    ),
    "msavi2": (("B08", "B04"), lambda b: _msavi2_array(b)),
    "cire": (("B08", "B05"), lambda b: _safe_divide(b["B08"], b["B05"]) - 1.0),
    "gcvi": (("B08", "B03"), lambda b: _safe_divide(b["B08"], b["B03"]) - 1.0),
    "mtci": (
        ("B06", "B05", "B04"),
        lambda b: _safe_divide(b["B06"] - b["B05"], b["B05"] - b["B04"]),
    ),
    "ireci": (("B07", "B04", "B05", "B06"), lambda b: _ireci_array(b)),
    "nirv": (
        ("B08", "B04"),
        lambda b: b["B08"] * _safe_divide(b["B08"] - b["B04"], b["B08"] + b["B04"]),
    ),
    "kndvi": (
        ("B08", "B04"),
        lambda b: _tanh_square(_safe_divide(b["B08"] - b["B04"], b["B08"] + b["B04"])),
    ),
}


def _msavi2_array(bands: Any) -> Any:
    import numpy as np

    nir, red = bands["B08"], bands["B04"]
    discriminant = (2.0 * nir + 1.0) ** 2 - 8.0 * (nir - red)
    root = np.full_like(np.asarray(discriminant, dtype=float), np.nan)
    np.sqrt(discriminant, out=root, where=discriminant >= 0)
    return (2.0 * nir + 1.0 - root) / 2.0


def _ireci_array(bands: Any) -> Any:
    inner = _safe_divide(bands["B05"], bands["B06"])
    return _safe_divide(bands["B07"] - bands["B04"], inner)


def _tanh_square(values: Any) -> Any:
    import numpy as np

    return np.tanh(np.asarray(values, dtype=float) ** 2)


def compute_all_arrays(bands: Mapping[str, Any], names: list[str] | None = None) -> dict[str, Any]:
    """Every requested index computed over whole rasters.

    `bands` maps band ids to identically shaped float arrays. Indices whose bands are
    absent are skipped, mirroring the scalar `compute_all`. Non-finite results stay
    NaN rather than raising, since a masked or nodata pixel is normal.
    """
    import numpy as np

    wanted = names if names is not None else list(ARRAY_FORMULAS)
    result: dict[str, Any] = {}
    for name in wanted:
        entry = ARRAY_FORMULAS.get(name)
        if entry is None:
            continue
        required, formula = entry
        if not all(band in bands for band in required):
            continue
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            values = np.asarray(formula(bands), dtype=float)
        result[name] = np.where(np.isfinite(values), values, np.nan)
    return result
