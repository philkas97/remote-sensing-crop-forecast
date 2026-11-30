"""Biophysical variables from Sentinel-2 reflectance: LAI, FAPAR, FCOVER.

Vegetation indices are convenient but arbitrary: NDVI is a ratio with no physical
unit, and its relationship to canopy state is empirical and saturating. LAI, FAPAR
and FCOVER are *physical quantities* with defined meanings and units, retrieved by
inverting the PROSAIL radiative transfer model. That inversion is what ESA ships as
the SNAP S2ToolBox Level-2B processor, and it is small enough to run inline: three
networks of eleven inputs, five tanh neurons and one linear output.

Why this matters for forecasting: LAI keeps increasing where NDVI has flattened, so a
model trained on LAI sees canopy dynamics through the mid-season plateau that NDVI
hides. FAPAR is the fraction of photosynthetically active radiation the canopy
absorbs, which multiplied by incoming radiation and a light-use efficiency is the
textbook route to biomass — the most physically defensible yield proxy available from
reflectance alone.

Caveats worth knowing before trusting the numbers:

* The networks were trained on generic crop-canopy simulations, not calibrated per
  crop. Validation studies typically report LAI RMSE around 0.5-1.0 for croplands.
  Treat absolute values as indicative and relative dynamics as reliable.
* Inputs outside the training domain, or outputs outside the tolerated range, yield
  `None` rather than an extrapolated guess.
* Requires the 20 m bands (B05, B06, B07, B8A, B11, B12) and observation geometry.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from remote_sensing_crop_forecast.snap_coefficients import (
    COEFFICIENTS,
    INPUT_ANGLES,
    INPUT_BANDS,
)

#: The variables this module can retrieve.
VARIABLES = tuple(COEFFICIENTS)

__all__ = ["INPUT_ANGLES", "INPUT_BANDS", "VARIABLES", "ViewingGeometry", "compute_all", "retrieve"]


class ViewingGeometry:
    """Sun and view angles for one acquisition, in degrees.

    Earth Search exposes these on the STAC item as `view:sun_elevation`,
    `view:sun_azimuth`, `view:incidence_angle` and `view:azimuth`. They are
    scene-average angles, which is what the SNAP processor expects.
    """

    __slots__ = ("sun_azimuth", "sun_zenith", "view_azimuth", "view_zenith")

    def __init__(
        self,
        sun_zenith: float,
        view_zenith: float,
        sun_azimuth: float,
        view_azimuth: float,
    ) -> None:
        self.sun_zenith = sun_zenith
        self.view_zenith = view_zenith
        self.sun_azimuth = sun_azimuth
        self.view_azimuth = view_azimuth

    @classmethod
    def from_stac_properties(cls, properties: Mapping[str, object]) -> ViewingGeometry | None:
        """Build from a STAC item's properties, or None if any angle is absent."""
        elevation = properties.get("view:sun_elevation")
        sun_azimuth = properties.get("view:sun_azimuth")
        incidence = properties.get("view:incidence_angle")
        view_azimuth = properties.get("view:azimuth")
        if None in (elevation, sun_azimuth, incidence, view_azimuth):
            return None
        return cls(
            # STAC reports sun *elevation*; the network wants zenith.
            sun_zenith=90.0 - float(elevation),  # type: ignore[arg-type]
            view_zenith=float(incidence),  # type: ignore[arg-type]
            sun_azimuth=float(sun_azimuth),  # type: ignore[arg-type]
            view_azimuth=float(view_azimuth),  # type: ignore[arg-type]
        )

    def as_network_inputs(self) -> tuple[float, float, float]:
        """The three cosine terms, in the order the networks expect."""
        return (
            math.cos(math.radians(self.view_zenith)),
            math.cos(math.radians(self.sun_zenith)),
            math.cos(math.radians(self.sun_azimuth - self.view_azimuth)),
        )


def retrieve(
    variable: str,
    reflectance: Mapping[str, float],
    geometry: ViewingGeometry,
    strict_domain: bool = True,
) -> float | None:
    """Retrieve one biophysical variable, or None if it cannot be trusted.

    `strict_domain` enforces the network's training domain on the input
    reflectances. Leaving it on is the honest default: outside that domain the
    network extrapolates, and an extrapolated LAI looks exactly like a real one.
    """
    try:
        coefficients = COEFFICIENTS[variable]
    except KeyError:
        raise ValueError(
            f"unknown biophysical variable {variable!r}; expected one of {VARIABLES}"
        ) from None

    bands = [reflectance.get(name) for name in INPUT_BANDS]
    if any(value is None for value in bands):
        return None
    values: list[float] = [float(v) for v in bands]  # type: ignore[arg-type]

    if strict_domain:
        domain_min: list[float] = coefficients["domain_min"]  # type: ignore[assignment]
        domain_max: list[float] = coefficients["domain_max"]  # type: ignore[assignment]
        for value, low, high in zip(values, domain_min, domain_max, strict=True):
            if not low <= value <= high:
                return None

    inputs = values + list(geometry.as_network_inputs())
    return _evaluate(coefficients, inputs)


def compute_all(
    reflectance: Mapping[str, float],
    geometry: ViewingGeometry | None,
    strict_domain: bool = True,
) -> dict[str, float]:
    """Every biophysical variable retrievable from this observation.

    Returns an empty dict when the geometry is missing or the bands fall short —
    same contract as `indices.compute_all`, so callers treat the two alike.
    """
    if geometry is None:
        return {}
    result: dict[str, float] = {}
    for variable in VARIABLES:
        value = retrieve(variable, reflectance, geometry, strict_domain=strict_domain)
        if value is not None:
            result[variable] = value
    return result


def _evaluate(coefficients: Mapping[str, object], inputs: list[float]) -> float | None:
    """Run the 11-5-1 network and denormalise, honouring the tolerated range."""
    input_min: list[float] = coefficients["input_min"]  # type: ignore[assignment]
    input_max: list[float] = coefficients["input_max"]  # type: ignore[assignment]
    layer1_weights: list[list[float]] = coefficients["layer1_weights"]  # type: ignore[assignment]
    layer1_bias: list[float] = coefficients["layer1_bias"]  # type: ignore[assignment]
    layer2_weights: list[float] = coefficients["layer2_weights"]  # type: ignore[assignment]
    layer2_bias: float = coefficients["layer2_bias"]  # type: ignore[assignment]

    normalised = [
        2.0 * (value - low) / (high - low) - 1.0
        for value, low, high in zip(inputs, input_min, input_max, strict=True)
    ]

    hidden = [
        math.tanh(sum(w * x for w, x in zip(weights, normalised, strict=True)) + bias)
        for weights, bias in zip(layer1_weights, layer1_bias, strict=True)
    ]
    output = sum(w * h for w, h in zip(layer2_weights, hidden, strict=True)) + layer2_bias

    output_min: float = coefficients["output_min"]  # type: ignore[assignment]
    output_max: float = coefficients["output_max"]  # type: ignore[assignment]
    value = 0.5 * (output + 1.0) * (output_max - output_min) + output_min

    # ESA distinguishes "slightly out of range, clamp" from "implausible, reject".
    # Between `tolerance` and the floor the value is clamped; beyond it we return
    # None rather than invent a number.
    tolerance: float = coefficients["tolerance"]  # type: ignore[assignment]
    floor: float = coefficients["output_floor"]  # type: ignore[assignment]
    ceiling: float = coefficients["output_ceiling"]  # type: ignore[assignment]

    if value < tolerance or value > ceiling + abs(tolerance):
        return None
    return min(max(value, floor), ceiling)


# --- Vectorised path ------------------------------------------------------------
#
# Same networks, evaluated over whole rasters. Whole-field extraction needs this: the
# scalar path costs a Python call per pixel per variable, which dominated the runtime
# of a field request, whereas the network is three small matrix operations.
#
# `tests/test_biophysical.py` asserts the two paths agree, which is what keeps them
# from drifting apart.


def retrieve_array(
    variable: str,
    reflectance: Mapping[str, Any],
    geometry: ViewingGeometry,
    strict_domain: bool = True,
) -> Any:
    """Retrieve one variable over whole rasters. NaN where it cannot be trusted.

    `reflectance` maps band ids to identically shaped float arrays.
    """
    import numpy as np

    try:
        coefficients = COEFFICIENTS[variable]
    except KeyError:
        raise ValueError(
            f"unknown biophysical variable {variable!r}; expected one of {VARIABLES}"
        ) from None

    missing = [name for name in INPUT_BANDS if name not in reflectance]
    if missing:
        raise ValueError(f"missing bands for {variable}: {missing}")

    stack = np.stack([np.asarray(reflectance[name], dtype=float) for name in INPUT_BANDS])
    shape = stack.shape[1:]

    invalid = ~np.isfinite(stack).all(axis=0)
    if strict_domain:
        domain_min = np.asarray(coefficients["domain_min"], dtype=float)[:, None, None]
        domain_max = np.asarray(coefficients["domain_max"], dtype=float)[:, None, None]
        reshaped = stack.reshape(len(INPUT_BANDS), *shape) if stack.ndim == 3 else stack
        with np.errstate(invalid="ignore"):
            out_of_domain = (reshaped < domain_min) | (reshaped > domain_max)
        invalid |= out_of_domain.any(axis=0)

    cosines = geometry.as_network_inputs()
    angles = np.stack([np.full(shape, value) for value in cosines])
    inputs = np.concatenate([stack, angles], axis=0)

    input_min = np.asarray(coefficients["input_min"], dtype=float)[:, None, None]
    input_max = np.asarray(coefficients["input_max"], dtype=float)[:, None, None]
    with np.errstate(invalid="ignore"):
        normalised = 2.0 * (inputs - input_min) / (input_max - input_min) - 1.0

    layer1_weights = np.asarray(coefficients["layer1_weights"], dtype=float)  # (5, 11)
    layer1_bias = np.asarray(coefficients["layer1_bias"], dtype=float)[:, None, None]
    hidden = np.tanh(np.einsum("nb,bhw->nhw", layer1_weights, normalised) + layer1_bias)

    layer2_weights = np.asarray(coefficients["layer2_weights"], dtype=float)
    output = np.einsum("n,nhw->hw", layer2_weights, hidden) + float(
        coefficients["layer2_bias"]  # type: ignore[arg-type]
    )

    output_min = float(coefficients["output_min"])  # type: ignore[arg-type]
    output_max = float(coefficients["output_max"])  # type: ignore[arg-type]
    values = 0.5 * (output + 1.0) * (output_max - output_min) + output_min

    tolerance = float(coefficients["tolerance"])  # type: ignore[arg-type]
    floor = float(coefficients["output_floor"])  # type: ignore[arg-type]
    ceiling = float(coefficients["output_ceiling"])  # type: ignore[arg-type]

    with np.errstate(invalid="ignore"):
        implausible = (values < tolerance) | (values > ceiling + abs(tolerance))
        values = np.clip(values, floor, ceiling)
    return np.where(invalid | implausible | ~np.isfinite(values), np.nan, values)


def compute_all_arrays(
    reflectance: Mapping[str, Any],
    geometry: ViewingGeometry | None,
    names: list[str] | None = None,
    strict_domain: bool = True,
) -> dict[str, Any]:
    """Every requested variable over whole rasters; empty when inputs fall short."""
    wanted = [n for n in (names or VARIABLES) if n in VARIABLES]
    if geometry is None or not wanted:
        return {}
    if any(name not in reflectance for name in INPUT_BANDS):
        return {}
    return {
        name: retrieve_array(name, reflectance, geometry, strict_domain=strict_domain)
        for name in wanted
    }
