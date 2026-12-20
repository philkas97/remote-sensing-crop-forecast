"""The season forecaster for every crop: crop calendar plus a learned correction.

What the winter-wheat study measured, generalised to each `crops.CropCalendar`:

1. **The calendar is the reference.** `SeasonalClimatology` — the usual value of the
   target on each day of the year for this crop, from other fields and seasons —
   anchored at the field's last clear scene (`AnchoredClimatology`) beat zero-shot
   TiRex-2 at every forecast date on winter wheat, and is the baseline here.
2. **A correction learns what the anchored calendar gets wrong**
   (`correction.TreeEnsemble`): from TiRex-2's forecast of the departure from the
   calendar and of the raw curve, this field's departure in its earlier seasons, and
   its last scenes. Blending TiRex-2 in at a fixed weight per forecast date gained
   1.6 %; the correction, chosen and fitted only on the fit seasons, gains 11 % on the
   test seasons (`docs/results/`).

A `CropSeasonModel` is the fitted part — one `CropProfile` per crop with its
climatology table and anchoring timescale, plus one correction shared by every crop —
and serialises to a JSON file, so the web app can forecast any Austrian field without
the training data. `CropSeasonForecaster` combines it with a TiRex-2 instance at
prediction time.

Fitting lives in `scripts/crop_backtest.py`, which is also what scores it.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from remote_sensing_crop_forecast.forecast.baselines import AnchoredClimatology, SeasonalClimatology
from remote_sensing_crop_forecast.forecast.climatology import ClimatologyResidual
from remote_sensing_crop_forecast.forecast.correction import (
    BandScale,
    TreeEnsemble,
    apply_correction,
    field_memory,
    group_features,
    site_features,
    step_band_scale,
    step_features,
)
from remote_sensing_crop_forecast.forecast.crops import CROP_CALENDARS, CropCalendar, calendar_for
from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow
from remote_sensing_crop_forecast.forecast.deviation_model import DeviationModel

#: Where `CropSeasonModel.load_default` looks: shipped inside the package.
DEFAULT_MODEL_FILE = "crop_season_model.json"

FORMAT_VERSION = 2

#: The target the correction was trained on. Other targets with a calendar (CIRE,
#: NDVI) are forecast by the anchored calendar alone.
CORRECTION_TARGET = "lai"

#: Canopy variables that cannot be negative. After harvest the calendar sits near
#: zero, so a fan shifted down by the correction would otherwise dip below what the
#: variable can physically take.
NON_NEGATIVE_TARGETS = frozenset({"lai", "cire", "fapar", "fcover"})

#: Which forecast origins the correction and the band were fitted on: the three named
#: origins per crop (v1, v2), or every grid step of the crop's season (v3, a forecast
#: from any day; `dataset.windows_at_origins(every_step=True)`).
ORIGIN_SETS = ("named", "all")
#: How the band scales are fitted (`correction.fit_band_scales`): one per crop, or
#: one per crop and lead bucket; the `_split` methods (v3) scale the band's two sides
#: apart.
BAND_METHODS = ("per_crop", "per_crop_lead", "per_crop_split", "per_crop_lead_split")


def band_method_of(band_scales: Mapping[str, BandScale]) -> str:
    """The band method the scales were fitted with, read off their shape."""
    values = list(band_scales.values())
    split = any(isinstance(v, dict) for v in values)
    sides = [s for v in values for s in (v.values() if isinstance(v, dict) else (v,))]
    per_lead = any(isinstance(s, list) for s in sides)
    return "per_crop" + ("_lead" if per_lead else "") + ("_split" if split else "")


@dataclass
class CropProfile:
    """Everything fitted for one crop calendar."""

    crop: str
    climatology: SeasonalClimatology
    timescale_days: float
    fit_years: tuple[int, ...] = ()
    n_curves: int = 0

    @property
    def calendar(self) -> CropCalendar:
        return CROP_CALENDARS[self.crop]


class CropSeasonModel:
    """The fitted profiles, by crop key, and the correction they share."""

    def __init__(
        self,
        profiles: Mapping[str, CropProfile],
        correction: TreeEnsemble | None = None,
        band_scales: Mapping[str, BandScale] | None = None,
        crop_corrections: Mapping[str, TreeEnsemble] | None = None,
        origins: str = "named",
        band_method: str | None = None,
        adapter: Mapping[str, Any] | None = None,
        deviation: DeviationModel | None = None,
    ) -> None:
        if origins not in ORIGIN_SETS:
            raise ValueError(f"unknown origin set {origins!r}")
        self.profiles = dict(profiles)
        #: The pixel's departure from its field mean, the experiment of ADR-0013. None in
        #: every shipped model: the forecast map does not read it (ADR-0017).
        self.deviation = deviation
        self.correction = correction
        #: Crop key -> a correction fitted for that crop alone (v2), used instead of
        #: the shared one. Crops not listed use `correction`.
        self.crop_corrections = dict(crop_corrections or {})
        #: Crop key -> how much the corrected band is widened around its median, so
        #: that it holds 80 % of out-of-fold truths (`correction.fit_band_scales`).
        self.band_scales = dict(band_scales or {})
        #: The origins the correction and the band were fitted on (`ORIGIN_SETS`). A
        #: file without the key is v2's: fitted on the named origins.
        self.origins = origins
        #: How the band scales were fitted (`BAND_METHODS`). Read off the scales when
        #: not given, which is what a v2 file needs.
        if band_method is None:
            band_method = band_method_of(self.band_scales)
        if band_method not in BAND_METHODS:
            raise ValueError(f"unknown band method {band_method!r}")
        self.band_method = band_method
        #: The crop adapter on TiRex-2's head that forecasts the departure from the
        #: calendar (`forecast.adapter.CropAdapter.to_dict`, v3 T15), or `None`: the
        #: published TiRex-2, as in v1 and v2. Kept as plain data, so loading a model
        #: needs no torch.
        self.adapter = None if adapter is None else dict(adapter)

    def correction_for(self, crop: str) -> TreeEnsemble | None:
        """The crop's own correction if it has one, else the shared one."""
        return self.crop_corrections.get(crop, self.correction)

    def profile_for(self, snar_code: str | None) -> CropProfile | None:
        calendar = calendar_for(snar_code)
        return None if calendar is None else self.profiles.get(calendar.key)

    def targets(self) -> set[str]:
        return {t for profile in self.profiles.values() for t in profile.climatology.tables}

    def climatologies(self) -> dict[str, SeasonalClimatology]:
        """Every crop's climatology, for comparing a field's earlier seasons."""
        return {key: profile.climatology for key, profile in self.profiles.items()}

    # -- serialisation -------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        def table(values: np.ndarray) -> list[list[float | None]]:
            return [
                [None if not np.isfinite(v) else round(float(v), 3) for v in row] for row in values
            ]

        payload: dict[str, Any] = {
            "format_version": FORMAT_VERSION,
            "created": date.today().isoformat(),
            "correction": None if self.correction is None else self.correction.to_dict(),
            "band_scales": self.band_scales,
            "origins": self.origins,
            "band_method": self.band_method,
            "profiles": {
                key: {
                    "timescale_days": profile.timescale_days,
                    "fit_years": list(profile.fit_years),
                    "n_curves": profile.n_curves,
                    "tables": {
                        target: table(values)
                        for target, values in profile.climatology.tables.items()
                    },
                }
                for key, profile in self.profiles.items()
            },
        }
        if self.adapter is not None:
            payload["adapter"] = self.adapter
        if self.crop_corrections:
            payload["crop_corrections"] = {
                key: ensemble.to_dict() for key, ensemble in self.crop_corrections.items()
            }
        if self.deviation is not None:
            payload["deviation"] = self.deviation.to_dict()
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CropSeasonModel:
        if payload.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"unsupported model format {payload.get('format_version')!r}")
        profiles: dict[str, CropProfile] = {}
        for key, raw in payload["profiles"].items():
            if key not in CROP_CALENDARS:
                continue
            tables = {
                target: np.array(
                    [[np.nan if v is None else v for v in row] for row in rows], dtype=float
                )
                for target, rows in raw["tables"].items()
            }
            profiles[key] = CropProfile(
                crop=key,
                climatology=SeasonalClimatology(tables),
                timescale_days=float(raw["timescale_days"]),
                fit_years=tuple(raw.get("fit_years", ())),
                n_curves=int(raw.get("n_curves", 0)),
            )
        correction = payload.get("correction")
        return cls(
            profiles,
            None if correction is None else TreeEnsemble.from_dict(correction),
            {k: _band_scale(v) for k, v in payload.get("band_scales", {}).items()},
            {
                key: TreeEnsemble.from_dict(raw)
                for key, raw in payload.get("crop_corrections", {}).items()
                if key in CROP_CALENDARS
            },
            origins=str(payload.get("origins", "named")),
            band_method=payload.get("band_method"),
            adapter=payload.get("adapter"),
            deviation=DeviationModel.from_dict(payload["deviation"])
            if "deviation" in payload
            else None,
        )

    def fingerprint(self) -> str:
        """A hash of everything fitted, for keying results computed with this model.

        Two loads of one file agree and a refit differs; the day it was saved is left out.
        """
        payload = {key: value for key, value in self.to_dict().items() if key != "created"}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), separators=(",", ":")))

    @classmethod
    def load(cls, path: Path | str) -> CropSeasonModel:
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def load_default(cls) -> CropSeasonModel | None:
        """The model shipped with the package, or `None` if it was never built."""
        resource = resources.files("remote_sensing_crop_forecast.forecast").joinpath(
            DEFAULT_MODEL_FILE
        )
        if not resource.is_file():
            return None
        return cls.from_dict(json.loads(resource.read_text()))


class CropSeasonForecaster:
    """The anchored crop calendar, shifted by the learned correction.

    `residual_model` is any forecaster with `predict_batch` (TiRex-2 in practice); its
    forecasts are inputs to the correction. Without one, without a correction, or for
    a target the correction was not trained on, the forecast is the anchored
    climatology alone — still the strongest baseline measured. A window whose crop has
    no calendar is passed to `fallback` (the model itself on the raw curve), or left
    unpredicted when there is none.
    """

    name = "crop_season"

    def __init__(
        self,
        model: CropSeasonModel,
        residual_model: Any | None = None,
        fallback: Any | None = None,
        name: str | None = None,
    ) -> None:
        self.model = model
        self.residual_model = residual_model
        self.fallback = fallback if fallback is not None else residual_model
        self._adapted: dict[str, Any] = {}
        if name is not None:
            self.name = name

    def corrects(self, window: ForecastWindow) -> bool:
        """Whether this window gets the correction, or the anchored calendar alone."""
        return (
            self.residual_model is not None
            and self.model.correction is not None
            and window.target_names[0] == CORRECTION_TARGET
        )

    def predict(self, window: ForecastWindow) -> np.ndarray:
        result = self.predict_batch([window])[0]
        if result is None:
            raise ValueError(f"no calendar for SNAR {window.snar_code!r} and no fallback")
        return result

    def predict_batch(self, windows: list[ForecastWindow]) -> list[np.ndarray | None]:
        out: list[np.ndarray | None] = [None] * len(windows)
        # A batch is one crop and one horizon: the climatology differs per crop and
        # TiRex-2 takes one `prediction_length` per call.
        groups: dict[tuple[str | None, int], list[int]] = defaultdict(list)
        for index, window in enumerate(windows):
            profile = self.model.profile_for(window.snar_code)
            groups[(None if profile is None else profile.crop, window.horizon)].append(index)

        for (crop, _horizon), indices in groups.items():
            batch = [windows[i] for i in indices]
            if crop is None:
                if self.fallback is not None:
                    for i, result in zip(indices, _batch(self.fallback, batch), strict=True):
                        out[i] = _clip(windows[i], result)
                continue
            profile = self.model.profiles[crop]
            for i, result in zip(indices, self._predict_crop(profile, batch), strict=True):
                out[i] = _clip(windows[i], result)
        return out

    def _departure_model(self, crop: str) -> Any:
        """What forecasts the departure from the calendar: TiRex-2 with the model's crop
        adapter (`residual_model.adapted`), or TiRex-2 itself when there is none."""
        if self.model.adapter is None or self.residual_model is None:
            return self.residual_model
        if crop not in self._adapted:
            self._adapted[crop] = self.residual_model.adapted(self.model.adapter, crop)
        return self._adapted[crop]

    def _predict_crop(
        self, profile: CropProfile, windows: list[ForecastWindow]
    ) -> list[np.ndarray]:
        anchored = AnchoredClimatology(profile.climatology, profile.timescale_days)
        fans = [anchored.predict(window) for window in windows]
        corrected = [i for i, window in enumerate(windows) if self.corrects(window)]
        ensemble = self.model.correction_for(profile.crop)
        if corrected and ensemble is not None:
            features = correction_features(
                profile,
                [windows[i] for i in corrected],
                self.residual_model,
                self.model.climatologies(),
                anchored=[fans[i] for i in corrected],
                groups=ensemble.groups,
                departure_model=self._departure_model(profile.crop),
            )
            scale = self.model.band_scales.get(profile.crop, 1.0)
            # One pass over every window's rows: the trees cost the same for one window
            # as for a batch, and the forecast map asks for thousands.
            shifts = np.split(
                ensemble.predict(np.vstack(features)),
                np.cumsum([rows.shape[0] for rows in features])[:-1],
            )
            for i, shift in zip(corrected, shifts, strict=True):
                window = windows[i]
                stamps = window.timestamps
                n = window.context_length
                leads = (stamps[n : n + window.horizon] - stamps[n - 1]).days.to_numpy()
                fans[i] = fans[i].copy()
                fans[i][0] = apply_correction(fans[i][0], shift, step_band_scale(scale, leads))
        return [fill_gaps(fan) for fan in fans]


def correction_features(
    profile: CropProfile,
    windows: list[ForecastWindow],
    residual_model: Any,
    climatologies: Mapping[str, SeasonalClimatology],
    anchored: list[np.ndarray] | None = None,
    groups: Sequence[str] = (),
    departure_model: Any | None = None,
) -> list[np.ndarray]:
    """`(horizon, n_features)` per window: what the correction sees.

    One function for fitting and for forecasting, so the two cannot drift apart.
    `windows` share one horizon. TiRex-2 forecasts the departure from the calendar
    with the observation mask as its only past covariate — told which steps are real
    and which interpolated — and the raw curve without any; the weather and soil a
    window carries (`correction.SITE_COVARIATES`) go to the trees only. `groups` are
    the optional feature groups (`correction.FeatureGroup`), appended in order.
    `departure_model` forecasts the departure in place of `residual_model`: TiRex-2
    with the crop adapter (`forecast.adapter.AdaptedTiRex`).
    """
    if anchored is None:
        model = AnchoredClimatology(profile.climatology, profile.timescale_days)
        anchored = [model.predict(window) for window in windows]
    departure = residual_model if departure_model is None else departure_model
    residual = ClimatologyResidual(departure, profile.climatology).predict_batch(
        [_with_mask(window) for window in windows]
    )
    raw = _batch(residual_model, [_without_past(window) for window in windows])
    out = []
    for window, fan, res, unshifted in zip(windows, anchored, residual, raw, strict=True):
        calendar = profile.climatology.predict(window)
        memory = field_memory(window, window.crop_history, climatologies, window.target_names[0])
        base = step_features(
            window,
            profile.crop,
            calendar[0],
            fan[0],
            np.asarray(res)[0],
            np.asarray(unshifted)[0],
            memory,
            site_features(window, profile.crop),
        )
        out.append(np.hstack([base, group_features(window, profile.crop, groups)]))
    return out


def fill_gaps(quantiles: np.ndarray) -> np.ndarray:
    """Interpolate NaN steps along the horizon, held flat at the ends.

    The calendar is NaN where no season of the crop has scenes — after the harvest
    month, in the off-season. A forecast that runs into it (a range ending in late
    autumn) would otherwise carry NaN to the client, which no JSON encoder accepts.
    In-season steps are never NaN (`SeasonalClimatology.fit` widens its pool), so
    scored forecasts are unchanged. A row that is NaN throughout stays NaN.
    """
    out = np.array(quantiles, dtype=float, copy=True)
    steps = np.arange(out.shape[-1], dtype=float)
    for index in np.ndindex(out.shape[:-1]):
        row = out[index]
        finite = np.isfinite(row)
        if finite.any() and not finite.all():
            out[index] = np.interp(steps, steps[finite], row[finite])
    return out


def _band_scale(value: Any) -> BandScale:
    """A band scale as read from a model file (`correction.BandScale`)."""
    if isinstance(value, dict):
        return {side: _band_side(value[side]) for side in ("lower", "upper")}
    return _band_side(value)


def _band_side(value: Any) -> float | list[float]:
    return [float(x) for x in value] if isinstance(value, list) else float(value)


def _with_mask(window: ForecastWindow) -> ForecastWindow:
    return dataclasses.replace(
        window,
        past_context=window.observed_context[None, :].astype(float),
        past_covariate_names=("observed",),
    )


def _without_past(window: ForecastWindow) -> ForecastWindow:
    return dataclasses.replace(window, past_context=None, past_covariate_names=())


def _clip(window: ForecastWindow, quantiles: np.ndarray) -> np.ndarray:
    """Floor the quantiles of non-negative targets at zero, row by row."""
    out = np.array(quantiles, dtype=float, copy=True)
    for row, target in enumerate(window.target_names):
        if target in NON_NEGATIVE_TARGETS:
            out[row] = np.maximum(out[row], 0.0)
    return out


def _batch(forecaster: Any, windows: list[ForecastWindow]) -> list[np.ndarray]:
    predict_batch = getattr(forecaster, "predict_batch", None)
    if predict_batch is not None:
        return list(predict_batch(windows))
    return [forecaster.predict(window) for window in windows]


__all__ = [
    "BAND_METHODS",
    "CORRECTION_TARGET",
    "DEFAULT_MODEL_FILE",
    "ORIGIN_SETS",
    "CropProfile",
    "CropSeasonForecaster",
    "CropSeasonModel",
    "correction_features",
    "fill_gaps",
]
