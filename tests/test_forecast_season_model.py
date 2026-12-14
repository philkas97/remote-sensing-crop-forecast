"""Crop calendars and the season forecaster built on them.

Offline: climatologies come from synthetic curves and the residual model is a stub,
so nothing here needs TiRex-2 weights or the network.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from remote_sensing_crop_forecast.forecast.baselines import AnchoredClimatology, SeasonalClimatology
from remote_sensing_crop_forecast.forecast.correction import (
    CROP_KEYS,
    FEATURES,
    TreeEnsemble,
    field_memory,
    step_features,
)
from remote_sensing_crop_forecast.forecast.crops import CROP_CALENDARS, calendar_for
from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow
from remote_sensing_crop_forecast.forecast.metrics import MEDIAN_INDEX, QUANTILE_LEVELS
from remote_sensing_crop_forecast.forecast.season_model import (
    CropProfile,
    CropSeasonForecaster,
    CropSeasonModel,
)
from remote_sensing_crop_forecast.sources.crop import CROP_GROUPS

N_LEVELS = len(QUANTILE_LEVELS)


def _shape(dates: pd.DatetimeIndex, level: float) -> np.ndarray:
    doy = dates.dayofyear.to_numpy(dtype=float)
    shape = np.where((doy > 60) & (doy < 200), np.sin(np.pi * (doy - 60) / 140), 0.0)
    return np.asarray(0.3 + level * np.clip(shape, 0.0, None))


def _climatology() -> SeasonalClimatology:
    curves = []
    for year in (2020, 2021, 2023):
        for level in (4.0, 5.0, 6.0):
            index = pd.date_range(f"{year - 1}-10-01", f"{year}-08-31", freq="5D")
            curves.append(pd.Series(_shape(index, level), index=index))
    return SeasonalClimatology.fit({"lai": curves})


def _window(
    snar: str = "138", label: str = "may15", horizon: int = 8, origin: str = "2025-05-16"
) -> ForecastWindow:
    start = pd.Timestamp(origin) - pd.Timedelta(days=5 * 30)
    timestamps = pd.date_range(start, periods=30 + horizon, freq="5D")
    context = _shape(timestamps[:30], 5.0) + 0.5
    truth = _shape(timestamps[30:], 5.0)
    return ForecastWindow(
        target_context=context[None, :],
        target_horizon=truth[None, :],
        past_context=None,
        future_full=None,
        target_names=("lai",),
        timestamps=timestamps,
        observed_context=np.ones(30),
        observed_horizon=np.ones(horizon),
        latitude=48.2,
        longitude=16.7,
        snar_code=snar,
        label=label,
    )


class _ConstantModel:
    """Predicts the same value everywhere — enough to feed the correction."""

    name = "stub"

    def __init__(self, value: float) -> None:
        self.value = value
        self.calls = 0

    def predict_batch(self, windows: list[ForecastWindow]) -> list[np.ndarray]:
        self.calls += 1
        return [np.full((1, N_LEVELS, w.horizon), self.value) for w in windows]


def _model(shift: float | None = None) -> CropSeasonModel:
    """One wheat profile; `shift` is a correction that moves every step by that much."""
    profile = CropProfile(crop="winter_wheat", climatology=_climatology(), timescale_days=20.0)
    correction = None if shift is None else TreeEnsemble(baseline=shift, trees=[])
    return CropSeasonModel({"winter_wheat": profile}, correction)


def _stump(feature: str, threshold: float, left: float, right: float, missing_left: bool):
    """One split on `feature`: `left` at or below `threshold`, `right` above."""
    return {
        "feature": np.array([FEATURES.index(feature), 0, 0]),
        "threshold": np.array([threshold, 0.0, 0.0]),
        "missing_left": np.array([missing_left, False, False]),
        "left": np.array([1, 0, 0]),
        "right": np.array([2, 0, 0]),
        "leaf": np.array([False, True, True]),
        "value": np.array([0.0, left, right]),
    }


# -- calendars -----------------------------------------------------------------------


def test_every_calendar_code_is_a_known_snar_code():
    known = {code for codes in CROP_GROUPS.values() for code in codes}
    for calendar in CROP_CALENDARS.values():
        assert set(calendar.snar_codes) <= known, calendar.key


def test_no_snar_code_belongs_to_two_calendars():
    seen: dict[str, str] = {}
    for calendar in CROP_CALENDARS.values():
        for code in calendar.snar_codes:
            assert code not in seen, f"{code} in {seen.get(code)} and {calendar.key}"
            seen[code] = calendar.key


def test_rapeseed_and_soybean_get_different_calendars_despite_one_group():
    # Both are `oilseed` in CROP_GROUPS, and they are never green at the same time.
    rapeseed, soybean = calendar_for("301"), calendar_for("308")
    assert rapeseed is not None and soybean is not None
    assert rapeseed.key != soybean.key
    assert rapeseed.autumn_sown and not soybean.autumn_sown


def test_peas_and_field_beans_under_their_codes_since_2023_are_pulses():
    # INVEKOS 2023 on: 211 WINTERACKERBOHNEN, 212 SOMMERACKERBOHNEN,
    # 213 WINTERKÖRNERERBSEN, 214 SOMMERKÖRNERERBSEN (201 and 202 end in 2022).
    for code in ("211", "212", "213", "214"):
        assert code in CROP_GROUPS["legume"], code
        calendar = calendar_for(code)
        assert calendar is not None and calendar.key == "pulses", code


def test_every_origin_precedes_the_horizon_end():
    for calendar in CROP_CALENDARS.values():
        for _, origin in calendar.origins:
            assert origin < calendar.horizon_end, calendar.key
        assert calendar.season_end > calendar.horizon_end


def test_unknown_code_has_no_calendar():
    assert calendar_for("999999") is None
    assert calendar_for(None) is None


# -- the correction ------------------------------------------------------------------


def test_tree_ensemble_sums_its_trees_and_routes_missing_values():
    trees = [
        _stump("lead", 20.0, left=1.0, right=-1.0, missing_left=True),
        _stump("memory", 0.0, left=0.0, right=0.5, missing_left=False),
    ]
    ensemble = TreeEnsemble(baseline=0.1, trees=trees)
    rows = np.zeros((3, len(FEATURES)))
    rows[:, FEATURES.index("lead")] = [10.0, 30.0, np.nan]
    rows[:, FEATURES.index("memory")] = [1.0, -1.0, np.nan]
    # 0.1 + 1 + 0.5; 0.1 - 1 + 0; NaN lead goes left (+1), NaN memory goes right (+0.5)
    assert np.allclose(ensemble.predict(rows), [1.6, -0.9, 1.6])


def test_tree_ensemble_round_trips_through_json():
    import json

    ensemble = TreeEnsemble(0.2, [_stump("anc_dep", 0.3, 1.0, 2.0, True)])
    restored = TreeEnsemble.from_dict(json.loads(json.dumps(ensemble.to_dict())))
    rows = np.random.default_rng(0).normal(size=(50, len(FEATURES)))
    rows[::7, FEATURES.index("anc_dep")] = np.nan
    assert np.allclose(restored.predict(rows), ensemble.predict(rows))


def test_tree_ensemble_matches_scikit_learn():
    sklearn = pytest.importorskip("sklearn.ensemble")
    rng = np.random.default_rng(1)
    rows = rng.normal(size=(2000, len(FEATURES)))
    rows[rng.random(rows.shape) < 0.1] = np.nan
    target = np.nan_to_num(rows[:, 0]) * 2 + np.nan_to_num(rows[:, 5]) ** 2
    model = sklearn.HistGradientBoostingRegressor(max_iter=20, random_state=0)
    model.fit(rows, target)
    assert np.allclose(TreeEnsemble.from_sklearn(model).predict(rows), model.predict(rows))


def test_a_correction_for_other_features_is_refused():
    payload = TreeEnsemble(0.0, []).to_dict()
    payload["features"] = ["lead"]
    with pytest.raises(ValueError, match="feature"):
        TreeEnsemble.from_dict(payload)


def test_field_memory_compares_each_earlier_season_with_its_own_crop():
    climatology = _climatology()
    window = _window(origin="2025-05-16")
    timestamps = pd.date_range("2022-10-01", "2025-05-11", freq="5D")
    n = len(timestamps)
    values = _shape(timestamps, 5.0)
    values[timestamps.year == 2023] += 1.0  # a wheat year one LAI over the calendar
    values[timestamps.year == 2024] = 9.0  # a maize year, no maize calendar given
    window = ForecastWindow(
        **{
            **window.__dict__,
            "target_context": values[None, :],
            "timestamps": timestamps.append(window.timestamps[window.context_length :]),
            "observed_context": np.ones(n),
        }
    )
    history = {2023: "138", 2024: "110", 2025: "138"}

    memory, seasons = field_memory(window, history, {"winter_wheat": climatology})

    assert seasons == 1  # 2024 has no calendar here, 2025 is the season forecast
    assert memory == pytest.approx(1.0, abs=0.35)
    assert field_memory(window, None, {"winter_wheat": climatology}) == (
        pytest.approx(np.nan, nan_ok=True),
        0,
    )


def test_step_features_are_one_row_per_horizon_step():
    window = _window(horizon=6)
    fan = np.tile(np.linspace(1, 2, N_LEVELS)[:, None], (1, 6))
    rows = step_features(window, "winter_wheat", fan, fan + 0.5, fan, fan, (0.3, 2))
    assert rows.shape == (6, len(FEATURES))
    column = {name: rows[:, i] for i, name in enumerate(FEATURES)}
    assert np.allclose(column["lead"], [5, 10, 15, 20, 25, 30])
    assert np.allclose(column["anc_dep"], 0.5)
    assert np.allclose(column["memory"], 0.3) and np.allclose(column["memory_n"], 2)
    hot = [key for key in CROP_KEYS if column[f"is_{key}"][0] == 1.0]
    assert hot == ["winter_wheat"]


# -- forecaster ----------------------------------------------------------------------


def test_without_a_correction_it_is_the_anchored_climatology_and_never_calls_the_model():
    stub = _ConstantModel(0.0)
    forecaster = CropSeasonForecaster(_model(shift=None), stub)
    window = _window()

    result = forecaster.predict(window)

    expected = AnchoredClimatology(_climatology(), 20.0).predict(window)
    assert np.allclose(result, expected, equal_nan=True)
    assert stub.calls == 0
    assert not forecaster.corrects(window)


def test_the_correction_shifts_the_anchored_fan():
    window = _window()
    forecaster = CropSeasonForecaster(_model(shift=0.4), _ConstantModel(0.0))

    result = forecaster.predict(window)

    expected = AnchoredClimatology(_climatology(), 20.0).predict(window) + 0.4
    assert forecaster.corrects(window)
    assert np.allclose(result, expected)


def test_the_correction_is_for_lai_only():
    window = ForecastWindow(**{**_window().__dict__, "target_names": ("ndvi",)})
    profile = CropProfile(
        "winter_wheat", SeasonalClimatology({"ndvi": _climatology().tables["lai"]}), 20.0
    )
    model = CropSeasonModel({"winter_wheat": profile}, TreeEnsemble(5.0, []))
    stub = _ConstantModel(0.0)
    forecaster = CropSeasonForecaster(model, stub)
    assert not forecaster.corrects(window)
    expected = AnchoredClimatology(profile.climatology, 20.0).predict(window)
    assert np.allclose(forecaster.predict(window), expected)
    assert stub.calls == 0


def test_a_crop_without_a_calendar_goes_to_the_fallback():
    fallback = _ConstantModel(7.0)
    forecaster = CropSeasonForecaster(_model(shift=0.5), _ConstantModel(0.0), fallback)
    result = forecaster.predict_batch([_window(snar="999999")])[0]
    assert result is not None
    assert np.allclose(result, 7.0)


def test_mixed_batch_keeps_window_order():
    forecaster = CropSeasonForecaster(_model(shift=0.0), _ConstantModel(0.0), _ConstantModel(7.0))
    batch = [_window(snar="999999"), _window(), _window(snar="999999", horizon=4)]
    results = forecaster.predict_batch(batch)
    assert [r.shape[-1] for r in results if r is not None] == [8, 8, 4]
    assert np.allclose(results[0], 7.0) and not np.allclose(results[1], 7.0)


def test_model_round_trips_through_json(tmp_path):
    model = _model(shift=0.25)
    path = tmp_path / "model.json"
    model.save(path)
    loaded = CropSeasonModel.load(path)

    original = model.profiles["winter_wheat"]
    restored = loaded.profiles["winter_wheat"]
    assert loaded.correction is not None
    assert np.allclose(loaded.correction.predict(np.zeros((2, len(FEATURES)))), 0.25)
    assert restored.timescale_days == original.timescale_days
    assert np.allclose(
        restored.climatology.tables["lai"],
        original.climatology.tables["lai"],
        atol=1e-3,
        equal_nan=True,
    )


def test_unknown_format_is_refused():
    with pytest.raises(ValueError, match="format"):
        CropSeasonModel.from_dict({"format_version": 99, "profiles": {}})


def test_shipped_model_covers_the_main_crops_when_present():
    model = CropSeasonModel.load_default()
    if model is None:
        pytest.skip("no shipped model — run scripts/crop_backtest.py")
    for key in ("winter_wheat", "grain_maize", "soybean", "sugar_beet"):
        assert key in model.profiles
        assert "lai" in model.profiles[key].climatology.tables
    assert model.correction is not None, "the shipped model has no correction"


def test_lai_quantiles_never_go_below_zero():
    forecaster = CropSeasonForecaster(_model(shift=-5.0), _ConstantModel(0.0))
    assert (forecaster.predict(_window()) >= 0).all()


def test_off_season_gaps_are_filled_along_the_horizon_and_full_gaps_stay():
    from remote_sensing_crop_forecast.forecast.season_model import fill_gaps

    quantiles = np.array([[[1.0, 2.0, np.nan, np.nan], [np.nan, np.nan, np.nan, np.nan]]])
    filled = fill_gaps(quantiles)
    assert np.allclose(filled[0, 0], [1.0, 2.0, 2.0, 2.0])  # held flat at the end
    assert np.isnan(filled[0, 1]).all()  # nothing to fill from: still NaN
    assert np.isnan(quantiles[0, 0, 2])  # the input is not modified


def test_season_end_is_a_real_date_for_every_month():
    import dataclasses

    import pandas as pd

    from remote_sensing_crop_forecast.forecast.crops import CROP_CALENDARS

    base = CROP_CALENDARS["winter_wheat"]
    for month in range(1, 13):
        calendar = dataclasses.replace(base, horizon_end=(month, 15))
        pd.Timestamp(2024, *calendar.season_end)  # raises on 31 February
        pd.Timestamp(2025, *calendar.season_end)


# -- weather, soil and the band ------------------------------------------------------


def test_site_features_sum_the_season_and_take_the_last_state():
    from remote_sensing_crop_forecast.forecast.correction import SITE_COVARIATES, site_features

    window = _window(origin="2025-05-16")
    n = window.context_length
    timestamps = pd.DatetimeIndex(window.timestamps[:n])
    rows = np.full((len(SITE_COVARIATES), n), np.nan)
    rows[SITE_COVARIATES.index("gdd")] = 10.0
    rows[SITE_COVARIATES.index("geosphere_RR")] = 2.0
    rows[SITE_COVARIATES.index("soil_water_relative")] = np.linspace(1.0, 0.4, n)
    rows[SITE_COVARIATES.index("ebod_ackerwert")] = 4.0
    window = ForecastWindow(
        **{**window.__dict__, "past_context": rows, "past_covariate_names": SITE_COVARIATES}
    )

    site = site_features(window, "winter_wheat")

    since_october = int((timestamps >= pd.Timestamp("2024-10-01")).sum())
    assert site["gdd_season"] == pytest.approx(10.0 * since_october)
    assert site["rain_30"] == pytest.approx(
        2.0 * int((timestamps >= pd.Timestamp("2025-04-16")).sum())
    )
    assert site["swr_origin"] == pytest.approx(0.4)
    assert site["ebod_ackerwert"] == 4.0
    assert np.isnan(site["deficit_origin"])  # not carried: NaN, not 0
    assert site["lat"] == pytest.approx(48.2)


def test_a_window_without_covariates_has_nan_site_features():
    from remote_sensing_crop_forecast.forecast.correction import SITE_FEATURES, site_features

    site = site_features(_window(), "winter_wheat")
    assert set(site) == set(SITE_FEATURES)
    assert all(np.isnan(v) for k, v in site.items() if k not in ("lat", "lon"))


def test_the_band_scale_widens_around_the_corrected_median():
    from remote_sensing_crop_forecast.forecast.correction import apply_correction

    fan = np.tile(np.linspace(-1, 1, N_LEVELS)[:, None], (1, 3)) + 2.0
    out = apply_correction(fan, np.array([0.5, 0.5, np.nan]), band_scale=2.0)
    assert np.allclose(out[MEDIAN_INDEX], [2.5, 2.5, 2.0])
    assert np.allclose(out[-1] - out[0], 2 * (fan[-1] - fan[0]))


def test_band_scales_reach_the_target_coverage_per_crop():
    from remote_sensing_crop_forecast.forecast.correction import fit_band_scales

    rng = np.random.default_rng(0)
    n = 4000
    fan = np.tile(np.linspace(-1, 1, N_LEVELS), (n, 1))  # 10-90 % band of +-1
    narrow = rng.normal(0, 0.5, n)  # +-1 already holds ~95 %
    wide = rng.normal(0, 1.5, n)  # needs ~1.9x
    crops = np.array(["a"] * n + ["b"] * n)
    scales = fit_band_scales(
        crops, np.concatenate([narrow, wide]), np.vstack([fan, fan]), np.zeros(2 * n)
    )
    assert scales["a"] == pytest.approx(0.8)
    assert 1.8 <= scales["b"] <= 2.05


def test_band_scales_round_trip_and_apply(tmp_path):
    model = _model(shift=0.0)
    model.band_scales = {"winter_wheat": 1.5}
    path = tmp_path / "model.json"
    model.save(path)
    loaded = CropSeasonModel.load(path)
    assert loaded.band_scales == {"winter_wheat": 1.5}

    window = _window()
    # The JSON rounds the calendar to three decimals: compare with what was loaded.
    anchored = AnchoredClimatology(loaded.profiles["winter_wheat"].climatology, 20.0).predict(
        window
    )[0]
    result = CropSeasonForecaster(loaded, _ConstantModel(0.0)).predict(window)[0]
    assert np.allclose(result[MEDIAN_INDEX], anchored[MEDIAN_INDEX])
    assert np.allclose(result[-1] - result[0], 1.5 * (anchored[-1] - anchored[0]))


# -- phenology -------------------------------------------------------------------------


def test_the_temperature_response_is_zero_outside_and_one_at_the_optimum():
    from remote_sensing_crop_forecast.forecast.phenology import beta_response

    r = beta_response(np.array([-5.0, 0.0, 27.5, 40.0, 45.0, np.nan]), 0.0, 27.5, 40.0)
    assert r[:5] == pytest.approx([0.0, 0.0, 1.0, 0.0, 0.0])
    assert np.isnan(r[5])


def test_days_are_longer_in_june_than_in_december():
    from remote_sensing_crop_forecast.forecast.phenology import day_length

    june, december = day_length(48.2, np.array([172, 355]))
    assert 16.0 < june < 18.0
    assert 8.0 < december < 10.0


def test_a_warmer_season_runs_ahead_of_its_earlier_ones():
    from remote_sensing_crop_forecast.forecast.phenology import development_anomaly

    timestamps = pd.date_range("2018-09-01", "2025-05-16", freq="5D")
    base = 10 - 10 * np.cos(2 * np.pi * (timestamps.dayofyear.to_numpy() - 15) / 365)
    warm = np.where(timestamps >= pd.Timestamp("2024-10-01"), base + 2.0, base)
    origin = pd.Timestamp(timestamps[-1])

    def anomaly(mean: np.ndarray, crop: str) -> float:
        temperature = np.vstack([mean - 5, mean, mean + 5])
        return development_anomaly(timestamps, temperature, crop, 48.2, origin)

    # the 5-day grid falls on other dates each year: a unit or two of noise, of ~100
    assert anomaly(base, "winter_wheat") == pytest.approx(0.0, abs=3.0)
    assert anomaly(warm, "winter_wheat") > 5.0
    assert anomaly(warm, "grain_maize") > 0.0
    assert np.isnan(anomaly(warm, "not_a_crop"))


# -- optional feature groups (v2) -------------------------------------------------------


def test_the_forecaster_computes_the_groups_its_correction_was_fitted_with():
    from remote_sensing_crop_forecast.forecast import correction
    from remote_sensing_crop_forecast.forecast.correction import (
        FeatureGroup,
        feature_names,
        register_group,
    )

    register_group(FeatureGroup("toy_crop", ("toy_crop",), lambda w, crop: {"toy_crop": len(crop)}))
    try:
        names = feature_names(("toy_crop",))
        stump = {  # len("winter_wheat") = 12: at or below 12.5 goes left, +0.3
            "feature": np.array([names.index("toy_crop"), 0, 0]),
            "threshold": np.array([12.5, 0.0, 0.0]),
            "missing_left": np.array([False, False, False]),
            "left": np.array([1, 0, 0]),
            "right": np.array([2, 0, 0]),
            "leaf": np.array([False, True, True]),
            "value": np.array([0.0, 0.3, -9.0]),
        }
        profile = CropProfile("winter_wheat", _climatology(), 20.0)
        ensemble = TreeEnsemble(0.0, [stump], names, ("toy_crop",))
        model = CropSeasonModel({"winter_wheat": profile}, ensemble)
        window = _window()

        result = CropSeasonForecaster(model, _ConstantModel(0.0)).predict(window)

        expected = AnchoredClimatology(_climatology(), 20.0).predict(window) + 0.3
        assert np.allclose(result, expected)
    finally:
        correction.FEATURE_GROUPS.pop("toy_crop", None)


# -- per-crop corrections (v2) ----------------------------------------------------------


def test_a_crop_specific_correction_replaces_the_shared_one_for_its_crop_only():
    profiles = {
        "winter_wheat": CropProfile("winter_wheat", _climatology(), 20.0),
        "winter_barley": CropProfile("winter_barley", _climatology(), 20.0),
    }
    model = CropSeasonModel(
        profiles, TreeEnsemble(0.1, []), crop_corrections={"winter_wheat": TreeEnsemble(0.4, [])}
    )
    forecaster = CropSeasonForecaster(model, _ConstantModel(0.0))
    wheat, barley = _window(snar="138"), _window(snar="110")
    anchored = AnchoredClimatology(_climatology(), 20.0)

    assert np.allclose(forecaster.predict(wheat), anchored.predict(wheat) + 0.4)
    assert np.allclose(forecaster.predict(barley), anchored.predict(barley) + 0.1)


def test_crop_corrections_round_trip_and_a_v1_file_has_none(tmp_path):
    profile = CropProfile("winter_wheat", _climatology(), 20.0)
    model = CropSeasonModel(
        {"winter_wheat": profile},
        TreeEnsemble(0.1, []),
        crop_corrections={"winter_wheat": TreeEnsemble(0.4, [])},
    )
    model.save(tmp_path / "m.json")
    loaded = CropSeasonModel.load(tmp_path / "m.json")
    assert loaded.correction_for("winter_wheat").baseline == 0.4
    assert loaded.correction_for("winter_barley").baseline == 0.1

    plain = CropSeasonModel({"winter_wheat": profile}, TreeEnsemble(0.1, []))
    assert "crop_corrections" not in plain.to_dict()
    assert CropSeasonModel.from_dict(plain.to_dict()).crop_corrections == {}


# -- band scales per lead (v2) ----------------------------------------------------------


def test_band_scales_per_lead_widen_only_the_leads_that_need_it():
    from remote_sensing_crop_forecast.forecast.correction import LEAD_EDGES, fit_band_scales

    rng = np.random.default_rng(0)
    n = 4000
    fan = np.tile(np.linspace(-1, 1, N_LEVELS), (2 * n, 1))
    early = rng.normal(0, 0.5, n)  # short leads: the band is wide enough
    late = rng.normal(0, 1.5, n)  # long leads: it needs ~1.9x
    leads = np.concatenate([np.full(n, 10.0), np.full(n, 100.0)])
    scales = fit_band_scales(
        np.array(["a"] * 2 * n),
        np.concatenate([early, late]),
        fan,
        np.zeros(2 * n),
        leads=leads,
    )
    assert len(scales["a"]) == len(LEAD_EDGES) + 1
    assert scales["a"][0] == pytest.approx(0.8)
    assert 1.8 <= scales["a"][-1] <= 2.05


def test_band_scales_per_lead_round_trip_and_apply_by_step(tmp_path):
    from remote_sensing_crop_forecast.forecast.correction import LEAD_EDGES

    model = _model(shift=0.0)
    per_lead = [1.0] + [2.0] * len(LEAD_EDGES)
    model.band_scales = {"winter_wheat": per_lead}
    model.save(tmp_path / "model.json")
    loaded = CropSeasonModel.load(tmp_path / "model.json")
    assert loaded.band_scales == {"winter_wheat": per_lead}

    window = _window(horizon=10)  # 5-day steps: leads 5 .. 50 days
    anchored = AnchoredClimatology(loaded.profiles["winter_wheat"].climatology, 20.0).predict(
        window
    )[0]
    result = CropSeasonForecaster(loaded, _ConstantModel(0.0)).predict(window)[0]
    width, usual = result[-1] - result[0], anchored[-1] - anchored[0]
    leads = 5 * np.arange(1, 11)
    assert np.allclose(width[leads <= LEAD_EDGES[0]], usual[leads <= LEAD_EDGES[0]])
    assert np.allclose(width[leads > LEAD_EDGES[0]], 2 * usual[leads > LEAD_EDGES[0]])


# -- a band split at the median (v3, T3) -------------------------------------------------


def _skewed(n: int, below: float, above: float, seed: int = 0) -> np.ndarray:
    """Errors around the median that spread `below` and `above` it, in standard units."""
    z = np.random.default_rng(seed).normal(0, 1, n)
    return np.where(z < 0, below * z, above * z)


def test_a_split_band_widens_each_side_until_it_holds_its_tail():
    """A split band keeps 10 % of the truths below its lower edge and 10 % above its
    upper one: a skewed error widens only the side it spills over."""
    from remote_sensing_crop_forecast.forecast.correction import fit_band_scales

    n = 8000
    fan = np.tile(np.linspace(-1, 1, N_LEVELS), (n, 1))  # 10-90 % band of +-1
    truth = _skewed(n, below=1.0, above=2.0)  # needs ~1.28 below, ~2.56 above
    scales = fit_band_scales(np.array(["a"] * n), truth, fan, np.zeros(n), split=True)

    lower, upper = scales["a"]["lower"], scales["a"]["upper"]
    assert 1.2 <= lower <= 1.4
    assert 2.45 <= upper <= 2.7
    assert np.mean(truth < -lower) <= 0.1 and np.mean(truth > upper) <= 0.1


def test_a_split_band_per_lead_has_both_sides_per_bucket():
    from remote_sensing_crop_forecast.forecast.correction import LEAD_EDGES, fit_band_scales

    n = 4000
    fan = np.tile(np.linspace(-1, 1, N_LEVELS), (2 * n, 1))
    truth = np.concatenate([_skewed(n, 0.5, 0.5), _skewed(n, 1.0, 2.0, seed=1)])
    leads = np.concatenate([np.full(n, 10.0), np.full(n, 100.0)])
    scales = fit_band_scales(
        np.array(["a"] * 2 * n), truth, fan, np.zeros(2 * n), leads=leads, split=True
    )
    assert len(scales["a"]["lower"]) == len(scales["a"]["upper"]) == len(LEAD_EDGES) + 1
    assert scales["a"]["upper"][0] == pytest.approx(0.8)
    assert scales["a"]["upper"][-1] > 2 * scales["a"]["lower"][0]


def test_a_split_band_round_trips_and_widens_each_side_by_its_own_scale(tmp_path):
    plain = _model(shift=0.0)
    split = {"winter_wheat": {"lower": 1.0, "upper": 2.0}}
    model = CropSeasonModel(plain.profiles, plain.correction, split)
    model.save(tmp_path / "model.json")
    loaded = CropSeasonModel.load(tmp_path / "model.json")
    assert loaded.band_scales == {"winter_wheat": {"lower": 1.0, "upper": 2.0}}
    assert loaded.band_method == "per_crop_split"

    window = _window()
    anchored = AnchoredClimatology(loaded.profiles["winter_wheat"].climatology, 20.0).predict(
        window
    )[0]
    result = CropSeasonForecaster(loaded, _ConstantModel(0.0)).predict(window)[0]
    median = anchored[MEDIAN_INDEX]
    assert np.allclose(result[MEDIAN_INDEX], median)
    assert np.allclose(median - result[0], median - anchored[0])
    assert np.allclose(result[-1] - median, 2 * (anchored[-1] - median))


def test_a_split_band_per_lead_is_recorded_as_that_band_method():
    from remote_sensing_crop_forecast.forecast.correction import LEAD_EDGES

    sides = [1.0] * (len(LEAD_EDGES) + 1)
    model = CropSeasonModel(
        _model().profiles, TreeEnsemble(0.0, []), {"winter_wheat": {"lower": sides, "upper": sides}}
    )
    payload = model.to_dict()
    assert payload["band_method"] == "per_crop_lead_split"
    payload.pop("band_method")
    assert CropSeasonModel.from_dict(payload).band_method == "per_crop_lead_split"


# -- the model file records how it was fitted (v3) ---------------------------------------


def test_an_all_origins_model_file_round_trips_its_fitting(tmp_path):
    model = CropSeasonModel(_model(shift=0.25).profiles, TreeEnsemble(0.25, []), origins="all")
    model.save(tmp_path / "model.json")
    loaded = CropSeasonModel.load(tmp_path / "model.json")
    assert loaded.origins == "all"
    assert loaded.band_method == "per_crop"


def test_a_v2_model_file_loads_as_named_origins_and_predicts_as_before():
    """A v2 file carries neither key: it was fitted on the three named origins, its
    band scales are one per crop, and its forecasts do not change."""
    v2 = _model(shift=0.25)
    v2.band_scales = {"winter_wheat": 1.0}
    payload = v2.to_dict()
    payload.pop("origins", None)
    payload.pop("band_method", None)

    loaded = CropSeasonModel.from_dict(payload)
    assert loaded.origins == "named"
    assert loaded.band_method == "per_crop"

    window = _window()
    profile = loaded.profiles["winter_wheat"]
    anchored = AnchoredClimatology(profile.climatology, profile.timescale_days).predict(window)
    result = CropSeasonForecaster(loaded, _ConstantModel(0.0)).predict(window)
    assert np.allclose(result[0, MEDIAN_INDEX], anchored[0, MEDIAN_INDEX] + 0.25, atol=1e-3)


def test_band_scales_per_lead_are_recorded_as_that_band_method():
    from remote_sensing_crop_forecast.forecast.correction import LEAD_EDGES

    per_lead = {"winter_wheat": [1.0] * (len(LEAD_EDGES) + 1)}
    model = CropSeasonModel(_model().profiles, TreeEnsemble(0.0, []), per_lead)
    payload = model.to_dict()
    payload.pop("band_method")
    assert CropSeasonModel.from_dict(payload).band_method == "per_crop_lead"


# -- the crop adapter on TiRex-2 (v3, T15) -----------------------------------------------


class _AdaptableModel(_ConstantModel):
    """A residual model that hands out an adapted copy of itself per crop."""

    def __init__(self, value: float, adapted_value: float) -> None:
        super().__init__(value)
        self.adapted_value = adapted_value
        self.asked: list[tuple[object, str]] = []

    def adapted(self, payload: object, crop: str) -> _ConstantModel:
        self.asked.append((payload, crop))
        return _ConstantModel(self.adapted_value)


def _departure_model(adapter: dict | None) -> CropSeasonModel:
    """A correction that adds 0.7 where TiRex-2's departure forecast is above 0.5."""
    profile = CropProfile("winter_wheat", _climatology(), 20.0)
    tree = _stump("resid_dep", 0.5, 0.0, 0.7, missing_left=True)
    return CropSeasonModel({"winter_wheat": profile}, TreeEnsemble(0.0, [tree]), adapter=adapter)


def test_with_an_adapter_the_departure_forecast_comes_from_the_adapted_model():
    window = _window()
    anchored = AnchoredClimatology(_climatology(), 20.0).predict(window)
    payload = {"kind": "crop_residual_head", "crops": ["winter_wheat"]}

    plain = _AdaptableModel(0.0, adapted_value=1.0)
    without = CropSeasonForecaster(_departure_model(None), plain).predict(window)
    adaptable = _AdaptableModel(0.0, adapted_value=1.0)
    adapted = CropSeasonForecaster(_departure_model(payload), adaptable).predict(window)

    assert np.allclose(without, anchored)
    assert plain.asked == []
    assert np.allclose(adapted, anchored + 0.7)
    assert adaptable.asked == [(payload, "winter_wheat")]


def test_the_adapter_round_trips_and_a_v2_file_has_none(tmp_path):
    payload = {"kind": "crop_residual_head", "crops": ["winter_wheat"], "weights": {"w": [1.5]}}
    _departure_model(payload).save(tmp_path / "m.json")

    assert CropSeasonModel.load(tmp_path / "m.json").adapter == payload
    plain = _departure_model(None).to_dict()
    assert "adapter" not in plain
    assert CropSeasonModel.from_dict(plain).adapter is None
