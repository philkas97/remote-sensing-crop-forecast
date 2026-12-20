"""The backtest harness.

Its job is to make comparisons fair, so these tests are mostly about fairness: that
baselines always appear, that a broken forecaster degrades instead of taking the run
down, and that the summaries aggregate along the axes that make the numbers mean
something.
"""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from remote_sensing_crop_forecast.forecast.baselines import LastValue
from remote_sensing_crop_forecast.forecast.crop_cycle import cycle_bounds, season_bounds
from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow
from remote_sensing_crop_forecast.forecast.evaluate import (
    backtest,
    collect_point_year_windows,
    score_forecaster,
    skill_vs_baseline,
    summarise,
    summarise_by_phase,
)
from remote_sensing_crop_forecast.forecast.features import FeatureSpec
from remote_sensing_crop_forecast.forecast.metrics import QUANTILE_LEVELS


def _window(
    context: np.ndarray,
    horizon: np.ndarray,
    crop: str = "KÖRNERMAIS",
) -> ForecastWindow:
    total = context.shape[1] + horizon.shape[1]
    return ForecastWindow(
        target_context=context,
        target_horizon=horizon,
        past_context=None,
        future_full=None,
        target_names=("lai",),
        timestamps=pd.date_range("2024-04-01", periods=total, freq="5D"),
        observed_context=np.ones(context.shape[1]),
        observed_horizon=np.isfinite(horizon[0]).astype(float),
        latitude=48.2,
        longitude=16.7,
        crop_name=crop,
    )


class _Perfect:
    """Predicts the truth exactly — the upper bound any harness must show as best."""

    name = "oracle"

    def __init__(self, truth: np.ndarray) -> None:
        self.truth = truth

    def predict(self, window: ForecastWindow) -> np.ndarray:
        return np.repeat(self.truth[:, None, :], len(QUANTILE_LEVELS), axis=1)


class _Broken:
    name = "broken"

    def predict(self, window: ForecastWindow) -> np.ndarray:
        raise RuntimeError("model exploded")


#: The first window turns over at the seasonal peak, deliberately: a horizon that
#: continues the context's straight line would let linear_trend score a perfect zero
#: too, and the oracle test would then be comparing ties rather than ranking models.
WINDOWS = [
    _window(np.array([[1.0, 2.0, 3.0, 4.0]]), np.array([[4.5, 4.2]])),
    _window(np.array([[2.0, 2.0, 2.0, 2.0]]), np.array([[2.0, 2.0]])),
]

PEAK_TRUTH = np.array([[4.5, 4.2]])


def test_score_forecaster_emits_one_row_per_window_and_target():
    frame = score_forecaster(LastValue(), WINDOWS)
    assert len(frame) == len(WINDOWS)
    assert set(frame["target"]) == {"lai"}


def test_score_forecaster_records_context_for_stratification():
    frame = score_forecaster(LastValue(), WINDOWS)
    assert {"model", "target", "start", "crop", "phase", "lat", "lon"} <= set(frame.columns)


def test_a_broken_forecaster_does_not_take_down_the_run():
    """A backtest is a long job; one model failing must not lose the others' results."""
    frame = score_forecaster(_Broken(), WINDOWS)
    assert frame.empty


def test_backtest_always_includes_the_baselines():
    """The guarantee that stops a model being reported without a reference."""
    results = backtest(WINDOWS, forecasters=[])
    assert {"last_value", "context_mean", "linear_trend"} <= set(results["model"])


def test_backtest_baselines_can_be_disabled_only_explicitly():
    results = backtest(WINDOWS, forecasters=[LastValue()], include_baselines=False)
    assert set(results["model"]) == {"last_value"}


def test_an_oracle_beats_every_baseline():
    oracle = _Perfect(PEAK_TRUTH)
    results = backtest([WINDOWS[0]], forecasters=[oracle])
    summary = summarise(results)
    best = summary.sort_values("mae").iloc[0]
    assert best["model"] == "oracle"
    assert best["mae"] == pytest.approx(0.0)


def test_summarise_sorts_best_first_within_each_target():
    summary = summarise(backtest(WINDOWS, forecasters=[_Perfect(PEAK_TRUTH)]))
    for _, group in summary.groupby("target"):
        assert group["mae"].is_monotonic_increasing


def test_summarise_reports_median_alongside_mean():
    """A few windows crossing the seasonal turning point drag the mean around, so the
    median has to be visible next to it."""
    summary = summarise(backtest(WINDOWS, forecasters=[]))
    assert {"mae", "mae_median", "n_windows"} <= set(summary.columns)


def test_summarise_by_phase_splits_the_aggregate():
    results = backtest(WINDOWS, forecasters=[])
    by_phase = summarise_by_phase(results)
    assert "phase" in by_phase.columns
    assert by_phase["n"].sum() == len(results)


def test_skill_is_positive_when_a_model_beats_the_baseline():
    results = backtest([WINDOWS[0]], forecasters=[_Perfect(PEAK_TRUTH)])
    skill = skill_vs_baseline(summarise(results))
    oracle = skill[skill["model"] == "oracle"].iloc[0]
    assert oracle["skill_pct"] == pytest.approx(100.0)


def test_skill_excludes_the_baseline_from_its_own_comparison():
    skill = skill_vs_baseline(summarise(backtest(WINDOWS, forecasters=[])))
    assert "last_value" not in set(skill["model"])


def test_empty_inputs_produce_empty_frames_rather_than_errors():
    assert backtest([], forecasters=[]).empty
    assert summarise(pd.DataFrame()).empty
    assert summarise_by_phase(pd.DataFrame()).empty
    assert skill_vs_baseline(pd.DataFrame()).empty


def test_windows_with_no_observed_horizon_score_as_nan_not_zero():
    """A fully clouded horizon has nothing to score; reporting 0 error would be a lie."""
    blind = _window(np.array([[1.0, 2.0, 3.0]]), np.array([[np.nan, np.nan]]))
    frame = score_forecaster(LastValue(), [blind])
    assert np.isnan(frame["mae"].iloc[0])
    assert frame["n_scored"].iloc[0] == 0


def test_phase_labels_are_from_the_known_vocabulary():
    frame = score_forecaster(LastValue(), WINDOWS)
    assert set(frame["phase"]) <= {"green_up", "stable", "senescence", "unobserved", "unknown"}


def test_growth_phase_classification_matches_the_curve_shape():
    rising = _window(np.array([[0.2, 0.4, 0.8, 1.2]]), np.array([[3.0, 4.0]]))
    falling = _window(np.array([[4.0, 3.8, 3.5, 3.2]]), np.array([[1.0, 0.5]]))
    flat = _window(np.array([[3.0, 3.0, 3.0, 3.0]]), np.array([[3.0, 3.0]]))
    assert rising.phase == "green_up"
    assert falling.phase == "senescence"
    assert flat.phase == "stable"


# --- which calendar a point-season is fetched over --------------------------------


class _RecordingCollector:
    """Stands in for `PointCollector`, recording the date range it was asked for.

    The point of these tests is which calendar the fetch requests, not what comes
    back — and the requested dates are the cache key, so getting them wrong turns a
    cache-only sweep into thousands of live fetches.
    """

    queries: ClassVar[list[tuple[float, float, object, object]]] = []

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def collect(self, query, **_kwargs):
        type(self).queries.append((query.lat, query.lon, query.start, query.end))
        return SimpleNamespace(errors={}, crops=[], radar=[], observations=[], weather=[])


@pytest.fixture
def recorded(monkeypatch):
    _RecordingCollector.queries = []
    monkeypatch.setattr(
        "remote_sensing_crop_forecast.forecast.evaluate.PointCollector", _RecordingCollector
    )
    monkeypatch.setattr(
        "remote_sensing_crop_forecast.forecast.evaluate.build_windows", lambda *a, **k: []
    )
    return _RecordingCollector


def test_the_calendar_season_is_still_the_default(recorded):
    collect_point_year_windows([(48.2, 16.7, 2024)], FeatureSpec())
    _lat, _lon, start, end = recorded.queries[0]
    assert (start, end) == season_bounds(2024, FeatureSpec().season)


def test_a_winter_crop_is_fetched_from_the_previous_autumn_with_cycle_bounds(recorded):
    collect_point_year_windows(
        [(48.2, 16.7, 2024)],
        FeatureSpec(),
        crop_by_point_year={(48.2, 16.7, 2024): ("winter_cereal", "110")},
    )
    _lat, _lon, start, end = recorded.queries[0]
    # The whole reason the flag exists: 1 March would miss the autumn establishment
    # *and* miss the cache the --cycle collection wrote.
    assert (start, end) == cycle_bounds(2024, "winter_cereal", "110")
    assert start == date(2023, 8, 1)


def test_a_spring_crop_asks_for_the_same_dates_either_way(recorded):
    """Byte-identical, so turning the flag on cannot invalidate a spring crop's cache."""
    collect_point_year_windows(
        [(48.2, 16.7, 2024)],
        FeatureSpec(),
        crop_by_point_year={(48.2, 16.7, 2024): ("maize", "105")},
    )
    assert recorded.queries[0][2:] == season_bounds(2024, FeatureSpec().season)


def test_a_point_year_missing_from_the_mapping_falls_back_to_the_season(recorded):
    collect_point_year_windows(
        [(48.2, 16.7, 2024)],
        FeatureSpec(),
        crop_by_point_year={(1.0, 2.0, 2024): ("winter_cereal", "110")},
    )
    assert recorded.queries[0][2:] == season_bounds(2024, FeatureSpec().season)


# --- the v3 site path -------------------------------------------------------------
#
# `load_site_windows` reads assembled frames rather than fetching, and cuts each site
# per harvest year so a rotation can be scored against the crop that was actually in
# the ground. The two things worth pinning are that the cut carries its own year's
# crop, and that the autumn shared by two consecutive cuts is not counted twice.


def _site_frame(start: str, periods: int) -> pd.DataFrame:
    index = pd.date_range(start, periods=periods, freq="5D")
    ramp = np.linspace(0.2, 4.0, periods)
    return pd.DataFrame({"lai": ramp, "observed": np.ones(periods)}, index=index)


def _site(**overrides: object) -> object:
    base = dict(
        site_id="abc123",
        lat=48.2,
        lon=16.7,
        stratum="sites",
        reference_year=2024,
        crop_by_year={2023: "105", 2024: "138"},
        crop_names={2023: "KÖRNERMAIS", 2024: "WINTERWEICHWEIZEN"},
    )
    base.update(overrides)
    from remote_sensing_crop_forecast.sampling import SampleSite

    return SampleSite(**base)


def _site_spec() -> FeatureSpec:
    return FeatureSpec(
        freq="5D", targets=("lai",), context_length=4, horizon=2, min_observed_fraction=0.0
    )


def test_load_site_windows_labels_each_cut_with_that_years_crop(tmp_path):
    from remote_sensing_crop_forecast.forecast.evaluate import load_site_windows

    series = tmp_path / "series"
    series.mkdir()
    _site_frame("2022-08-01", 200).to_csv(series / "abc123.csv.gz", index_label="date")

    windows = load_site_windows(series, [_site()], _site_spec(), stride=4)

    crops = {w.crop_name for w in windows}
    assert crops <= {"KÖRNERMAIS", "WINTERWEICHWEIZEN"}
    assert len(crops) == 2, "both harvest years should contribute windows"


def test_load_site_windows_counts_the_shared_autumn_once(tmp_path):
    """2023's cut ends in December 2023 and 2024's opens in August 2023.

    Every window starting in that overlap exists in both cuts. Scoring both would
    count the same reflectance twice and label one of the copies with a crop that was
    not standing.
    """
    from remote_sensing_crop_forecast.forecast.evaluate import load_site_windows

    series = tmp_path / "series"
    series.mkdir()
    _site_frame("2022-08-01", 200).to_csv(series / "abc123.csv.gz", index_label="date")

    windows = load_site_windows(series, [_site()], _site_spec(), stride=1)

    starts = [w.timestamps[0] for w in windows]
    assert len(starts) == len(set(starts))


def test_load_site_windows_skips_a_site_with_no_series_on_disk(tmp_path):
    from remote_sensing_crop_forecast.forecast.evaluate import load_site_windows

    series = tmp_path / "series"
    series.mkdir()

    assert load_site_windows(series, [_site()], _site_spec()) == []


def test_load_site_windows_honours_the_year_filter(tmp_path):
    from remote_sensing_crop_forecast.forecast.evaluate import load_site_windows

    series = tmp_path / "series"
    series.mkdir()
    _site_frame("2022-08-01", 200).to_csv(series / "abc123.csv.gz", index_label="date")

    windows = load_site_windows(series, [_site()], _site_spec(), years=[2024], stride=4)

    assert windows
    assert {w.crop_name for w in windows} == {"WINTERWEICHWEIZEN"}


# --- calendar-anchored site loading ----------------------------------------------


def _write_site_series(directory, site_id: str) -> None:
    index = pd.date_range("2020-01-01", "2026-08-31", freq="5D")
    day_of_year = index.dayofyear.to_numpy(dtype=float)
    curve = np.clip(np.sin(np.pi * (day_of_year - 60) / 160), 0.0, None)
    frame = pd.DataFrame(
        {"site_id": site_id, "lai": 0.2 + 5.0 * curve, "observed": 1.0},
        index=index,
    )
    frame.to_csv(directory / f"{site_id}.csv.gz", index_label="date")


def _wheat_site(site_id: str, crops: dict[int, str]):
    from remote_sensing_crop_forecast.sampling import SampleSite

    return SampleSite(
        site_id=site_id,
        lat=48.2,
        lon=16.7,
        stratum="wheat",
        reference_year=2025,
        reference_group="winter_cereal",
        crop_by_year=crops,
    )


ORIGINS = [("apr15", (4, 15)), ("jun15", (6, 15))]
ORIGIN_SPEC = FeatureSpec(
    targets=("lai",),
    past_covariates=(),
    future_covariates=(),
    context_length=100,
    horizon=1,
    interpolate_targets=False,
)


def test_origin_loader_scores_only_the_years_carrying_the_wanted_crop(tmp_path):
    """A site rotates. Scoring its maize years in a winter-wheat study would report
    a number about a different crop under the wheat heading."""
    from remote_sensing_crop_forecast.forecast.evaluate import load_origin_windows

    _write_site_series(tmp_path, "site-a")
    site = _wheat_site("site-a", {2025: "138", 2026: "105"})

    windows = load_origin_windows(
        tmp_path,
        [site],
        ORIGIN_SPEC,
        years=[2025, 2026],
        origins=ORIGINS,
        horizon_end=(7, 31),
        snar_codes=["138"],
    )

    assert {w.snar_code for w in windows} == {"138"}
    assert {w.timestamps[w.context_length].year for w in windows} == {2025}
    assert sorted(w.label for w in windows) == ["apr15", "jun15"]


def test_origin_loader_takes_every_wanted_year_of_a_site(tmp_path):
    from remote_sensing_crop_forecast.forecast.evaluate import load_origin_windows

    _write_site_series(tmp_path, "site-b")
    site = _wheat_site("site-b", {2025: "138", 2026: "138"})

    windows = load_origin_windows(
        tmp_path,
        [site],
        ORIGIN_SPEC,
        years=[2025, 2026],
        origins=ORIGINS,
        horizon_end=(7, 31),
        snar_codes=["138"],
    )

    assert len(windows) == 4
    assert {w.timestamps[w.context_length].year for w in windows} == {2025, 2026}


def test_origin_loader_skips_a_site_with_no_series_on_disk(tmp_path):
    from remote_sensing_crop_forecast.forecast.evaluate import load_origin_windows

    site = _wheat_site("missing", {2025: "138"})
    windows = load_origin_windows(
        tmp_path,
        [site],
        ORIGIN_SPEC,
        years=[2025],
        origins=ORIGINS,
        horizon_end=(7, 31),
        snar_codes=["138"],
    )
    assert windows == []


def test_score_rows_carry_the_origin_and_its_horizon_length(tmp_path):
    """The two columns the report groups on: without them the April and June
    forecasts collapse into one average of two different questions."""
    from remote_sensing_crop_forecast.forecast.evaluate import load_origin_windows

    _write_site_series(tmp_path, "site-c")
    site = _wheat_site("site-c", {2025: "138"})
    windows = load_origin_windows(
        tmp_path,
        [site],
        ORIGIN_SPEC,
        years=[2025],
        origins=ORIGINS,
        horizon_end=(7, 31),
        snar_codes=["138"],
    )

    frame = score_forecaster(LastValue(), windows)
    assert {"label", "origin", "horizon_steps"} <= set(frame.columns)
    by_label = frame.set_index("label")["horizon_steps"].to_dict()
    assert by_label["apr15"] > by_label["jun15"]


def test_crop_curves_take_only_the_wanted_crop_years_and_observed_steps(tmp_path):
    """A climatology fitted on interpolated values or on the maize years of a wheat
    site would describe the filler or the wrong crop."""
    from remote_sensing_crop_forecast.forecast.evaluate import load_crop_curves

    _write_site_series(tmp_path, "site-d")
    path = tmp_path / "site-d.csv.gz"
    frame = pd.read_csv(path, index_col="date", parse_dates=True)
    frame.loc["2023-05-01":"2023-05-31", "observed"] = 0.0
    frame.to_csv(path, index_label="date")
    site = _wheat_site("site-d", {2022: "105", 2023: "138", 2024: "138"})

    curves = load_crop_curves(tmp_path, [site], years=[2022, 2023], snar_codes=["138"])

    assert len(curves["lai"]) == 1
    curve = curves["lai"][0]
    assert curve.index.min() >= pd.Timestamp(2022, 10, 1)
    assert curve.index.max() <= pd.Timestamp(2023, 8, 31)
    assert curve.loc["2023-05-01":"2023-05-31"].isna().all()
    assert curve.loc["2023-06-01":"2023-06-30"].notna().all()


# --- forecasts from any day (v3) ---------------------------------------------------


def _all_origin_windows(tmp_path, every_step: bool):
    from remote_sensing_crop_forecast.forecast.evaluate import load_origin_windows

    _write_site_series(tmp_path, "site-e")
    site = _wheat_site("site-e", {2025: "138"})
    return load_origin_windows(
        tmp_path,
        [site],
        ORIGIN_SPEC,
        years=[2025],
        origins=ORIGINS,
        horizon_end=(7, 31),
        snar_codes=["138"],
        every_step=every_step,
    )


def test_every_step_puts_an_origin_on_each_grid_step_from_the_first_named_one(tmp_path):
    """A field's state is wanted every week, not on three dates: every 5-day step
    from the crop's first origin until the last step before the season end."""
    windows = _all_origin_windows(tmp_path, every_step=True)

    origins = [w.timestamps[w.context_length] for w in windows]
    assert set(np.diff(origins)) == {pd.Timedelta(days=5)}
    # The series' grid starts on 2020-01-01: 2025-04-19 is its first step on or after
    # 15 April, 2025-07-28 its last step up to the end of July.
    assert origins[0] == pd.Timestamp("2025-04-19")
    assert origins[-1] == pd.Timestamp("2025-07-28")
    assert len(windows) == 21
    assert [w.horizon for w in windows] == list(range(21, 0, -1))


def test_every_step_keeps_the_named_origins_as_they_were(tmp_path):
    """The named origins stay reporting dates: same label, same origin, same
    horizon as before, so v2's old forecast dates pair with them."""
    named = _all_origin_windows(tmp_path, every_step=False)
    every = _all_origin_windows(tmp_path, every_step=True)

    by_label = {w.label: w for w in every}
    assert len(named) == 2
    for window in named:
        twin = by_label[window.label]
        assert twin.timestamps.equals(window.timestamps)
        assert np.array_equal(twin.target_horizon, window.target_horizon)


def _scored(errors: dict[tuple[str, int], float], labels=("apr15", "apr15+5", "may15")):
    """Score rows as `crop_backtest.py` writes them: one per window, MAE `errors`
    per (crop, site), every site scored in 2024 and 2025 at each of `labels`."""
    rows = []
    for (crop, site), error in errors.items():
        for season in (2024, 2025):
            for step, label in enumerate(labels):
                rows.append(
                    {
                        "crop_key": crop,
                        "lat": 48.0 + site / 100,
                        "lon": 16.0,
                        "label": label,
                        "origin": f"{season}-04-{15 + 5 * step}",
                        "mae": error,
                        "crps": error / 2,
                        "coverage_80": 0.8,
                    }
                )
    return pd.DataFrame(rows)


def test_paired_comparison_reports_the_gain_pooled_and_per_crop():
    from remote_sensing_crop_forecast.forecast.evaluate import paired_comparison

    main = _scored({("winter_wheat", 0): 1.0, ("winter_wheat", 1): 2.0, ("soybean", 2): 1.0})
    dev = main.assign(mae=main["mae"] * 0.9, crps=main["crps"] * 0.8)

    table = paired_comparison(main, dev).set_index("group")
    assert table.loc["all", "mae_gain_pct"] == pytest.approx(10.0)
    assert table.loc["all", "lo"] == pytest.approx(10.0)
    assert table.loc["all", "hi"] == pytest.approx(10.0)
    assert table.loc["all", "crps_gain_pct"] == pytest.approx(20.0)
    assert table.loc["crop soybean", "n"] == 6
    assert table.loc["season 2025", "n"] == 9


def test_paired_comparison_resamples_field_seasons_not_windows():
    """The windows of one field-season share its weather and its management, so the
    unit of the bootstrap is the field-season (ADR-0006)."""
    from remote_sensing_crop_forecast.forecast.evaluate import paired_comparison

    main = _scored({("winter_wheat", 0): 1.0, ("winter_wheat", 1): 1.0})
    table = paired_comparison(main, main).set_index("group")
    assert table.loc["all", "n"] == 12
    assert table.loc["all", "field_seasons"] == 4


def test_paired_comparison_marks_a_crop_that_is_significantly_worse():
    from remote_sensing_crop_forecast.forecast.evaluate import paired_comparison

    errors = {("winter_wheat", site): 1.0 + site / 10 for site in range(6)}
    errors |= {("soybean", site): 1.0 + site / 10 for site in range(6, 12)}
    main = _scored(errors)
    dev = main.assign(mae=np.where(main["crop_key"] == "soybean", 1.2, 0.95) * main["mae"])

    table = paired_comparison(main, dev).set_index("group")
    assert bool(table.loc["crop soybean", "worse"])
    assert not bool(table.loc["crop winter_wheat", "worse"])
    assert bool(table.loc["crop winter_wheat", "better"])


def test_paired_comparison_pairs_only_the_windows_both_scored():
    from remote_sensing_crop_forecast.forecast.evaluate import paired_comparison

    main = _scored({("winter_wheat", 0): 1.0})
    dev = main[main["label"] != "may15"]
    assert paired_comparison(main, dev).set_index("group").loc["all", "n"] == 4


def test_the_old_origins_are_the_named_ones():
    """v2's three forecast dates are the guard: the grid steps between them were
    never scored in v2."""
    from remote_sensing_crop_forecast.forecast.evaluate import named_origins

    scored = _scored({("winter_wheat", 0): 1.0})
    assert set(named_origins(scored)["label"]) == {"apr15", "may15"}


def test_grid_origins_are_labelled_by_days_after_the_last_named_origin(tmp_path):
    labels = [w.label for w in _all_origin_windows(tmp_path, every_step=True)]
    assert labels[:3] == ["apr15", "apr15+5", "apr15+10"]
    assert labels[11:14] == ["apr15+55", "jun15", "jun15+5"]
    assert labels[-1] == "jun15+40"


def test_a_new_field_is_recognised_when_its_coordinate_ends_in_a_rounding_tie():
    """Python's `round` and pandas' `.round` disagree on a sixth decimal of 5."""
    import pandas as pd

    from remote_sensing_crop_forecast.forecast.evaluate import at_sites

    places = [(47.469415, 16.456715), (48.35225, 15.790035), (48.73123, 15.341685)]
    scored = pd.DataFrame(places, columns=["lat", "lon"])

    assert at_sites(scored, places).all()


def test_a_new_fields_windows_are_told_apart_from_the_fields_scored_before():
    """New fields join the fit, but the headline stays on the fields scored before
    (T16): the score rows of the new ones are recognised by their coordinates."""
    from remote_sensing_crop_forecast.forecast.evaluate import at_sites

    scored = _scored({("pulses", 1): 1.0, ("pulses", 2): 1.0, ("potato", 3): 1.0})
    scored["lat"] += 0.000001  # a run read back from CSV, or another source's rounding

    new = at_sites(scored, [(48.02, 16.0), (47.5, 15.0)])

    assert new.sum() == 6
    assert set(scored.loc[new, "lat"].round(5)) == {48.02}


def test_overall_gains_are_reported_against_every_reference_model():
    """The headline on every origin: the season forecaster against each baseline on the
    same windows, with the bootstrap over field-seasons."""
    from remote_sensing_crop_forecast.forecast.evaluate import gains_over

    calendar = _scored({("winter_wheat", 0): 1.0, ("soybean", 1): 1.0})
    results = pd.concat(
        [
            calendar.assign(model="climatology_anchored"),
            calendar.assign(model="last_value", mae=2.0, crps=2.0),
            calendar.assign(model="crop_season", mae=0.8, crps=0.4),
        ]
    )

    table = gains_over(results, "crop_season", ("climatology_anchored", "last_value", "absent"))

    pooled = table[table["group"] == "all"].set_index("vs")
    assert pooled["mae_gain_pct"].to_dict() == pytest.approx(
        {"climatology_anchored": 20.0, "last_value": 60.0}
    )
    assert pooled.loc["last_value", "field_seasons"] == 4


# -- band coverage per crop (v3, T3) ----------------------------------------------------


def _band_rows(crop: str, forecasts: int, inside: int, steps: int = 10) -> pd.DataFrame:
    """`forecasts` score rows of `steps` truths each; `inside` of every row's truths
    lie inside the 80 % band."""
    return pd.DataFrame(
        {
            "crop_key": crop,
            "lat": 48.0 + np.arange(forecasts) / 100,
            "lon": 16.0,
            "label": "apr15",
            "origin": "2024-04-15",
            "coverage_80": inside / steps,
            "n_scored": steps,
        }
    )


def test_band_coverage_judges_only_crops_with_at_least_50_forecasts():
    """Spec Q5: every crop with at least 50 test forecasts must hold 75-85 % of the
    truths; a crop with fewer is reported, not judged."""
    from remote_sensing_crop_forecast.forecast.evaluate import band_coverage

    rows = pd.concat(
        [
            _band_rows("winter_wheat", 60, 8),  # 0.80: holds
            _band_rows("soybean", 50, 9),  # 0.90: too wide, judged at exactly 50
            _band_rows("pulses", 49, 5),  # 0.50: too few forecasts to judge
        ]
    )
    table = band_coverage(rows).set_index("crop_key")

    assert table.loc["winter_wheat", "forecasts"] == 60
    assert table.loc["winter_wheat", "coverage"] == pytest.approx(0.8)
    assert bool(table.loc["winter_wheat", "judged"]) and bool(table.loc["winter_wheat", "holds"])
    assert bool(table.loc["soybean", "judged"]) and not bool(table.loc["soybean", "holds"])
    assert not bool(table.loc["pulses", "judged"])
    assert table.loc["pulses", "coverage"] == pytest.approx(0.5)


def test_band_coverage_counts_truths_not_windows():
    """The band 'holds 80 % of the truths': a window with 20 scored steps weighs
    twice one with 10."""
    from remote_sensing_crop_forecast.forecast.evaluate import band_coverage

    rows = pd.concat(
        [
            _band_rows("winter_wheat", 30, 10, steps=10),
            _band_rows("winter_wheat", 30, 10, steps=20),
        ]
    )
    table = band_coverage(rows).set_index("crop_key")
    assert table.loc["winter_wheat", "coverage"] == pytest.approx((300 + 300) / (300 + 600))


def test_the_band_holds_only_if_every_judged_crop_holds():
    from remote_sensing_crop_forecast.forecast.evaluate import band_coverage, band_holds

    holding = pd.concat([_band_rows("winter_wheat", 60, 8), _band_rows("pulses", 10, 3)])
    assert band_holds(band_coverage(holding))
    failing = pd.concat([holding, _band_rows("soybean", 60, 9)])
    assert not band_holds(band_coverage(failing))


def _date_rows() -> pd.DataFrame:
    """Two winter-wheat field-seasons, their peak forecast from three origins."""
    rows = [
        # site, origin, truth, model, calendar, earliest, latest
        (48.0, "2025-04-15", "2025-06-10", "2025-06-05", "2025-06-20", "2025-05-25", "2025-06-15"),
        (48.0, "2025-06-20", "2025-06-10", "2025-06-10", "2025-06-10", "2025-06-10", "2025-06-10"),
        (48.1, "2025-04-15", "2025-06-20", "2025-06-10", "2025-06-20", "2025-06-01", "2025-06-15"),
        (48.1, "2025-05-25", "2025-06-20", "2025-06-15", "2025-06-30", "2025-06-10", "2025-06-25"),
    ]
    frame = pd.DataFrame(
        rows, columns=["lat", "origin", "truth", "model", "calendar", "earliest", "latest"]
    )
    frame = frame.assign(crop_key="winter_wheat", date="peak", lon=15.0)
    for column in ("origin", "truth", "model", "calendar", "earliest", "latest"):
        frame[column] = pd.to_datetime(frame[column])
    return frame


def test_date_errors_are_days_per_crop_and_lead_against_the_calendar():
    from remote_sensing_crop_forecast.forecast.evaluate import crop_date_errors

    table = crop_date_errors(_date_rows()).set_index(["crop_key", "date", "lead"])

    ahead = table.loc[("winter_wheat", "peak", "ahead")]
    assert ahead["n"] == 3 and ahead["field_seasons"] == 2
    assert ahead["mae_model"] == pytest.approx(20 / 3)
    assert ahead["mae_calendar"] == pytest.approx(20 / 3)
    assert ahead["bias_model"] == pytest.approx(-20 / 3)
    # The truth lies in the 10-90 % range from the origins 15 April (A) and 25 May.
    assert ahead["coverage"] == pytest.approx(2 / 3)
    # Lead is days from the origin to the true date; a date already behind the origin
    # is "seen" and stays out of "ahead".
    assert table.loc[("winter_wheat", "peak", "31-60"), "mae_model"] == 5
    assert table.loc[("winter_wheat", "peak", "31-60"), "mae_calendar"] == 10
    assert table.loc[("winter_wheat", "peak", "61-90"), "mae_model"] == 10
    assert table.loc[("winter_wheat", "peak", "0-30"), "n"] == 1
    assert table.loc[("winter_wheat", "peak", "seen"), "n"] == 1
    assert table.loc[("all", "peak", "ahead"), "n"] == 3


def test_date_errors_count_a_forecast_without_the_date_and_bootstrap_field_seasons():
    from remote_sensing_crop_forecast.forecast.evaluate import crop_date_errors

    rows = _date_rows()
    # Every forecast 5 days closer to the truth than the calendar's: the interval of
    # the gain is that, whichever field-seasons are drawn.
    rows["calendar"] = rows["truth"] + pd.Timedelta(days=10)
    rows["model"] = rows["truth"] + pd.Timedelta(days=5)
    rows.loc[0, "model"] = pd.NaT

    ahead = crop_date_errors(rows).set_index(["crop_key", "date", "lead"])
    ahead = ahead.loc[("winter_wheat", "peak", "ahead")]
    assert ahead["no_date"] == 1 and ahead["n"] == 2
    assert ahead["gain_days"] == pytest.approx(5)
    assert ahead["lo"] == pytest.approx(5) and ahead["hi"] == pytest.approx(5)
