"""Scoring the pattern inside a field rather than its level.

The property every test here defends is the one the metrics exist for: a forecast
that is wrong about the level but right about the field must score well, and a
forecast that is right about the level while flattening the field must not.
"""

from __future__ import annotations

import numpy as np
import pytest

from remote_sensing_crop_forecast.forecast.relational import (
    anomaly,
    anomaly_mae,
    anomaly_skill,
    pair_sign_agreement,
    rank_agreement,
    senescence_step,
    spread_ratio,
    summarise,
    uniform_anomaly_mae,
)

#: Five zones over seven steps, weakest first, with a spread that widens as the stand
#: ripens — the shape a real field has. The last step is past every zone's harvest, so
#: all five have a turning point inside the window.
TRUTH = np.array(
    [
        [3.0, 3.2, 2.8, 2.0, 1.0, 0.4, 0.3],
        [3.2, 3.5, 3.2, 2.5, 1.6, 0.8, 0.4],
        [3.4, 3.8, 3.6, 3.0, 2.2, 1.3, 0.6],
        [3.6, 4.1, 4.0, 3.6, 2.9, 2.0, 0.9],
        [3.8, 4.4, 4.4, 4.1, 3.5, 2.7, 1.4],
    ]
)


def test_a_constant_offset_costs_nothing():
    """The whole point: too high everywhere is still right about the field."""
    shifted = TRUTH + 1.7
    assert anomaly_mae(TRUTH, shifted) == pytest.approx(0.0, abs=1e-12)
    assert anomaly_skill(TRUTH, shifted) == pytest.approx(100.0)


def test_a_uniform_forecast_has_no_skill():
    uniform = np.tile(TRUTH.mean(axis=0), (TRUTH.shape[0], 1))
    assert anomaly_mae(TRUTH, uniform) == pytest.approx(uniform_anomaly_mae(TRUTH, uniform))
    assert anomaly_skill(TRUTH, uniform) == pytest.approx(0.0)


def test_an_inverted_field_scores_worse_than_saying_nothing():
    """Predicting the good zone where the bad one is must be worse than a flat field."""
    inverted = TRUTH[::-1]
    assert anomaly_skill(TRUTH, inverted) < 0
    assert anomaly_mae(TRUTH, inverted) > uniform_anomaly_mae(TRUTH, inverted)


def test_anomaly_sums_to_zero_at_every_step():
    assert np.allclose(anomaly(TRUTH).sum(axis=0), 0.0)


def test_rank_agreement_is_one_for_a_monotone_distortion():
    """Half the spread, same order — an order metric must not notice."""
    flattened = TRUTH.mean(axis=0) + 0.5 * anomaly(TRUTH)
    assert np.nanmean(rank_agreement(TRUTH, flattened)) == pytest.approx(1.0)
    assert np.nanmean(pair_sign_agreement(TRUTH, flattened)) == pytest.approx(1.0)


def test_rank_agreement_is_minus_one_for_a_reversed_field():
    assert np.nanmean(rank_agreement(TRUTH, TRUTH[::-1])) == pytest.approx(-1.0)
    assert np.nanmean(pair_sign_agreement(TRUTH, TRUTH[::-1])) == pytest.approx(0.0)


def test_spread_ratio_catches_the_flattening_the_order_hides():
    flattened = TRUTH.mean(axis=0) + 0.25 * anomaly(TRUTH)
    assert np.nanmean(rank_agreement(TRUTH, flattened)) == pytest.approx(1.0)
    assert np.nanmean(spread_ratio(TRUTH, flattened)) == pytest.approx(0.25)


def test_a_step_with_a_missing_zone_is_not_scored():
    """A column short one zone would compare a five-zone field against a four-zone one."""
    truth = TRUTH.copy()
    truth[2, 3] = np.nan
    scored = summarise(truth, TRUTH)
    assert scored["n_scored_steps"] == TRUTH.shape[1] - 1


def test_senescence_step_orders_the_zones_by_when_they_turn():
    turns = senescence_step(TRUTH)
    # The weak zone halves from its peak first, the strong one last.
    assert np.all(np.diff(turns) > 0)


def test_senescence_step_is_nan_where_the_stand_never_turns():
    standing = np.tile(np.array([3.0, 3.1, 3.2, 3.2, 3.1, 3.0, 3.0]), (2, 1))
    assert np.isnan(senescence_step(standing)).all()


def test_senescence_step_interpolates_between_grid_steps():
    """A turning point that falls between two five-day steps must not snap to one."""
    series = np.array([[4.0, 4.0, 3.0, 1.0]])
    # Peak 4.0, threshold 2.0, crossed between step 2 (3.0) and step 3 (1.0).
    assert senescence_step(series)[0] == pytest.approx(2.5)


def test_summarise_reports_the_null_beside_the_score():
    """A skill number is unreadable without the null it is a skill against."""
    scored = summarise(TRUTH, TRUTH + 0.5)
    assert scored["uniform_anomaly_mae"] > 0
    assert scored["anomaly_mae"] == pytest.approx(0.0, abs=1e-12)
    assert scored["rank_agreement"] == pytest.approx(1.0)


# --- zone series on a common grid -------------------------------------------------


def test_zone_frames_share_one_grid_even_when_a_zone_is_cloudier():
    """Every relational metric compares zones step by step, so their 5-day grids have
    to line up. Resampling each zone over only its own observed dates would anchor the
    bins differently per zone and silently compare different weeks."""
    import sys
    from datetime import date as _date
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from zone_backtest import zone_frame

    dates = [_date(2026, 4, 1 + 3 * i) for i in range(8)]
    dense = np.arange(8, dtype=float)
    # The same dates, but this zone was under cloud on the first two of them.
    sparse = dense.copy()
    sparse[:2] = np.nan

    a = zone_frame(dates, dense, "5D")
    b = zone_frame(dates, sparse, "5D")

    assert list(a.index) == list(b.index)


# --- the zone backtest's baselines and statistics ---------------------------------


def _backtest():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import zone_backtest

    return zone_backtest


def _context_window(values: list[float], observed: list[float]):
    from types import SimpleNamespace

    return SimpleNamespace(
        target_context=np.array([values], dtype=float),
        observed_context=np.array(observed, dtype=float),
    )


def test_persistence_carries_the_last_month_as_a_share_of_the_level():
    """Relative, so the pattern shrinks with the canopy instead of outliving the harvest."""
    zb = _backtest()
    block = [
        _context_window([9.0] * 4 + [2.0] * 6, [1.0] * 10),
        _context_window([9.0] * 4 + [4.0] * 6, [1.0] * 10),
    ]
    relative = zb.persistence_anomaly(block, steps=6)
    additive = zb.persistence_anomaly(block, steps=6, relative=False)
    assert relative == pytest.approx([-1 / 3, 1 / 3])
    assert additive == pytest.approx([-1.0, 1.0])


def test_persistence_ignores_steps_a_zone_did_not_see():
    """An interpolated step is the filler's opinion, not an observation."""
    zb = _backtest()
    block = [
        _context_window([2.0, 2.0, 2.0, 2.0, 2.0, 9.0], [1, 1, 1, 1, 1, 1]),
        _context_window([4.0, 4.0, 4.0, 4.0, 4.0, 0.0], [1, 1, 1, 1, 1, 0]),
    ]
    assert zb.persistence_anomaly(block, steps=6, relative=False) == pytest.approx([-1.0, 1.0])


def test_pooled_skill_is_not_hostage_to_a_uniform_field():
    """A near-flat field turns a tiny miss into -900 % per window; pooled, it weighs
    as little as the pattern there was to get right."""
    import pandas as pd

    zb = _backtest()
    frame = pd.DataFrame(
        {
            "anomaly_mae": [0.10, 0.10],
            "uniform_anomaly_mae": [0.50, 0.01],
            "anomaly_skill_pct": [80.0, -900.0],
        }
    )
    assert frame["anomaly_skill_pct"].mean() < -400
    assert zb._pooled_skill(frame) == pytest.approx(100 * (1 - 0.20 / 0.51))


def test_paired_difference_is_positive_when_the_model_beats_the_reference():
    import pandas as pd

    zb = _backtest()
    rows = []
    for site in ("a", "b", "c"):
        for model, error in (("tirex2", 0.1), ("zone-map", 0.2)):
            rows.append(
                {
                    "zoning": "v2",
                    "label": "apr15",
                    "site_id": site,
                    "year": 2026,
                    "model": model,
                    "anomaly_mae": error,
                    "uniform_anomaly_mae": 0.4,
                    "pair_sign_agreement": 0.7,
                    "rank_agreement": 0.5,
                }
            )
    paired = zb.paired_with_ci(pd.DataFrame(rows), "zone-map", n_boot=50, seed=0)
    row = paired.iloc[0]
    assert row["model"] == "tirex2"
    assert row["d_skill_pooled"] == pytest.approx(25.0)
    assert row["d_anomaly_mae"] == pytest.approx(-0.1)
    assert row["win_share"] == pytest.approx(1.0)
    assert row["n_fields"] == 3


def test_bootstrap_resamples_fields_not_field_years():
    """Two seasons of one field are one draw of its soil; with a single field there is
    nothing to resample and the interval must say so."""
    import pandas as pd

    zb = _backtest()
    frame = pd.DataFrame({"site_id": ["a", "a"], "x": [1.0, 3.0]})
    estimate, lo, hi = zb._cluster_bootstrap(
        frame, zb._mean("x"), n_boot=20, rng=np.random.default_rng(0)
    )
    assert estimate == pytest.approx(2.0)
    assert np.isnan(lo) and np.isnan(hi)
