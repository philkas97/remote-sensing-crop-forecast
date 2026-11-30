"""Does the forecast get the *inside* of a field right?

    uv run python scripts/zone_backtest.py --checkpoint data/checkpoints/season-univariate-v3

Same forecast dates as `scripts/season_backtest.py` — 15 April, 15 May, 15 June, each
to 31 July — but the unit is a management zone rather than a field. Each field is split
into five zones by its own history, weakest first, and every zone is forecast
separately from its own series.

Scored on what the level-based metrics throw away (see `forecast.relational`): whether
the zones come out in the right order, whether the spread between them survives, and
whether the weak zone is predicted to turn first. A forecast that is half a LAI unit
too high everywhere can still be perfect here, and that is deliberate — the decision
this supports is where to go first, not what the absolute LAI will be.

The comparison every number needs: **a uniform-field null**, which predicts no
within-field pattern at all. Anything that cannot beat it knows nothing about the
interior, however good its level looks. Two baselines sit beside the models, both with
the zero-shot model's field level and a pattern from elsewhere: the **zone map** (the
pattern of earlier seasons — what a farmer already owns) and **anomaly persistence**
(the pattern of the last weeks before the forecast date, carried forward).

Three zonings are scored side by side, because the zoning decides what "zone 1" is:

* `v1` — the original: mean April-June LAI over 2020, 2021, 2023 and 2024, every cell
  of the read polygon. Over a rotation that window is a maize field's bare soil, so it
  partly ranks sowing dates.
* `v2` — crop-robust (`zones.crop_robust_level`): every earlier year measured inside
  its own season, normalised within the year, averaged; only measured cells that lay
  inside the site's parcel in every year used (`zones.stable_cells`).
* `v2c` — `v2` on winter-cereal years only, where a field has at least two; otherwise
  identical to `v2`. The forecast crop is a winter cereal, and a barley year is the
  closest history there is to a wheat year.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow, windows_at_origins
from remote_sensing_crop_forecast.forecast.features import FeatureSpec
from remote_sensing_crop_forecast.forecast.relational import summarise
from remote_sensing_crop_forecast.forecast.season import DEFAULT_HORIZON_END, DEFAULT_ORIGINS
from remote_sensing_crop_forecast.forecast.tirex import TiRexForecaster
from remote_sensing_crop_forecast.sources.crop import crop_group
from remote_sensing_crop_forecast.zones import (
    DEFAULT_N_ZONES,
    ZoneSeries,
    assign_zones,
    crop_robust_level,
    normalise,
    prior_years,
    season_peak,
    stable_cells,
    zone_departure,
    zone_series,
)

#: Years the original (`v1`) zones and zone map were averaged over — the same ones
#: `build_zones.collect` cut the stored zones from.
HISTORY_YEARS = (2020, 2021, 2023, 2024)

#: Every year the crop-robust zoning may draw from, before `prior_years` cuts it at
#: the forecast year. 2022 is in the list and drops out on its own: the catalogue
#: has four March scenes for it, and `season_window` finds no season in them.
CANDIDATE_YEARS = (2020, 2021, 2022, 2023, 2024, 2025)

#: Crop groups whose year says nothing about this field's productivity: a flowering
#: strip or a hedge is not a crop that was pushed for yield.
UNINFORMATIVE_GROUPS = frozenset({"fallow", "landscape_element", "permanent_crop"})

#: Fewest winter-cereal years `v2c` needs before it narrows the history to them.
MIN_CEREAL_YEARS = 2

#: Fewest zoned cells per zone. Five cells of 20 m is a fifth of a hectare — below
#: that a zone mean is a handful of pixels and their retrieval noise.
MIN_CELLS_PER_ZONE = 5

#: Steps of context the persistence baseline averages its anomaly over: 30 days at 5 D.
PERSISTENCE_STEPS = 6

ZONINGS = ("v1", "v2", "v2c")

logger = logging.getLogger(__name__)


def zone_frame(dates: list[date], values: np.ndarray, freq: str) -> pd.DataFrame:
    """One zone's irregular series on the regular grid the windowing expects.

    The minimum `windows_at_origins` needs: the target, and an `observed` flag saying
    which steps are a real acquisition rather than a gap. Built here rather than by
    `build_feature_frame` because a zone has no `PointBundle` — it is an average over
    cells, not a point that was queried.
    """
    frame = pd.DataFrame({"lai": values}, index=pd.DatetimeIndex(dates))
    if not np.isfinite(frame["lai"]).any():
        return frame.iloc[:0]
    # Resampled over *all* scene dates, not over the dates this zone happens to have
    # a value for. `resample` anchors its bins on the first timestamp it is given, so
    # dropping the zone's own gaps first would shift one zone's 5-day grid against
    # another's — and every metric here compares the zones step by step.
    grid = frame.resample(freq).mean()
    grid["observed"] = grid["lai"].notna().astype(float)
    return grid


def historical_anomaly(
    dates: list[date],
    series: Sequence[ZoneSeries],
    horizon_dates: list[pd.Timestamp],
    years: tuple[int, ...],
) -> np.ndarray:
    """Each zone's usual departure from the field mean, over the horizon's calendar window.

    The original (`v1`) zone map: averaged over the same window of the year the
    horizon covers, and over previous seasons only. Crop-blind — in a maize year the
    window is mostly bare soil and emergence — which is why `v2` replaces it with
    `zones.zone_departure`. Kept so the two can be compared.
    """
    first, last = horizon_dates[0], horizon_dates[-1]
    window = [
        index
        for index, day in enumerate(dates)
        if day.year in years
        and (day.month, day.day) >= (first.month, first.day)
        and (day.month, day.day) <= (last.month, last.day)
    ]
    if not window:
        return np.zeros(len(series))

    block = np.vstack([zone.values[window] for zone in series])
    with np.errstate(invalid="ignore"):
        field_mean = np.nanmean(block, axis=0, keepdims=True)
        departures = np.nanmean(block - field_mean, axis=1)
    return np.nan_to_num(departures, nan=0.0)


def persistence_anomaly(
    block: Sequence[ForecastWindow], steps: int = PERSISTENCE_STEPS, *, relative: bool = True
) -> np.ndarray:
    """Each zone's departure from the field over the last weeks before the forecast date.

    Only steps where every zone was actually observed: an interpolated step is the
    filler's opinion, and a step one zone missed compares a different set of zones.
    Falls back to the last context step — interpolated, but the best the window has —
    when the last month was cloudy throughout.

    `relative=True` returns the departure as a share of the field level, to be
    multiplied onto a forecast level — the same form as the crop-robust zone map, and
    for the same reason: an LAI offset seen in June and carried unchanged to the end
    of July puts a unit of canopy on stubble.
    """
    context = np.vstack([w.target_context[0, -steps:] for w in block])
    observed = np.vstack([w.observed_context[-steps:] > 0 for w in block])
    usable = observed.all(axis=0) & np.isfinite(context).all(axis=0)
    if usable.any():
        chosen = context[:, usable]
    else:
        chosen = np.vstack([w.target_context[0, -1:] for w in block])
    centre = np.nanmean(chosen, axis=0, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        if relative:
            anomaly = np.where(centre > 0, chosen / centre - 1.0, np.nan)
        else:
            anomaly = chosen - centre
        return np.nan_to_num(np.nanmean(anomaly, axis=1), nan=0.0)


@dataclass
class ZoneSetup:
    """One zoning of one field-year: the zones, their series, and the zone map."""

    name: str
    zones: np.ndarray
    level: np.ndarray
    series: list[ZoneSeries]
    #: The zone map, `(n_zones,)`: a share of the field level for the crop-robust
    #: zonings (`zones.zone_departure(relative=True)`). For `v1` a function of the
    #: horizon dates returning an LAI offset — its map depends on the calendar window
    #: the horizon covers, and it is applied additively, as it originally was.
    zone_map: np.ndarray | Callable[[list[pd.Timestamp]], np.ndarray]
    info: dict[str, Any]
    #: The same crop-robust map as an LAI offset, applied additively — scored only to
    #: separate what the zoning buys from what the multiplicative form buys.
    zone_map_lai: np.ndarray | None = None


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    keep = np.isfinite(a) & np.isfinite(b)
    if keep.sum() < 3:
        return float("nan")
    ra, rb = normalise(a[keep]), normalise(b[keep])
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def _usable_history(crop_by_year: Mapping[str, str], years: Sequence[int]) -> list[int]:
    """Years with a declared crop that says something about the field's productivity."""
    usable = []
    for year in years:
        code = crop_by_year.get(str(year))
        if code is None or crop_group(code) in UNINFORMATIVE_GROUPS:
            continue
        usable.append(year)
    return usable


def crop_robust_setup(
    name: str,
    values: np.ndarray,
    dates: list[date],
    history: list[int],
    forecast_year: int,
    shares: Mapping[int, np.ndarray],
    measured: np.ndarray,
    n_zones: int,
) -> ZoneSetup | None:
    """`v2`/`v2c` zones for one field-year, or None when too little of the field is left.

    Two passes: the parcel restriction is first taken over every candidate year, then
    retaken over only the years that turned out to have a season. A year without one
    (2022) contributes nothing to the ranking and must not shrink the field either.
    """
    stable = stable_cells(shares, forecast_year, history, cells=measured)
    zoning = crop_robust_level(values, dates, stable.years, cells=stable.mask)
    if set(zoning.years) != set(stable.years):
        stable = stable_cells(shares, forecast_year, zoning.years, cells=measured)
        zoning = crop_robust_level(values, dates, stable.years, cells=stable.mask)

    zones = assign_zones(zoning.level, n_zones)
    zoned = int((zones > 0).sum())
    if not zoning.years or zoned < n_zones * MIN_CELLS_PER_ZONE:
        return None

    level = zoning.level
    series = zone_series(values, zones, level)
    return ZoneSetup(
        name=name,
        zones=zones,
        level=level,
        series=series,
        zone_map=zone_departure(zoning.peaks, zones, relative=True),
        zone_map_lai=zone_departure(zoning.peaks, zones),
        info={
            "zoning_years": list(zoning.years),
            "dropped_years": {str(k): v for k, v in stable.dropped.items()},
            "season_peaks": {
                str(w.year): [str(w.start), str(w.peak), str(w.end), w.peak_lai]
                for w in zoning.windows
            },
            "n_zoned_cells": zoned,
            "n_measured_cells": int(measured.sum()),
        },
    )


def build_setups(
    meta: dict[str, Any],
    payload: Mapping[str, np.ndarray],
    dates: list[date],
    forecast_year: int,
    n_zones: int,
) -> dict[str, ZoneSetup]:
    """Every zoning of one field-year that can be built."""
    values = payload["lai"].astype(float)
    setups: dict[str, ZoneSetup] = {}

    old_series = zone_series(values, payload["zones"], payload["level"])
    if len(old_series) >= 2:
        series_v1 = old_series
        setups["v1"] = ZoneSetup(
            name="v1",
            zones=payload["zones"].astype(int),
            level=payload["level"].astype(float),
            series=series_v1,
            zone_map=lambda horizon_dates: historical_anomaly(
                dates, series_v1, horizon_dates, HISTORY_YEARS
            ),
            info={
                "zoning_years": list(HISTORY_YEARS),
                "dropped_years": {},
                "n_zoned_cells": int((payload["zones"] > 0).sum()),
                "n_measured_cells": int((~payload["extrapolated"]).sum()),
            },
        )

    parcels = meta.get("parcels")
    if not parcels:
        logger.warning("%s: no parcel history — run build_zones.py parcels", meta["site_id"])
        return setups
    shares = {
        int(year): np.asarray(entry["cell_share"], dtype=float)
        for year, entry in parcels.items()
        if entry is not None
    }
    if forecast_year not in shares:
        logger.warning("%s %d: no parcel in the forecast year", meta["site_id"], forecast_year)
        return setups

    measured = ~payload["extrapolated"].astype(bool)
    crop_by_year = meta["crop_by_year"]
    history = _usable_history(crop_by_year, prior_years(forecast_year, CANDIDATE_YEARS))

    v2 = crop_robust_setup("v2", values, dates, history, forecast_year, shares, measured, n_zones)
    if v2 is not None:
        setups["v2"] = v2

    cereal = [y for y in history if crop_group(crop_by_year.get(str(y))) == "winter_cereal"]
    v2c = None
    if len(cereal) >= MIN_CEREAL_YEARS:
        v2c = crop_robust_setup(
            "v2c", values, dates, cereal, forecast_year, shares, measured, n_zones
        )
        if v2c is not None and len(v2c.info["zoning_years"]) < MIN_CEREAL_YEARS:
            v2c = None
    if v2c is not None:
        v2c.info["cereal_only"] = True
        setups["v2c"] = v2c
    elif v2 is not None:
        setups["v2c"] = ZoneSetup(
            name="v2c",
            zones=v2.zones,
            level=v2.level,
            series=v2.series,
            zone_map=v2.zone_map,
            info={**v2.info, "cereal_only": False},
            zone_map_lai=v2.zone_map_lai,
        )

    # How well each zoning's ranking carries into the season being forecast: the
    # Spearman between the zoning statistic and this year's own near-peak LAI, over
    # the zoned cells. A diagnostic of the zoning, never an input to a forecast.
    # Measured cells only, for every zoning alike: `v1` zoned the extrapolated rim too,
    # and those cells are copies of their neighbours.
    measured_all = ~payload["extrapolated"].astype(bool)
    for setup in setups.values():
        cells = (setup.zones > 0) & measured_all
        target, window = season_peak(values, dates, forecast_year, cells=cells)
        setup.info["persistence_rho"] = (
            round(_spearman(setup.level, target), 4) if window is not None else None
        )
    return setups


def _predict(model: TiRexForecaster, block: list[ForecastWindow], horizon: int) -> np.ndarray:
    """Median forecast per zone, `(n_zones, horizon)`, batched when the horizons agree."""
    if len({w.horizon for w in block}) == 1:
        raw = model.predict_batch(block)
    else:
        raw = [model.predict_batch([w])[0] for w in block]
    # Index 4 of the nine quantile levels is the median.
    return np.vstack([quantiles[0][4][:horizon] for quantiles in raw])


def _round_rows(matrix: np.ndarray) -> list[list[float | None]]:
    return [[None if not np.isfinite(v) else round(float(v), 3) for v in row] for row in matrix]


# -- statistics -------------------------------------------------------------------


def _cluster_bootstrap(
    frame: pd.DataFrame,
    statistic: Callable[[pd.DataFrame], float],
    n_boot: int,
    rng: np.random.Generator,
    cluster: str = "site_id",
) -> tuple[float, float, float]:
    """Point estimate and 95 % percentile interval, resampling whole fields.

    Fields, not field-years: the 2025 and 2026 season of one field share its soil and
    its zones, so treating them as independent would claim more certainty than two
    draws of the same ground can give.
    """
    estimate = statistic(frame)
    groups = [group for _, group in frame.groupby(cluster)]
    if len(groups) < 2:
        return estimate, float("nan"), float("nan")
    draws = []
    for _ in range(n_boot):
        picked = rng.integers(0, len(groups), len(groups))
        value = statistic(pd.concat([groups[i] for i in picked], ignore_index=True))
        if np.isfinite(value):
            draws.append(value)
    if not draws:
        return estimate, float("nan"), float("nan")
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return estimate, float(lo), float(hi)


def _pooled_skill(frame: pd.DataFrame) -> float:
    """Skill of the summed errors against the summed null, in percent.

    The per-window skill divides by each field's own null, so a near-uniform field
    whose null is tiny turns a small absolute miss into -300 % and dominates any
    mean. Pooling weighs each field-year by how much pattern there was to get right.
    """
    null = frame["uniform_anomaly_mae"].sum()
    if null <= 0:
        return float("nan")
    return float(100.0 * (1.0 - frame["anomaly_mae"].sum() / null))


def _geometric_mean(column: str) -> Callable[[pd.DataFrame], float]:
    def statistic(frame: pd.DataFrame) -> float:
        values = frame[column].to_numpy(dtype=float)
        values = values[np.isfinite(values) & (values > 0)]
        return float(np.exp(np.log(values).mean())) if values.size else float("nan")

    return statistic


def _mean(column: str) -> Callable[[pd.DataFrame], float]:
    def statistic(frame: pd.DataFrame) -> float:
        values = frame[column].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        return float(values.mean()) if values.size else float("nan")

    return statistic


def summary_with_ci(results: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """Per zoning, origin and model: every headline number with a field-bootstrap CI."""
    rng = np.random.default_rng(seed)
    statistics: dict[str, Callable[[pd.DataFrame], float]] = {
        "skill_pooled": _pooled_skill,
        "skill_mean": _mean("anomaly_skill_pct"),
        "rank": _mean("rank_agreement"),
        "pair_sign": _mean("pair_sign_agreement"),
        "spread_gmean": _geometric_mean("spread_ratio"),
        "anomaly_mae": _mean("anomaly_mae"),
        "uniform_mae": _mean("uniform_anomaly_mae"),
    }
    records = []
    for (zoning, label, model), group in results.groupby(["zoning", "label", "model"]):
        record: dict[str, Any] = {
            "zoning": zoning,
            "label": label,
            "model": model,
            "n_field_years": len(group),
            "n_fields": group["site_id"].nunique(),
            "skill_median": float(group["anomaly_skill_pct"].median()),
            "spread_median": float(group["spread_ratio"].median()),
            "turn_rank": float(group["senescence_rank_agreement"].mean()),
        }
        for name, statistic in statistics.items():
            estimate, lo, hi = _cluster_bootstrap(group, statistic, n_boot, rng)
            record[name] = estimate
            record[f"{name}_lo"] = lo
            record[f"{name}_hi"] = hi
        records.append(record)
    return pd.DataFrame(records)


def paired_with_ci(results: pd.DataFrame, reference: str, n_boot: int, seed: int) -> pd.DataFrame:
    """Every model minus `reference` on the same field-years: the paired difference.

    Negative `d_anomaly_mae` and positive `d_skill_pooled` mean the model beats the
    reference. Paired, because a field with a strong pattern is easy for both and a
    flat field hard for both — an unpaired comparison spends its interval on that.
    """
    rng = np.random.default_rng(seed)
    keys = ["zoning", "label", "site_id", "year"]
    ref = results[results["model"] == reference].set_index(keys)
    records = []
    for (zoning, label, model), group in results.groupby(["zoning", "label", "model"]):
        if model == reference:
            continue
        joined = group.set_index(keys).join(ref, rsuffix="_ref", how="inner").reset_index()
        if joined.empty:
            continue
        joined["d_anomaly_mae"] = joined["anomaly_mae"] - joined["anomaly_mae_ref"]
        joined["d_pair_sign"] = joined["pair_sign_agreement"] - joined["pair_sign_agreement_ref"]
        joined["d_rank"] = joined["rank_agreement"] - joined["rank_agreement_ref"]
        joined["win"] = (joined["anomaly_mae"] < joined["anomaly_mae_ref"]).astype(float)

        def d_pooled(frame: pd.DataFrame) -> float:
            null = frame["uniform_anomaly_mae"].sum()
            if null <= 0:
                return float("nan")
            return float(
                100.0 * (frame["anomaly_mae_ref"].sum() - frame["anomaly_mae"].sum()) / null
            )

        record: dict[str, Any] = {
            "zoning": zoning,
            "label": label,
            "model": model,
            "reference": reference,
            "n_field_years": len(joined),
            "n_fields": joined["site_id"].nunique(),
        }
        for name, statistic in {
            "d_skill_pooled": d_pooled,
            "d_anomaly_mae": _mean("d_anomaly_mae"),
            "d_pair_sign": _mean("d_pair_sign"),
            "d_rank": _mean("d_rank"),
            "win_share": _mean("win"),
        }.items():
            estimate, lo, hi = _cluster_bootstrap(joined, statistic, n_boot, rng)
            record[name] = estimate
            record[f"{name}_lo"] = lo
            record[f"{name}_hi"] = hi
        records.append(record)
    return pd.DataFrame(records)


def _ci(row: pd.Series, name: str, fmt: str = "{:+.1f}") -> str:
    return (
        f"{fmt.format(row[name])} [{fmt.format(row[f'{name}_lo'])}, "
        f"{fmt.format(row[f'{name}_hi'])}]"
    )


# -- main -------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zones", default="data/zones")
    parser.add_argument("--years", type=int, nargs="+", default=[2025, 2026])
    parser.add_argument("--freq", default="5D")
    parser.add_argument("--context", type=int, default=460)
    parser.add_argument("--min-observed", type=float, default=0.12)
    parser.add_argument("--n-zones", type=int, default=DEFAULT_N_ZONES)
    parser.add_argument("--zonings", nargs="+", default=list(ZONINGS), choices=ZONINGS)
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Fine-tuned checkpoint to score beside the published one",
    )
    parser.add_argument("--threads", type=int, default=4, help="torch CPU threads")
    parser.add_argument("--bootstrap", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=20261018)
    parser.add_argument("--out-dir", default="data/experiments/zones_v2")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    import torch

    # The machine is shared; an unbounded torch takes every core it sees.
    torch.set_num_threads(args.threads)

    zone_dir = Path(args.zones)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = FeatureSpec(
        targets=("lai",),
        past_covariates=(),
        future_covariates=(),
        freq=args.freq,
        context_length=args.context,
        horizon=1,
        interpolate_targets=True,
        min_observed_fraction=args.min_observed,
    )

    models: dict[str, TiRexForecaster] = {"tirex2": TiRexForecaster()}
    if args.checkpoint:
        models["tirex2-ft"] = TiRexForecaster(checkpoint=args.checkpoint, name="tirex2-ft")

    rows: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    zonings: list[dict[str, Any]] = []

    for meta_path in sorted(zone_dir.glob("*.json")):
        if meta_path.name == "candidates.json":
            continue
        meta = json.loads(meta_path.read_text())
        npz_path = zone_dir / f"{meta['site_id']}.npz"
        if not npz_path.exists():
            continue
        payload = dict(np.load(npz_path))
        dates = [date.fromordinal(int(o)) for o in payload["dates"]]

        for year in args.years:
            if meta["crop_by_year"].get(str(year)) not in ("138",):
                continue
            setups = build_setups(meta, payload, dates, year, args.n_zones)

            for name in args.zonings:
                setup = setups.get(name)
                if setup is None:
                    logger.warning("%s %d: no %s zoning", meta["site_id"], year, name)
                    continue
                zonings.append(
                    {"site_id": meta["site_id"], "year": year, "zoning": name, **setup.info}
                )

                # One window set per zone, all anchored on the same calendar dates, so
                # the zones of a field stay directly comparable step by step.
                per_zone: dict[int, tuple[ZoneSeries, dict[str, ForecastWindow]]] = {}
                for zone in setup.series:
                    frame = zone_frame(dates, zone.values, args.freq)
                    if frame.empty:
                        continue
                    windows = windows_at_origins(
                        frame,
                        spec,
                        origins=[(label, date(year, m, d)) for label, (m, d) in DEFAULT_ORIGINS],
                        horizon_end=date(year, *DEFAULT_HORIZON_END),
                        latitude=meta["lat"],
                        longitude=meta["lon"],
                        snar_code="138",
                    )
                    if windows:
                        per_zone[zone.zone] = (zone, {w.label: w for w in windows})

                if len(per_zone) < 2:
                    logger.warning(
                        "%s %s %s: too few zones with windows", meta["site_id"], year, name
                    )
                    continue

                ordered = sorted(per_zone)
                for label, _ in DEFAULT_ORIGINS:
                    picked = [per_zone[z][1].get(label) for z in ordered]
                    if any(w is None for w in picked):
                        continue
                    block = [w for w in picked if w is not None]
                    horizon = min(w.horizon for w in block)
                    truth = np.vstack([w.target_horizon[0][:horizon] for w in block])
                    horizon_dates = list(
                        block[0].timestamps[
                            block[0].context_length : block[0].context_length + horizon
                        ]
                    )

                    per_model: dict[str, np.ndarray] = {
                        model_name: _predict(model, block, horizon)
                        for model_name, model in models.items()
                    }

                    # The zero-shot model's level, with the pattern taken from elsewhere.
                    # If one of these wins, the within-field part of the forecast is not
                    # carrying its weight.
                    base = per_model["tirex2"].mean(axis=0, keepdims=True)
                    if callable(setup.zone_map):
                        per_model["zone-map"] = base + setup.zone_map(horizon_dates)[:, None]
                    else:
                        share = np.asarray([setup.zone_map[z - 1] for z in ordered])
                        per_model["zone-map"] = base * (1.0 + share[:, None])
                    if setup.zone_map_lai is not None:
                        offset = np.asarray([setup.zone_map_lai[z - 1] for z in ordered])
                        per_model["zone-map-add"] = base + offset[:, None]
                    for form, relative in (("persistence", True), ("persistence-add", False)):
                        anomaly = persistence_anomaly(block, relative=relative)[:, None]
                        per_model[form] = base * (1.0 + anomaly) if relative else base + anomaly

                    contrast = float(per_zone[ordered[-1]][0].level - per_zone[ordered[0]][0].level)
                    for model_name, prediction in per_model.items():
                        scored: dict[str, Any] = dict(summarise(truth, prediction))
                        scored.update(
                            {
                                "site_id": meta["site_id"],
                                "bundesland": meta["bundesland"],
                                "year": year,
                                "zoning": name,
                                "label": label,
                                "model": model_name,
                                "n_zones": len(ordered),
                                "zone_contrast": round(contrast, 4),
                                "persistence_rho": setup.info.get("persistence_rho"),
                            }
                        )
                        rows.append(scored)

                    context_steps = 24
                    curves.append(
                        {
                            "site_id": meta["site_id"],
                            "bundesland": meta["bundesland"],
                            "year": year,
                            "zoning": name,
                            "label": label,
                            "origin": str(horizon_dates[0].date()),
                            "zones": ordered,
                            "levels": [round(per_zone[z][0].level, 3) for z in ordered],
                            "n_cells": [int(per_zone[z][0].n_cells) for z in ordered],
                            "context_dates": [
                                str(t.date())
                                for t in block[0].timestamps[
                                    block[0].context_length - context_steps : block[
                                        0
                                    ].context_length
                                ]
                            ],
                            "context": _round_rows(
                                np.vstack(
                                    [
                                        np.where(
                                            w.observed_context[-context_steps:] > 0,
                                            w.target_context[0, -context_steps:],
                                            np.nan,
                                        )
                                        for w in block
                                    ]
                                )
                            ),
                            "dates": [str(t.date()) for t in horizon_dates],
                            "truth": _round_rows(truth),
                            "predictions": {
                                model_name: _round_rows(prediction)
                                for model_name, prediction in per_model.items()
                            },
                        }
                    )

                    shown = [r for r in rows[-len(per_model) :]]
                    print(
                        f"{meta['site_id']} {year} {name:3s} {label}: "
                        + ", ".join(
                            f"{r['model']} Paare {r['pair_sign_agreement']:.2f} "
                            f"Muster {r['anomaly_skill_pct']:+.0f}%"
                            for r in shown
                        ),
                        flush=True,
                    )

    if not rows:
        print("nichts gescort — fehlen die Felder in --zones?")
        return

    results = pd.DataFrame(rows)
    results.to_csv(out_dir / "zone_windows.csv", index=False)
    (out_dir / "zone_curves.json").write_text(json.dumps(curves, separators=(",", ":")))
    (out_dir / "zonings.json").write_text(json.dumps(zonings, indent=1))

    summary = summary_with_ci(results, args.bootstrap, args.seed)
    summary.to_csv(out_dir / "zone_summary.csv", index=False)
    paired = pd.concat(
        [
            paired_with_ci(results, reference, args.bootstrap, args.seed)
            for reference in ("zone-map", "tirex2")
        ],
        ignore_index=True,
    )
    paired.to_csv(out_dir / "zone_paired.csv", index=False)

    print("\nRelative Güte je Zonierung und Termin — Feld-Bootstrap, 95 %-Intervall:")
    for _, row in summary.sort_values(["zoning", "label", "model"]).iterrows():
        print(
            f"{row['zoning']:3s} {row['label']} {row['model']:11s} "
            f"n={row['n_field_years']:2d}/{row['n_fields']:2d}  "
            f"Muster gepoolt {_ci(row, 'skill_pooled')} %  "
            f"Paare {_ci(row, 'pair_sign', '{:.2f}')}  "
            f"Rang {_ci(row, 'rank', '{:.2f}')}  "
            f"Spreizung {_ci(row, 'spread_gmean', '{:.2f}')}"
        )
    print("\nGepaart gegen die Zonenkarte (positiv = Modell besser):")
    for _, row in paired[paired["reference"] == "zone-map"].iterrows():
        print(
            f"{row['zoning']:3s} {row['label']} {row['model']:11s} n={row['n_field_years']:2d}  "
            f"Δ Muster {_ci(row, 'd_skill_pooled')} pp  "
            f"Δ Paare {_ci(row, 'd_pair_sign', '{:+.2f}')}  "
            f"Siege {_ci(row, 'win_share', '{:.2f}')}"
        )
    print(f"\nwrote {out_dir}")


if __name__ == "__main__":
    main()
