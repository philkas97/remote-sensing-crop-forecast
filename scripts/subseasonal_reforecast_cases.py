"""Cases calibrated against the EC46 reforecasts (step 2): hindcasts and real-time runs.

    uv run --extra s2s python scripts/subseasonal_reforecast_cases.py

ECMWF reruns every EC46 model date for the 20 years before it (``s2s_fetch.py
--reforecasts --combined``: 10 perturbed members, ``data/s2s/ecmwf/refc-both/``). That
gives two things the real-time runs alone cannot:

* a model climate from the same model version (``M-climate``): each member is mapped
  to its percentile among the reforecasts of its model date and the two around it, the
  way ECMWF's own anomaly products are made. Operational: the reforecasts of a run in
  year Y cover Y-20..Y-1, so nothing of the year being forecast goes in;
* about twenty times as many training cases: every reforecast is a forecast of a past
  week that can be verified against SPARTACUS (1995-2024 in all).

Hindcast rows (``kind == "hindcast"``) are scored against the same reforecast years
(their own year left out), so observed and model normal scores share one climate.
Real-time rows (``kind == "realtime"``) use the observed 20-year climatology of
``subseasonal_cases.py`` unchanged, so they pair with its rows and its ``rps_ec46_cal``.

Columns as in ``subseasonal_cases.py`` (f_trend, z_obs, c0..c4, f_persist, f_tm30,
f_rr30, f_cwb60), plus ``f_ens``/``f_sd`` (the members' normal scores in the M-climate)
and, for real-time rows, ``f_ens10``/``f_sd10`` (the first ten members, like the
reforecasts). Writes data/subseasonal/refc_cases.pkl.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast import subseasonal as ss
from remote_sensing_crop_forecast import subseasonal_calibration as sc
from remote_sensing_crop_forecast.config import settings
from remote_sensing_crop_forecast.sources.s2s import BOTH, load_daily_cached

sys.path.insert(0, str(Path(__file__).parent))
from subseasonal_cases import (
    FORTNIGHTS,
    TARGETS,
    TREND_YEARS,
    WEEKS,
    forward,
    observations,
    period_fields,
)

PERIODS = {**WEEKS, **FORTNIGHTS}
#: model dates either side whose reforecasts join the M-climate (ECMWF uses a window too)
NEIGHBOUR_DAYS = (-7, 7)


def reforecast_runs(root: Path, group: str, operation: str) -> dict[str, Any]:
    """model date -> {"hdates": [date], "years": arr, label: (year, member, lat, lon)}."""
    runs: dict[date, dict[str, Any]] = {}
    lat = lon = None
    for path in sorted(root.glob("*.grib")):
        f = load_daily_cached(path, group, model_year=int(path.stem[:4]))
        lat, lon = f.latitude, f.longitude
        by_model: dict[date, list[int]] = defaultdict(list)
        for k, md in enumerate(f.model_dates or []):
            by_model[md].append(k)
        for md, ks in by_model.items():
            ks = sorted(ks, key=lambda k: f.inits[k])
            values = np.asarray(f.values[ks], dtype=float)  # (year, member, day, lat, lon)
            entry: dict[str, Any] = {
                "hdates": [f.inits[k] for k in ks],
                "years": np.array([f.inits[k].year for k in ks]),
            }
            for label, (first, length) in PERIODS.items():
                block = values[:, :, first : first + length]
                entry[label] = block.sum(axis=2) if operation == "sum" else block.mean(axis=2)
            runs[md] = entry
    return {"runs": runs, "latitude": lat, "longitude": lon}


def init_anomalies(rolled: pd.Series, ends: pd.DatetimeIndex) -> np.ndarray:
    """``sc.window_anomaly`` for many dates at once."""
    x = rolled.reindex(ends).to_numpy(dtype=float)
    ref = np.stack(
        [
            rolled.reindex(ends - pd.DateOffset(years=j)).to_numpy(dtype=float)
            for j in range(1, ss.CLIM_YEARS + 1)
        ],
        axis=1,
    )
    n = np.isfinite(ref).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nanmean(ref, axis=1)
        sd = np.nanstd(ref, axis=1, ddof=1)
        out = (x - mean) / sd
    out[(n < ss.CLIM_YEARS // 2) | ~(sd > 0)] = np.nan
    return out


def ols_slope(years: np.ndarray, values: np.ndarray) -> float:
    ok = np.isfinite(values)
    if ok.sum() < ss.CLIM_YEARS // 2:
        return 0.0
    dy = years[ok] - years[ok].mean()
    return float(np.sum(dy * (values[ok] - values[ok].mean())) / np.sum(dy**2))


def scored(
    obs: float,
    raw: np.ndarray,
    shifted: np.ndarray,
    shifted40: np.ndarray,
    multiplicative: bool,
) -> dict[str, Any] | None:
    """z_obs, f_trend(40), the observed quintile and the reference scores; None if unusable."""
    if not np.isfinite(obs) or not np.isfinite(raw).all():
        return None
    q = ss.bounds(raw)
    observed = ss.categorize(obs, q)
    if np.isnan(observed).any():
        return None
    if multiplicative:
        shifted = np.clip(shifted, 0.0, None)
        shifted40 = np.clip(shifted40, 0.0, None)
    return {
        "z_obs": float(sc.pit_z(obs, raw)[0]),
        "f_trend": float(np.mean(sc.pit_z(shifted, raw))),
        "f_trend40": float(np.mean(sc.pit_z(shifted40, raw))),
        **{f"c{n}": float(observed[n]) for n in range(5)},
        "rps_clim": ss.rps(ss.UNIFORM, observed),
        "rps_trend": ss.rps(ss.probabilities(shifted, q), observed),
        "rps_trend40": ss.rps(ss.probabilities(shifted40, q), observed),
    }


def member_scores(members: np.ndarray, mclim: np.ndarray) -> tuple[float, float]:
    z = sc.pit_z(members, mclim)
    return float(z.mean()), float(z.std(ddof=1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/subseasonal/refc_cases.pkl"))
    parser.add_argument("--refc", type=Path, default=None, help="reforecast folder")
    parser.add_argument("--obs-cache", type=Path, default=Path("data/subseasonal/obs.pkl"))
    parser.add_argument("--targets", nargs="+", default=list(TARGETS))
    args = parser.parse_args()

    root = Path(settings.s2s_dir)
    refc_dir = args.refc or root / "ecmwf" / f"refc-{BOTH}"
    frames = observations(args.obs_cache)
    rows: list[dict[str, Any]] = []
    for target in args.targets:
        group, operation, multiplicative = TARGETS[target]
        t0 = time.time()
        refc = reforecast_runs(refc_dir, group, operation)
        rt_paths = sorted((root / "ecmwf" / group).glob("*.grib"))
        realtime = period_fields(
            [load_daily_cached(p, group) for p in rt_paths], operation, PERIODS
        )["runs"]
        model_dates = sorted(refc["runs"])
        print(f"{target}: {len(model_dates)} model dates, {time.time() - t0:.0f} s", flush=True)
        for region, (lat, lon) in ss.REGIONS.items():
            frame = frames[region]
            daily = frame[target]
            i, j = ss.nearest_cell(refc["latitude"], refc["longitude"], lat, lon)
            windows = {
                "f_persist": sc.rolling_window(daily, 7, operation),
                "f_tm30": sc.rolling_window(frame.tm, 30, "mean"),
                "f_rr30": sc.rolling_window(frame.rr, 30, "sum"),
                "f_cwb60": sc.rolling_window(frame.cwb, 60, "sum"),
            }
            all_inits = sorted(
                {pd.Timestamp(h) for md in model_dates for h in refc["runs"][md]["hdates"]}
                | {pd.Timestamp(md) for md in model_dates}
            )
            index = pd.DatetimeIndex(all_inits)
            at_init = pd.DataFrame(
                {n: init_anomalies(r, index) for n, r in windows.items()}, index=index
            )
            for label, (first, length) in PERIODS.items():
                series = forward(daily, length, operation)
                annual = series.groupby(series.index.year).mean()
                for md in model_dates:
                    run = refc["runs"][md]
                    years, hdates = run["years"], run["hdates"]
                    x = run[label][:, :, i, j]  # (year, member)
                    pool_v, pool_y = [x.ravel()], [np.repeat(years, x.shape[1])]
                    for dd in NEIGHBOUR_DAYS:
                        other = refc["runs"].get(md + timedelta(days=dd))
                        if other is not None:
                            xo = other[label][:, :, i, j]
                            pool_v.append(xo.ravel())
                            pool_y.append(np.repeat(other["years"], xo.shape[1]))
                    mv, my = np.concatenate(pool_v), np.concatenate(pool_y)
                    starts = pd.DatetimeIndex(
                        [pd.Timestamp(h) + pd.Timedelta(days=first) for h in hdates]
                    )
                    o = series.reindex(starts).to_numpy(dtype=float)
                    clim = np.stack(
                        [
                            series.reindex(starts + pd.Timedelta(days=off)).to_numpy(dtype=float)
                            for off in ss.CLIM_OFFSETS
                        ],
                        axis=1,
                    )  # (year, offset)
                    ann = annual.reindex(years).to_numpy(dtype=float)
                    years40 = np.arange(years.max() + 1 - TREND_YEARS, years.max() + 1)
                    ann40 = annual.reindex(years40).to_numpy(dtype=float)
                    base = {"region": region, "target": target, "lead": label}
                    for a, h in enumerate(years):
                        if not np.isfinite(x[a]).all():  # 32-day runs before May 2015
                            continue
                        keep = years != h
                        raw = clim[keep].ravel()
                        slope = ols_slope(years[keep], ann[keep])
                        dy = h - np.repeat(years[keep], clim.shape[1])
                        slope40 = ols_slope(years40[years40 != h], ann40[years40 != h])
                        row = scored(
                            o[a], raw, raw + slope * dy, raw + slope40 * dy, multiplicative
                        )
                        if row is None:
                            continue
                        f_ens, f_sd = member_scores(x[a], mv[my != h])
                        hd = pd.Timestamp(hdates[a])
                        rows.append(
                            {
                                **base,
                                "kind": "hindcast",
                                "init": hdates[a],
                                "model_date": md,
                                "year": int(h),
                                "doy": hd.dayofyear,
                                "season": ss.SEASONS[(starts[a]).month],
                                **row,
                                **at_init.loc[hd].to_dict(),
                                "f_ens": f_ens,
                                "f_sd": f_sd,
                            }
                        )
                    rt = realtime.get(md)
                    if rt is None:
                        continue
                    start = pd.Timestamp(md) + pd.Timedelta(days=first)
                    raw, cyears = ss.climatology(series, start)
                    shifted, shifted40 = (
                        ss.trend_samples(
                            raw, cyears, start.year, ss.annual_slope(series, start.year, n)
                        )
                        for n in (ss.CLIM_YEARS, TREND_YEARS)
                    )
                    row = scored(series.get(start, np.nan), raw, shifted, shifted40, multiplicative)
                    if row is None:
                        continue
                    members = rt[label][:, i, j]
                    if not np.isfinite(members).all() or not np.isfinite(mv).any():
                        continue
                    f_ens, f_sd = member_scores(members, mv)
                    f_ens10, f_sd10 = member_scores(members[:10], mv)
                    rows.append(
                        {
                            **base,
                            "kind": "realtime",
                            "init": md,
                            "model_date": md,
                            "year": md.year,
                            "doy": pd.Timestamp(md).dayofyear,
                            "season": ss.SEASONS[start.month],
                            **row,
                            **at_init.loc[pd.Timestamp(md)].to_dict(),
                            "f_ens": f_ens,
                            "f_sd": f_sd,
                            "f_ens10": f_ens10,
                            "f_sd10": f_sd10,
                            "refc_years": f"{years.min()}-{years.max()}",
                        }
                    )
            print(f"  {target} {region}: {time.time() - t0:.0f} s", flush=True)

    cases = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cases.to_pickle(args.out)
    print(f"{len(cases)} cases -> {args.out}")
    print(cases.groupby(["kind", "target"]).size())


if __name__ == "__main__":
    main()
