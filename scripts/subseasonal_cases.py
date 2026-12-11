"""Build the case table the sub-seasonal post-processing is fitted and scored on.

    uv run --extra s2s python scripts/subseasonal_cases.py

One row per region, Thursday run (2015-2025), lead week (1-6) and target (``tm``,
``rr``): what was observed, how the fixed references scored on it, and every
predictor on the normal-score scale of ``subseasonal_calibration``:

    z_obs       the observed week                     (the regression's target)
    f_trend     the trend-shifted climatology          (``subseasonal.annual_slope``)
    f_trend40   the same with the slope of 40 years' annual means (steadier)
    f_ens_*     the bias-corrected ensemble mean, per model (members' mean normal score)
    f_sd_*      the members' spread on that scale
    f_nb_*      the model's standardised anomaly over the 3 x 3 cells around the point
    f_persist   last week's observed anomaly of the target
    f_tm30      last 30 days' temperature anomaly
    f_rr30      last 30 days' precipitation anomaly
    f_cwb60     last 60 days' climatic water balance (RR - Hargreaves ET0): soil moisture

Bias correction and the model's climatology use only the other years' runs within
+-21 days of the date (leave one year out), as in ``subseasonal_ec46_backtest.py``,
whose arms ``trend``, ``ec46`` and ``ec46_cal`` are recomputed here so every new
method is paired with them on the same rows. Writes data/subseasonal/cases.pkl.
"""

from __future__ import annotations

import argparse
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast import subseasonal as ss
from remote_sensing_crop_forecast import subseasonal_calibration as sc
from remote_sensing_crop_forecast.config import settings
from remote_sensing_crop_forecast.drought import hargreaves_et0
from remote_sensing_crop_forecast.models import EnsembleDaily, PointQuery
from remote_sensing_crop_forecast.sources.s2s import BOTH, load_daily_cached
from remote_sensing_crop_forecast.sources.weather import GeoSphereSource

#: target -> (S2S group, weekly operation, multiplicative correction)
TARGETS = {"tm": ("t2m", "mean", False), "rr": ("tp", "sum", True)}
CLIM_WINDOW_DAYS = 21
#: years behind the steadier trend reference ``f_trend40`` (``f_trend``: the 20 of the
#: climatology)
TREND_YEARS = 40
FIRST_OBS = date(1961, 1, 1)


def spartacus(source: GeoSphereSource, lat: float, lon: float) -> pd.DataFrame:
    end = date.today() - timedelta(days=2)
    query = PointQuery(lat=lat, lon=lon, start=FIRST_OBS, end=end)
    series = source.fetch_daily(query, parameters=["TN", "TX", "TM", "RR"])
    index = pd.DatetimeIndex([t.replace(tzinfo=None) for t in series.timestamps]).normalize()
    frame = pd.DataFrame(
        {k: pd.to_numeric(v, errors="coerce") for k, v in series.variables.items()}, index=index
    )
    et0 = hargreaves_et0(
        frame.TN.to_numpy(),
        frame.TX.to_numpy(),
        frame.TM.to_numpy(),
        lat,
        frame.index.dayofyear.to_numpy(),
    )
    frame["cwb"] = frame.RR - et0
    frame = frame.rename(columns={"TM": "tm", "RR": "rr", "TX": "tx", "TN": "tn"})
    return frame[["tm", "rr", "cwb", "tx", "tn"]]


#: Forecast periods: label -> (first day of the run, length in days). The six Quest
#: weeks, and fortnights 3-4 and 5-6: averaging two weeks keeps more of a weak signal.
WEEKS = {str(k): (4 + 7 * (k - 1), 7) for k in ss.LEAD_WEEKS}
FORTNIGHTS = {"3-4": (18, 14), "5-6": (32, 14)}


def forward(daily: pd.Series, days: int, operation: str) -> pd.Series:
    """Value of the ``days`` days starting at each date (NaN if any is missing)."""
    rolled = daily.rolling(days, min_periods=days)
    out = rolled.sum() if operation == "sum" else rolled.mean()
    return out.shift(-(days - 1))


def period_fields(
    files: list[EnsembleDaily], operation: str, periods: dict[str, tuple[int, int]]
) -> dict[str, Any]:
    """Thursday runs as period values: init -> period -> (members, lat, lon)."""
    out: dict[date, dict[str, np.ndarray]] = {}
    for f in files:
        for k, init in enumerate(f.inits):
            if init.weekday() != 3:
                continue
            values = np.asarray(f.values[k], dtype=float)  # (member, day, lat, lon)
            blocks = {}
            for label, (first, length) in periods.items():
                block = values[:, first : first + length]
                blocks[label] = block.sum(axis=1) if operation == "sum" else block.mean(axis=1)
            out[init] = blocks
    return {"runs": out, "latitude": files[0].latitude, "longitude": files[0].longitude}


def observations(cache: Path) -> dict[str, pd.DataFrame]:
    """SPARTACUS at the regions' points since 1961, kept as a pickle after the first fetch."""
    if cache.exists():
        return pd.read_pickle(cache)  # type: ignore[no-any-return]
    with GeoSphereSource() as source:
        frames = {r: spartacus(source, lat, lon) for r, (lat, lon) in ss.REGIONS.items()}
    cache.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(frames, cache)
    return frames


def neighbourhood(shape: tuple[int, int], i: int, j: int) -> list[tuple[int, int]]:
    return [
        (a, b)
        for a in range(max(i - 1, 0), min(i + 2, shape[0]))
        for b in range(max(j - 1, 0), min(j + 2, shape[1]))
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/subseasonal/cases.pkl"))
    parser.add_argument("--origins", nargs="+", default=["ecmwf"])
    parser.add_argument("--last", type=date.fromisoformat, default=date(2025, 12, 31))
    parser.add_argument("--fortnights", action="store_true", help="add periods 3-4 and 5-6")
    parser.add_argument(
        "--austria-mean", action="store_true", help="add the mean of the nine regions"
    )
    parser.add_argument("--obs-cache", type=Path, default=Path("data/subseasonal/obs.pkl"))
    args = parser.parse_args()
    periods = {**WEEKS, **(FORTNIGHTS if args.fortnights else {})}

    root = Path(settings.s2s_dir)
    fields: dict[tuple[str, str], dict[str, Any]] = {}
    for origin in args.origins:
        for _, (group, operation, _) in TARGETS.items():
            # EC46 came first, one file per variable; the other models in one file
            # with both (``s2s_fetch.py --combined``)
            paths = sorted((root / origin / group).glob("*.grib")) or sorted(
                (root / origin / BOTH).glob("*.grib")
            )
            if not paths:
                raise SystemExit(f"No {origin}/{group} files under {root}; run s2s_fetch.py")
            files = [load_daily_cached(p, group) for p in paths]
            fields[(origin, group)] = period_fields(files, operation, periods)
            print(origin, group, len(fields[(origin, group)]["runs"]), "runs", flush=True)
    primary = args.origins[0]

    rows: list[dict[str, Any]] = []
    frames = observations(args.obs_cache)
    # (name, observations, the points whose nearest cells make its forecast)
    regions = [(r, frames[r], [p]) for r, p in ss.REGIONS.items()]
    if args.austria_mean:
        mean = sum(frames.values()) / len(frames)  # type: ignore[arg-type]
        regions.append(("Österreich (Mittel)", mean, list(ss.REGIONS.values())))
    for region, frame, points in regions:
        t0 = time.time()
        windows = {
            "f_tm30": sc.rolling_window(frame.tm, 30, "mean"),
            "f_rr30": sc.rolling_window(frame.rr, 30, "sum"),
            "f_cwb60": sc.rolling_window(frame.cwb, 60, "sum"),
        }
        for target, (group, operation, multiplicative) in TARGETS.items():
            daily = frame[target]
            series = {
                label: forward(daily, length, operation) for label, (_, length) in periods.items()
            }
            last_week = sc.rolling_window(daily, 7, operation)
            inits = sorted(d for d in fields[(primary, group)]["runs"] if d <= args.last)
            start_obs = {
                lead: np.array(
                    [
                        series[lead].get(pd.Timestamp(d) + pd.Timedelta(days=first), np.nan)
                        for d in inits
                    ]
                )
                for lead, (first, _) in periods.items()
            }
            at_init = {
                d: {
                    "f_persist": sc.window_anomaly(last_week, pd.Timestamp(d)),
                    **{n: sc.window_anomaly(r, pd.Timestamp(d)) for n, r in windows.items()},
                }
                for d in inits
            }
            for lead, (first, _) in periods.items():
                weeks = series[lead]
                obs = start_obs[lead]
                per_origin = {}
                for origin in args.origins:
                    fld = fields[(origin, group)]
                    shape = (len(fld["latitude"]), len(fld["longitude"]))
                    own = [
                        ss.nearest_cell(fld["latitude"], fld["longitude"], la, lo)
                        for la, lo in points
                    ]
                    cells = neighbourhood(shape, *own[0]) if len(own) == 1 else sorted(set(own))
                    rows_i = np.array([c[0] for c in own])
                    cols_j = np.array([c[1] for c in own])
                    members, grid = [], []
                    for d in inits:
                        run = fld["runs"].get(d)
                        if run is None:
                            members.append(None)
                            grid.append(np.full(len(cells), np.nan))
                            continue
                        w = run[lead]
                        members.append(w[:, rows_i, cols_j].mean(axis=1))
                        grid.append(np.array([w[:, a, b].mean() for a, b in cells]))
                    means = np.array([np.nan if m is None else m.mean() for m in members])
                    spread = np.array([np.nan if m is None else m.var(ddof=1) for m in members])
                    per_origin[origin] = (members, means, spread, np.array(grid))

                idx = pd.DatetimeIndex(inits)
                years, doy = idx.year.to_numpy(), idx.dayofyear.to_numpy()
                for k, d in enumerate(inits):
                    start = pd.Timestamp(d) + pd.Timedelta(days=first)
                    members, means, spread, grid = per_origin[primary]
                    if not np.isfinite(obs[k]) or not np.isfinite(means[k]):
                        continue
                    gap = np.abs(doy - doy[k])
                    window = (np.minimum(gap, 365 - gap) <= CLIM_WINDOW_DAYS) & (years != years[k])
                    near = window & np.isfinite(obs) & np.isfinite(means)
                    if near.sum() < 20:
                        continue
                    raw, cyears = ss.climatology(weeks, start)
                    if not np.isfinite(raw).all():
                        continue
                    q = ss.bounds(raw)
                    observed = ss.categorize(obs[k], q)
                    if np.isnan(observed).any():
                        continue
                    shifted = ss.trend_samples(
                        raw, cyears, start.year, ss.annual_slope(weeks, start.year)
                    )
                    shifted40 = ss.trend_samples(
                        raw, cyears, start.year, ss.annual_slope(weeks, start.year, TREND_YEARS)
                    )
                    if multiplicative:
                        shifted = np.clip(shifted, 0.0, None)
                        shifted40 = np.clip(shifted40, 0.0, None)
                    row: dict[str, Any] = {
                        "region": region,
                        "target": target,
                        "lead": lead,
                        "init": d,
                        "year": d.year,
                        "doy": int(doy[k]),
                        "season": ss.SEASONS[start.month],
                        "z_obs": float(sc.pit_z(obs[k], raw)[0]),
                        "f_trend": float(np.mean(sc.pit_z(shifted, raw))),
                        "f_trend40": float(np.mean(sc.pit_z(shifted40, raw))),
                        **{f"c{n}": float(observed[n]) for n in range(5)},
                        **at_init[d],
                        "rps_clim": ss.rps(ss.UNIFORM, observed),
                        "rps_trend": ss.rps(ss.probabilities(shifted, q), observed),
                        "rps_trend40": ss.rps(ss.probabilities(shifted40, q), observed),
                    }
                    for origin, (mem, mns, spr, grd) in per_origin.items():
                        ok = window & np.isfinite(obs) & np.isfinite(mns)
                        if mem[k] is None or ok.sum() < 20:
                            continue
                        model_mean, obs_mean = float(mns[ok].mean()), float(obs[ok].mean())
                        corrected = ss.bias_corrected(mem[k], model_mean, obs_mean, multiplicative)
                        zm = sc.pit_z(corrected, raw)
                        cell_sd = grd[ok].std(axis=0, ddof=1)
                        nb = (grd[k] - grd[ok].mean(axis=0)) / np.where(
                            cell_sd > 0, cell_sd, np.nan
                        )
                        row[f"f_ens_{origin}"] = float(zm.mean())
                        row[f"f_sd_{origin}"] = float(zm.std(ddof=1))
                        row[f"f_nb_{origin}"] = float(np.nanmean(nb))
                        if origin != primary:
                            continue
                        if multiplicative:
                            ratio = obs_mean / model_mean if model_mean > 0 else 1.0
                            calibrated = ss.scale_climatology(raw, mns[k] * ratio - raw.mean())
                        else:
                            errors = obs[ok] - (mns[ok] - model_mean + obs_mean)
                            inflation = float(
                                np.sqrt(np.mean(errors**2) / max(np.mean(spr[ok]), 1e-9))
                            )
                            calibrated = ss.bias_corrected(
                                mem[k],
                                model_mean,
                                obs_mean,
                                False,
                                float(np.clip(inflation, 0.5, 3.0)),
                            )
                        row["rps_ec46"] = ss.rps(ss.probabilities(corrected, q), observed)
                        row["rps_ec46_cal"] = ss.rps(ss.probabilities(calibrated, q), observed)
                    rows.append(row)
        print(f"{region}: {time.time() - t0:.0f} s", flush=True)

    cases = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cases.to_pickle(args.out)
    print(f"{len(cases)} cases -> {args.out}")
    print(cases.filter(like="f_").describe().round(2).to_string())


if __name__ == "__main__":
    main()
