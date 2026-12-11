"""PoC: what a weekly outlook for Austrian farming regions knows without a weather model.

    uv run python scripts/subseasonal_backtest.py

Scores three references on SPARTACUS at the regions in ``subseasonal.REGIONS``, for
lead weeks 1-6 from every Thursday, the AI Weather Quest way (quintiles, RPSS):

- ``climatology``: the 100 samples of the 20 previous years, unchanged (RPSS ~ 0).
- ``trend``: those samples carried to the forecast year along the linear trend of
  the 20 years' annual means (``subseasonal.annual_slope``).
- ``persistence``: trend, plus alpha x last week's anomaly, fitted per region,
  target, lead and season on the fit years only.
- ``persistence_no_trend``: the same on the unchanged climatology. Measured first
  run: a per-point, per-week trend over 20 years is noise that costs RPSS 0.10 on
  rain (and sends rain samples below zero); this arm separates persistence from it.

These are the bar EC46 has to clear once enough of its runs are archived. Targets:
weekly mean temperature (``tm``), precipitation (``rr``) and climatic water balance
(``cwb`` = RR - Hargreaves ET0, the only ET0 SPARTACUS supports).

Writes docs/research/subseasonal/baselines.csv and prints the pooled table.
"""

from __future__ import annotations

import argparse
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast import subseasonal as ss
from remote_sensing_crop_forecast.drought import hargreaves_et0
from remote_sensing_crop_forecast.models import PointQuery
from remote_sensing_crop_forecast.sources.weather import GeoSphereSource

METHODS = ("climatology", "trend", "persistence", "persistence_no_trend")


def daily_frame(
    source: GeoSphereSource, lat: float, lon: float, first: int, last: int
) -> pd.DataFrame:
    query = PointQuery(lat=lat, lon=lon, start=date(first, 1, 1), end=date(last, 12, 31))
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
    return frame.rename(columns={"TM": "tm", "RR": "rr"})[["tm", "rr", "cwb"]]


def anchor(weeks: pd.Series, start: pd.Timestamp) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw, years = ss.climatology(weeks, start)
    shifted = ss.trend_samples(raw, years, start.year, ss.annual_slope(weeks, start.year))
    if weeks.name in ("rr",):
        shifted = np.clip(shifted, 0.0, None)
    return raw, years, shifted


def bootstrap(
    fc: np.ndarray, clim: np.ndarray, rng: np.random.Generator, n: int = 1000
) -> tuple[float, float]:
    idx = rng.integers(0, len(fc), size=(n, len(fc)))
    scores = 1.0 - fc[idx].sum(axis=1) / clim[idx].sum(axis=1)
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", nargs=2, type=int, default=[2005, 2014])
    parser.add_argument("--test", nargs=2, type=int, default=[2015, 2025])
    parser.add_argument("--out", type=Path, default=Path("docs/research/subseasonal/baselines.csv"))
    args = parser.parse_args()

    first = args.fit[0] - ss.CLIM_YEARS - 1
    last_day = pd.Timestamp(f"{args.test[1]}-12-31")
    fit_inits = pd.date_range(f"{args.fit[0]}-01-01", f"{args.fit[1]}-12-31", freq="W-THU")
    test_inits = pd.date_range(f"{args.test[0]}-01-01", f"{args.test[1]}-12-31", freq="W-THU")

    records = []  # one row per region, target, lead, init: RPS per method
    with GeoSphereSource() as source:
        for region, (lat, lon) in ss.REGIONS.items():
            start_time = time.time()
            frame = daily_frame(source, lat, lon, first, args.test[1])
            for target, operation in ss.OPERATION.items():
                weeks = ss.weekly(frame[target], operation).rename(target)
                for lead in ss.LEAD_WEEKS:

                    def anomalies(init: pd.Timestamp, trend: bool) -> tuple[float, float]:
                        last_week = init - pd.Timedelta(days=7)
                        start = ss.week_start(init, lead)  # noqa: B023
                        raw_last, _, shifted_last = anchor(weeks, last_week)  # noqa: B023
                        raw_now, _, shifted_now = anchor(weeks, start)  # noqa: B023
                        ref_last = shifted_last if trend else raw_last
                        ref_now = shifted_now if trend else raw_now
                        return (
                            float(weeks.get(last_week, np.nan) - ref_last.mean()),  # noqa: B023
                            float(weeks.get(start, np.nan) - ref_now.mean()),  # noqa: B023
                        )

                    fits: dict[tuple[str, bool], ss.Persistence] = {}
                    for trend in (True, False):
                        pairs = pd.DataFrame(
                            [
                                (*anomalies(i, trend), ss.SEASONS[ss.week_start(i, lead).month])
                                for i in fit_inits
                            ],
                            columns=["x", "y", "season"],
                        )
                        for season, group in pairs.groupby("season"):
                            fits[(str(season), trend)] = ss.Persistence.fit(
                                group.x.to_numpy(), group.y.to_numpy()
                            )

                    for init in test_inits:
                        start = ss.week_start(init, lead)
                        if start + pd.Timedelta(days=6) > last_day:
                            continue
                        raw, _, shifted = anchor(weeks, start)
                        observed = weeks.get(start, np.nan)
                        if not np.isfinite(observed) or not np.isfinite(raw).all():
                            continue
                        q = ss.bounds(raw)
                        obs = ss.categorize(observed, q)
                        if np.isnan(obs).any():
                            continue
                        season = ss.SEASONS[start.month]
                        x_trend, _ = anomalies(init, True)
                        x_raw, _ = anomalies(init, False)
                        x_trend = 0.0 if np.isnan(x_trend) else x_trend
                        x_raw = 0.0 if np.isnan(x_raw) else x_raw
                        probs = {
                            "climatology": ss.probabilities(raw, q),
                            "trend": ss.probabilities(shifted, q),
                            "persistence": ss.probabilities(
                                fits[(season, True)].apply(shifted, x_trend), q
                            ),
                            "persistence_no_trend": ss.probabilities(
                                fits[(season, False)].apply(raw, x_raw), q
                            ),
                        }
                        row = {"region": region, "target": target, "lead": lead, "init": init,
                               "season": season, "clim": ss.rps(ss.UNIFORM, obs)}  # fmt: skip
                        row.update({m: ss.rps(p, obs) for m, p in probs.items()})
                        records.append(row)
            print(f"{region}: {time.time() - start_time:.0f} s", flush=True)

    scores = pd.DataFrame(records)
    rng = np.random.default_rng(0)
    rows = []
    for (target, lead, season), group in [
        *((k, g) for k, g in scores.groupby(["target", "lead", "season"])),
        *(((t, ld, "all"), g) for (t, ld), g in scores.groupby(["target", "lead"])),
    ]:
        per_init = group.groupby("init")[["clim", *METHODS]].sum()
        for method in METHODS:
            lo, hi = bootstrap(per_init[method].to_numpy(), per_init["clim"].to_numpy(), rng)
            rows.append({
                "target": target, "lead": lead, "season": season, "method": method,
                "n_inits": len(per_init), "n": len(group),
                "rpss": 1.0 - per_init[method].sum() / per_init["clim"].sum(), "lo": lo, "hi": hi,
            })  # fmt: skip
    table = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.4f")
    show = table[table.season == "all"].pivot_table(
        index=["target", "lead"], columns="method", values="rpss"
    )
    print(show.round(3).to_string())
    jja = table[(table.season == "JJA")].pivot_table(
        index=["target", "lead"], columns="method", values="rpss"
    )
    print("\nJJA only\n" + jja.round(3).to_string())


if __name__ == "__main__":
    main()
