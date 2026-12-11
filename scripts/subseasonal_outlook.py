"""PoC: today's EC46 outlook for Austrian farming regions, as quintile probabilities.

    uv run python scripts/subseasonal_outlook.py            # print the outlook
    uv run python scripts/subseasonal_outlook.py --archive  # and keep today's raw run

EC46's raw values are a 36 km model's climate, not SPARTACUS at 1 km; without
reforecasts that bias cannot be estimated per lead. What can be used is its weekly
ensemble-mean *anomaly*, computed by the model against its own climate.

- Temperature: each week's centre is SPARTACUS's climatological mean plus that
  anomaly, with the spread of the 51 members around their own mean. No trend on
  top: the anomaly is taken against the model's reforecasts of roughly the same 20
  years, so it already carries the warming the model knows about, and adding the
  annual-mean trend (worth +0.028 RPSS without a model) would count it twice.
  Open-Meteo does not state the reforecast period; that is an assumption.
- Precipitation: the SPARTACUS climatology scaled by the anomaly
  (``subseasonal.scale_climatology`` says why the members' spread is not used).

Both are counted into SPARTACUS's quintiles. No water balance yet: the API serves no
anomaly for ET0.

``--archive`` writes the raw responses to data/subseasonal/ec46/<UTC date>/<region>.json.
The API keeps no earlier runs, so this archive is the only way to a backtest; run it
daily (cron or launchd).
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast import subseasonal as ss
from remote_sensing_crop_forecast.models import PointQuery
from remote_sensing_crop_forecast.sources.subseasonal import EC46Source, parse
from remote_sensing_crop_forecast.sources.weather import GeoSphereSource

TARGETS = {
    # target: (EC46 daily variable, EC46 weekly anomaly, non-negative)
    "tm": ("temperature_2m_mean", "temperature_2m_anomaly", False),
    "rr": ("precipitation_sum", "precipitation_anomaly", True),
}


def spartacus_weeks(
    source: GeoSphereSource, lat: float, lon: float, today: date
) -> dict[str, pd.Series]:
    query = PointQuery(
        lat=lat, lon=lon, start=date(today.year - 22, 1, 1), end=today - timedelta(days=2)
    )
    series = source.fetch_daily(query, parameters=["TM", "RR"])
    index = pd.DatetimeIndex([t.replace(tzinfo=None) for t in series.timestamps]).normalize()
    tm = pd.Series(pd.to_numeric(series.variables["TM"], errors="coerce"), index=index)
    rr = pd.Series(pd.to_numeric(series.variables["RR"], errors="coerce"), index=index)
    return {"tm": ss.weekly(tm, "mean"), "rr": ss.weekly(rr, "sum")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", action="store_true")
    parser.add_argument("--root", type=Path, default=Path("data/subseasonal/ec46"))
    parser.add_argument("--out", type=Path, default=None, help="CSV of the outlook")
    args = parser.parse_args()

    today = datetime.now(UTC).date()
    rows = []
    with EC46Source() as ec46, GeoSphereSource() as geosphere:
        for region, (lat, lon) in ss.REGIONS.items():
            daily, weekly = ec46.fetch_payloads(lat, lon, today)
            if args.archive:
                path = args.root / today.isoformat() / f"{region}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"lat": lat, "lon": lon, "fetched": today.isoformat(),
                                            "daily": daily, "weekly": weekly}))  # fmt: skip
            run = parse(daily, weekly, today)
            obs_weeks = spartacus_weeks(geosphere, lat, lon, today)
            days = pd.DatetimeIndex(run.days)
            for monday in run.weeks:
                start = pd.Timestamp(monday)
                if start.date() <= today:  # only weeks wholly in the future
                    continue
                in_week = (days >= start) & (days < start + pd.Timedelta(days=7))
                if in_week.sum() < 7:
                    continue
                lead_days = (start.date() - today).days
                for target, (variable, anomaly_name, nonneg) in TARGETS.items():
                    anomaly = run.anomalies[anomaly_name][run.weeks.index(monday)]
                    members = run.members[variable][:, in_week]
                    if not np.isfinite(anomaly) or not np.isfinite(members).all():
                        continue
                    member_weeks = members.mean(axis=1) if target == "tm" else members.sum(axis=1)
                    raw, _ = ss.climatology(obs_weeks[target], start)
                    if not np.isfinite(raw).all():
                        continue
                    q = ss.bounds(raw)
                    samples = (
                        ss.scale_climatology(raw, anomaly)
                        if nonneg
                        else ss.recentre(member_weeks, raw.mean() + anomaly)
                    )
                    probs = ss.probabilities(samples, q)
                    rows.append({
                        "region": region, "week": start.date(), "lead_days": lead_days,
                        "target": target, "anomaly": round(float(anomaly), 2),
                        "p_low": round(float(probs[0]), 2), "p_high": round(float(probs[4]), 2),
                        "likely": int(np.argmax(probs)) + 1,
                    })  # fmt: skip
    table = pd.DataFrame(rows)
    if args.out:
        table.to_csv(args.out, index=False)
    with pd.option_context("display.width", 160, "display.max_rows", 200):
        print(f"EC46 via Open-Meteo, fetched {today}; quintiles of SPARTACUS 20-year climate")
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
