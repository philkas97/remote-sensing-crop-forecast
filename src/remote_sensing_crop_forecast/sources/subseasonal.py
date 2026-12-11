"""ECMWF's extended-range ensemble (EC46) at a point, via Open-Meteo's seasonal API.

SEAS5 and EC46 became open data in October 2025 and Open-Meteo serves both without a
key. Verified live on 2026-12-02 (`docs/research/data-sources.md`, §2.4):

- `models=ecmwf_ec46`, `daily=...`, `forecast_days=46`: 46 days from today. Each
  variable comes as the plain name **plus** `<name>_member01` .. `_member50`. The
  plain name is the *control run*, not the ensemble mean (on 15 Jan 2027 at the
  Marchfeld: plain -5.6 degC, mean of the 50 members +1.6). So there are 51
  exchangeable members, and none of them is the mean.
- `weekly=temperature_2m_anomaly,precipitation_anomaly`: the ensemble-mean departure
  from the model's own climate, per Monday-to-Sunday week, degC and mm per week; six
  weeks filled. That anomaly is free of the model's bias at the point, which is what
  lets us use EC46 without reforecasts.
- The response carries no run time. A run is identified here by the UTC date it was
  fetched on, which is also part of its cache key, so a new day refetches.
- `past_days` reaches back only about a month; the API keeps no archive of earlier
  runs. A backtest therefore needs our own archive, written from today on
  (`scripts/subseasonal_outlook.py --archive`).
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

import numpy as np

from remote_sensing_crop_forecast.models import EC46Run
from remote_sensing_crop_forecast.sources.base import HttpSource, SourceError

EC46_DAILY = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "et0_fao_evapotranspiration",
]
EC46_WEEKLY_ANOMALY = ["temperature_2m_anomaly", "precipitation_anomaly"]
EC46_MEMBERS = 51


class EC46Source(HttpSource):
    namespace = "open_meteo_seasonal"

    def fetch(self, lat: float, lon: float, today: date | None = None) -> EC46Run:
        today = today or datetime.now(UTC).date()
        daily, weekly = self.fetch_payloads(lat, lon, today)
        return parse(daily, weekly, today)

    def fetch_payloads(
        self, lat: float, lon: float, today: date
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """The raw daily and weekly responses, as they are archived."""
        base = {"latitude": lat, "longitude": lon, "models": "ecmwf_ec46", "timezone": "UTC"}
        url = self.settings.open_meteo_seasonal_url
        daily_params = {**base, "daily": ",".join(EC46_DAILY), "forecast_days": 46}
        weekly_params = {**base, "weekly": ",".join(EC46_WEEKLY_ANOMALY), "forecast_days": 46}
        daily = self.get_json(
            url, daily_params, cache_key={"url": url, **daily_params, "run": today}
        )
        weekly = self.get_json(
            url, weekly_params, cache_key={"url": url, **weekly_params, "run": today}
        )
        return daily, weekly


def parse(daily_payload: dict[str, Any], weekly_payload: dict[str, Any], fetched: date) -> EC46Run:
    daily = daily_payload.get("daily")
    weekly = weekly_payload.get("weekly")
    if not daily or not weekly:
        raise SourceError("Open-Meteo seasonal response lacks a daily or weekly block")
    days = [date.fromisoformat(t[:10]) for t in daily["time"]]
    members: dict[str, np.ndarray] = {}
    for name in EC46_DAILY:
        columns = [daily.get(name)] + [
            daily.get(f"{name}_member{i:02d}") for i in range(1, EC46_MEMBERS)
        ]
        if any(c is None for c in columns):
            raise SourceError(f"EC46 response lacks members of {name}")
        members[name] = np.array([[np.nan if v is None else float(v) for v in c] for c in columns])
    weeks = [date.fromisoformat(t[:10]) for t in weekly["time"]]
    anomalies = {
        name: np.array([np.nan if v is None else float(v) for v in weekly[name]])
        for name in EC46_WEEKLY_ANOMALY
    }
    return EC46Run(fetched, days, members, weeks, anomalies)


__all__ = ["EC46_DAILY", "EC46_MEMBERS", "EC46_WEEKLY_ANOMALY", "EC46Source", "parse"]
