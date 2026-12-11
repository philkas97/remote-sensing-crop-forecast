"""The EC46 outlook at a site, as features for the correction (v2, ADR-0011).

The table holds one row per EC46 run (Thursday 00 UTC, 46 days): the ensemble mean of
daily 2 m temperature and precipitation and the ensemble spread of temperature, on the
1.5 degree grid of the S2S archive around Austria (`scripts/ec46_outlook_table.py`
builds it from ADR-0009's GRIBs). Nothing here fetches.

A forecast made on a date uses the latest run at or before it, at most a week old: what
was on the table that day. Its daily values become **anomalies against the model's own
climate**: the mean of the runs of the *other* years within a week of the same
calendar date, at the same lead day and cell. That removes the model's bias the way
the sub-seasonal PoC's `ec46_cal` does, without a single observation, and leaves the
forecast year out of its own climate. The correction trees then decide how far to
trust it, against the calendar and everything else they see.

Per horizon step, from the day after the forecast date up to the step (at most to the
run's last day):

* ``fc_tm_anom``  mean temperature anomaly, K
* ``fc_rr_anom``  summed precipitation anomaly, mm
* ``fc_tm_sd``    mean ensemble spread of temperature, K (how sure the run is)
* ``fc_cover``    share of those days the run covers (1 up to day 45; the 32-day runs
                  before May 2015 stop at day 31)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

#: Days in an EC46 run (day 0 is the start date).
RUN_DAYS = 46
#: How old a run may be on the forecast date.
MAX_RUN_AGE_DAYS = 7
#: Runs of other years within this many calendar days form the model climate.
CLIMATE_WINDOW_DAYS = 7
COLUMNS = ("fc_tm_anom", "fc_rr_anom", "fc_tm_sd", "fc_cover")


@dataclass
class OutlookTable:
    """EC46 runs on a regular grid: `(run, day, latitude, longitude)` arrays."""

    inits: pd.DatetimeIndex
    latitude: np.ndarray
    longitude: np.ndarray
    tm: np.ndarray
    tm_sd: np.ndarray
    rr: np.ndarray
    _climate: dict[int, dict[str, np.ndarray]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.inits = pd.DatetimeIndex(self.inits).normalize()
        shape = (len(self.inits), RUN_DAYS, len(self.latitude), len(self.longitude))
        for name in ("tm", "tm_sd", "rr"):
            array = np.asarray(getattr(self, name), dtype=float)
            if array.shape != shape:
                raise ValueError(f"{name} has shape {array.shape}, expected {shape}")
            setattr(self, name, array)
        order = np.argsort(self.inits.values)
        self.inits = self.inits[order]
        self.tm, self.tm_sd, self.rr = self.tm[order], self.tm_sd[order], self.rr[order]

    # -- choosing and reading a run --------------------------------------------------

    def run_for(self, origin: pd.Timestamp) -> pd.Timestamp | None:
        """The latest run at or before `origin`, if it is at most a week old."""
        position = int(self.inits.searchsorted(pd.Timestamp(origin).normalize(), side="right"))
        if position == 0:
            return None
        init = self.inits[position - 1]
        if (pd.Timestamp(origin).normalize() - init).days > MAX_RUN_AGE_DAYS:
            return None
        return pd.Timestamp(init)

    def site_series(
        self, lat: float, lon: float, init: pd.Timestamp
    ) -> dict[str, np.ndarray] | None:
        """The run's daily values at a site, bilinear between the four cells around it."""
        weights = self._weights(lat, lon)
        if weights is None:
            return None
        index = int(self.inits.get_loc(pd.Timestamp(init).normalize()))
        return {name: _apply(getattr(self, name)[index], weights) for name in ("tm", "tm_sd", "rr")}

    def anomalies(self, lat: float, lon: float, init: pd.Timestamp) -> dict[str, np.ndarray] | None:
        """Daily temperature and rain anomalies of a run at a site, and its spread."""
        weights = self._weights(lat, lon)
        if weights is None:
            return None
        index = int(self.inits.get_loc(pd.Timestamp(init).normalize()))
        climate = self._climate_for(index)
        if climate is None:
            return None
        return {
            "tm": _apply(self.tm[index] - climate["tm"], weights),
            "rr": _apply(self.rr[index] - climate["rr"], weights),
            "tm_sd": _apply(self.tm_sd[index], weights),
        }

    # -- features --------------------------------------------------------------------

    def features(
        self, lat: float, lon: float, origin: pd.Timestamp, steps: pd.DatetimeIndex
    ) -> dict[str, np.ndarray]:
        """`COLUMNS` per step, NaN where there is no run, no climate or no grid."""
        empty = {name: np.full(len(steps), np.nan) for name in COLUMNS}
        init = self.run_for(origin)
        if init is None:
            return empty
        series = self.anomalies(lat, lon, init)
        if series is None:
            return empty
        first = (pd.Timestamp(origin).normalize() - init).days + 1
        out = {name: np.full(len(steps), np.nan) for name in COLUMNS}
        for i, step in enumerate(pd.DatetimeIndex(steps).normalize()):
            last = (step - init).days
            if last < first:
                continue
            days = np.arange(first, min(last, RUN_DAYS - 1) + 1)
            covered = days[np.isfinite(series["tm"][days])] if days.size else days
            if covered.size == 0:
                continue
            out["fc_tm_anom"][i] = float(np.mean(series["tm"][covered]))
            out["fc_rr_anom"][i] = float(np.sum(series["rr"][covered]))
            out["fc_tm_sd"][i] = float(np.mean(series["tm_sd"][covered]))
            out["fc_cover"][i] = covered.size / (last - first + 1)
        return out

    # -- internals -------------------------------------------------------------------

    def _climate_for(self, index: int) -> dict[str, np.ndarray] | None:
        if index not in self._climate:
            init = self.inits[index]
            doy = self.inits.dayofyear.to_numpy()
            distance = np.abs(doy - init.dayofyear)
            distance = np.minimum(distance, 365 - distance)
            picked = (distance <= CLIMATE_WINDOW_DAYS) & (self.inits.year != init.year)
            if not picked.any():
                return None
            with np.errstate(invalid="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # a day no other year reaches
                self._climate[index] = {
                    "tm": np.nanmean(self.tm[picked], axis=0),
                    "rr": np.nanmean(self.rr[picked], axis=0),
                }
        return self._climate[index]

    def _weights(self, lat: float, lon: float) -> list[tuple[int, int, float]] | None:
        rows = _bracket(self.latitude, lat)
        cols = _bracket(self.longitude, lon)
        if rows is None or cols is None:
            return None
        return [(r, c, wr * wc) for r, wr in rows for c, wc in cols if wr * wc > 0]

    # -- files -----------------------------------------------------------------------

    def save(self, path: Path | str) -> None:
        np.savez_compressed(
            path,
            inits=np.array([d.date().isoformat() for d in self.inits]),
            latitude=self.latitude,
            longitude=self.longitude,
            tm=self.tm.astype(np.float32),
            tm_sd=self.tm_sd.astype(np.float32),
            rr=self.rr.astype(np.float32),
        )

    @classmethod
    def load(cls, path: Path | str) -> OutlookTable:
        z = np.load(path)
        return cls(
            inits=pd.DatetimeIndex(z["inits"].astype(str)),
            latitude=z["latitude"],
            longitude=z["longitude"],
            tm=z["tm"],
            tm_sd=z["tm_sd"],
            rr=z["rr"],
        )


def _bracket(axis: np.ndarray, value: float) -> list[tuple[int, float]] | None:
    """The one or two grid indices around `value` and their linear weights."""
    axis = np.asarray(axis, dtype=float)
    low, high = float(axis.min()), float(axis.max())
    if not low <= value <= high:
        return None
    order = np.argsort(axis)
    position = float(np.interp(value, axis[order], np.arange(len(axis))))
    below = int(np.floor(position))
    fraction = position - below
    if fraction == 0:
        return [(int(order[below]), 1.0)]
    return [(int(order[below]), 1 - fraction), (int(order[below + 1]), fraction)]


def _apply(field_: np.ndarray, weights: list[tuple[int, int, float]]) -> np.ndarray:
    """`(day, lat, lon)` -> `(day,)` at the site."""
    return np.asarray(sum(w * field_[:, r, c] for r, c, w in weights), dtype=float)


__all__ = ["COLUMNS", "MAX_RUN_AGE_DAYS", "RUN_DAYS", "OutlookTable"]
