"""Deviation windows: a pixel's departure from its field mean (ADR-0013, ticket P4).

The pixel forecast is the field forecast times one plus the pixel's relative
departure. Relative, not in LAI units, as the zone map has always been applied
(`zones.zone_departure`): a weak corner holding a tenth less canopy holds a tenth
less of a ripening field too, and its gap closes towards the harvest by itself.

Rows are one per interior pixel and horizon step of a season and forecast date. The
features place the pixel *within its field*, and none reads the forecast date or
later:

* its departure so far this season: over the last 30 days, its trend over 60, and
  over 120 days;
* its standing in earlier seasons, the zone map per pixel: each earlier season's
  near-peak LAI inside that season's own crop window (`zones.season_peak`) relative
  to the field, averaged;
* its distance to the season's parcel edge;
* the field: how uneven it is so far, its level at the forecast date;
* when: lead, day of year of the forecast date, the crop calendar's level now and at
  the target, the crop.

A step counts as a target only where the field mean reaches `MIN_FIELD_LAI`: on bare
soil a share of almost nothing is noise.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.forecast.crops import CROP_CALENDARS
from remote_sensing_crop_forecast.forecast.pixel_series import MIN_OBSERVED_FRACTION, season_of
from remote_sensing_crop_forecast.pixels import PixelField
from remote_sensing_crop_forecast.zones import prior_years, season_peak

DEVIATION_FEATURES: tuple[str, ...] = (
    "dev_recent",
    "n_recent",
    "dev_trend",
    "dev_season",
    "standing",
    "standing_years",
    "edge_m",
    "field_spread",
    "field_level",
    "lead_days",
    "origin_doy",
    "calendar_now",
    "calendar_target",
    "crop_index",
)

#: The `crop_index` feature: a crop calendar's position in `crops.CROP_CALENDARS`.
CROP_INDEX: dict[str, int] = {key: index for index, key in enumerate(CROP_CALENDARS)}

#: Field-mean LAI below which a step is bare soil and no target.
MIN_FIELD_LAI = 0.5

#: A relative departure is clipped to this range: a pixel at three times its field is
#: a retrieval artefact or a different surface, not a stronger stand.
DEVIATION_CLIP = (-1.0, 2.0)

RECENT_DAYS = 30
TREND_DAYS = 60
SEASON_DAYS = 120

#: Metres per degree of latitude (and of longitude at the equator).
METRES_PER_DEGREE = 111_132.0


@dataclass(frozen=True)
class DeviationRows:
    """Feature rows, targets and where each row came from."""

    X: np.ndarray
    #: Relative departure at the target step; NaN when built without targets.
    y: np.ndarray
    #: Index into the `PixelField`'s pixels.
    pixel: np.ndarray
    target_date: np.ndarray
    origin: date
    season: int


def pixel_matrix(field: PixelField, grid: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Every pixel's LAI on the 5-day grid, `(n_pixels, n_steps)`, and each step's season.

    Readings are averaged per bin `[grid[i], grid[i+1])` as in a point series. A reading
    from a season in which the pixel lay outside the site's parcel is a gap.
    """
    seasons = np.array([season_of(d) for d in field.dates])
    in_parcel = np.zeros(field.lai.shape, dtype=bool)
    for year, mask in field.interior.items():
        in_parcel[np.ix_(mask, seasons == year)] = True
    values = np.where(in_parcel, field.lai, np.nan)

    step = grid[1] - grid[0] if len(grid) > 1 else pd.Timedelta(days=5)
    edges = grid.append(pd.DatetimeIndex([grid[-1] + step]))
    bins = np.searchsorted(edges.values, pd.DatetimeIndex(field.dates).values, side="right") - 1
    matrix = np.full((values.shape[0], len(grid)), np.nan)
    for b in np.unique(bins):
        if 0 <= b < len(grid):
            with np.errstate(invalid="ignore"), _quiet():
                matrix[:, b] = np.nanmean(values[:, bins == b], axis=1)
    step_season = np.array([season_of(d.date()) for d in grid])
    return matrix, step_season


def deviation_rows(
    field: PixelField,
    grid: pd.DatetimeIndex,
    season: int,
    origin: date,
    horizon_end: date,
    *,
    with_target: bool = True,
    calendar: Callable[[date], float] | None = None,
    crop_index: int = 0,
) -> DeviationRows:
    """Rows for every interior pixel of `season` and every step after `origin`."""
    interior = field.interior.get(season)
    empty = DeviationRows(
        X=np.zeros((0, len(DEVIATION_FEATURES))),
        y=np.zeros(0),
        pixel=np.zeros(0, dtype=np.int64),
        target_date=np.zeros(0, dtype="datetime64[ns]"),
        origin=origin,
        season=season,
    )
    if interior is None or not interior.any():
        return empty

    matrix, _ = pixel_matrix(field, grid)
    pixels = np.flatnonzero(interior)
    block = matrix[pixels]
    covered = np.isfinite(block).mean(axis=0) >= MIN_OBSERVED_FRACTION
    with _quiet():
        field_mean = np.where(covered, np.nanmean(block, axis=0), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        relative = np.where(field_mean >= MIN_FIELD_LAI, block / field_mean - 1.0, np.nan)
    relative = np.clip(relative, *DEVIATION_CLIP)

    step = grid[1] - grid[0] if len(grid) > 1 else pd.Timedelta(days=5)
    origin_ts = pd.Timestamp(origin)
    past = (grid + step) <= origin_ts
    targets = (grid > origin_ts) & (grid <= pd.Timestamp(horizon_end))
    if not targets.any():
        return empty

    def window(days: int) -> np.ndarray:
        return np.asarray(past & (grid >= origin_ts - pd.Timedelta(days=days)), dtype=bool)

    recent = window(RECENT_DAYS)
    with _quiet():
        dev_recent = np.nanmean(relative[:, recent], axis=1)
        dev_season = np.nanmean(relative[:, window(SEASON_DAYS)], axis=1)
        spread = float(np.nanstd(dev_recent)) if np.isfinite(dev_recent).any() else np.nan
    n_recent = np.isfinite(relative[:, recent]).sum(axis=1).astype(float)
    dev_trend = _slopes(relative[:, window(TREND_DAYS)], grid[window(TREND_DAYS)])
    standing, standing_years = _standing(field, season)
    edge = _edge_distance(field, season)
    before = np.flatnonzero(past & np.isfinite(field_mean))
    level = float(field_mean[before[-1]]) if before.size else np.nan

    target_steps = np.flatnonzero(targets)
    per_pixel = np.column_stack(
        [
            dev_recent,
            n_recent,
            dev_trend,
            dev_season,
            standing[pixels],
            standing_years[pixels],
            edge[pixels],
            np.full(len(pixels), spread),
            np.full(len(pixels), level),
        ]
    )
    calendar_now = calendar(origin) if calendar is not None else np.nan
    rows_X, rows_y, rows_pixel, rows_date = [], [], [], []
    for s in target_steps:
        target_day = grid[s]
        keep = np.isfinite(relative[:, s]) if with_target else np.ones(len(pixels), dtype=bool)
        if not keep.any():
            continue
        lead = float((target_day - origin_ts).days)
        when = np.array(
            [
                lead,
                float(origin.timetuple().tm_yday),
                calendar_now,
                calendar(target_day.date()) if calendar is not None else np.nan,
                float(crop_index),
            ]
        )
        rows_X.append(np.column_stack([per_pixel[keep], np.tile(when, (int(keep.sum()), 1))]))
        rows_y.append(relative[keep, s] if with_target else np.full(int(keep.sum()), np.nan))
        rows_pixel.append(pixels[keep])
        rows_date.append(np.full(int(keep.sum()), target_day.to_datetime64()))
    if not rows_X:
        return empty
    return DeviationRows(
        X=np.vstack(rows_X),
        y=np.concatenate(rows_y),
        pixel=np.concatenate(rows_pixel),
        target_date=np.concatenate(rows_date),
        origin=origin,
        season=season,
    )


def zone_map_forecast(rows: DeviationRows) -> np.ndarray:
    """The farm's zone map carried forward: each pixel's prior standing, 0 if none."""
    standing = rows.X[:, DEVIATION_FEATURES.index("standing")]
    carried: np.ndarray = np.nan_to_num(standing, nan=0.0)
    return carried


def _standing(field: PixelField, season: int) -> tuple[np.ndarray, np.ndarray]:
    """Each pixel's near-peak LAI relative to its field, averaged over earlier seasons."""
    seasons = np.array([season_of(d) for d in field.dates])
    rows = []
    for year in prior_years(season, field.interior):
        mask = field.interior[year]
        if not mask.any():
            continue
        values = np.where(mask[:, None] & (seasons == year)[None, :], field.lai, np.nan)
        peak, _ = season_peak(values, field.dates, year, cells=mask)
        if np.isfinite(peak).sum() < 2:
            continue
        centre = float(np.nanmean(peak))
        if centre <= 0:
            continue
        rows.append(peak / centre - 1.0)
    n = len(field.rows)
    if not rows:
        return np.full(n, np.nan), np.zeros(n)
    stack = np.vstack(rows)
    with _quiet():
        return np.nanmean(stack, axis=0), np.isfinite(stack).sum(axis=0).astype(float)


def _edge_distance(field: PixelField, season: int) -> np.ndarray:
    """Metres from each pixel centre to the season parcel's boundary."""
    import shapely
    from shapely.geometry import shape

    parcel = field.parcels.get(season)
    if parcel is None or not parcel.geometry:
        return np.full(len(field.rows), np.nan)
    scale_lon = METRES_PER_DEGREE * math.cos(math.radians(field.lat))

    def to_metres(coords: np.ndarray) -> np.ndarray:
        out = np.empty_like(coords)
        out[:, 0] = (coords[:, 0] - field.lon) * scale_lon
        out[:, 1] = (coords[:, 1] - field.lat) * METRES_PER_DEGREE
        return out

    boundary = shapely.transform(shape(parcel.geometry).boundary, to_metres)
    points = shapely.points(
        (field.pixel_lon - field.lon) * scale_lon, (field.pixel_lat - field.lat) * METRES_PER_DEGREE
    )
    distances: np.ndarray = np.asarray(shapely.distance(points, boundary), dtype=float)
    return distances


def _slopes(values: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
    """Least-squares slope per row, per 30 days, over its finite values."""
    out = np.full(values.shape[0], np.nan)
    if values.shape[1] < 2:
        return out
    days = (dates - dates[0]).days.to_numpy(dtype=float)
    for index, row in enumerate(values):
        finite = np.isfinite(row)
        if finite.sum() < 2:
            continue
        x = days[finite] - days[finite].mean()
        denominator = float((x * x).sum())
        if denominator > 0:
            out[index] = float((x * (row[finite] - row[finite].mean())).sum() / denominator) * 30
    return out


@contextmanager
def _quiet() -> Iterator[None]:
    """Silence numpy's "mean of empty slice" for all-NaN columns, which are expected."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        yield
