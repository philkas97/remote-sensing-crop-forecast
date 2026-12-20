"""Series from the pixel store, in the point-series format (ADR-0013, ticket P3).

A point series is a 5-day grid with the target, an `observed` flag, the bands and
indices at the point, and the site's weather and soil. The field-mean curve and a
pixel's own curve are built on the same grid with the same rules, so the v2 loader
(`forecast.evaluate`) reads them unchanged:

* acquisitions in a bin `[grid[i], grid[i+1])` are averaged; an empty bin is a gap:
  `observed` 0 and no value, as in the point series on disk. Gaps are filled later,
  inside the context of one forecast (`dataset._interpolate_rows`). Filled here, over
  the whole record, a gap before the forecast date would carry the next reading after it
  (P8c);
* weather and soil are the field's and are taken from the site's point series;
* the point's own bands and indices are dropped: they describe one pixel, not the field
  or another pixel, and nothing downstream may mix them in.

* haze spikes are struck per curve at the scenes, with the whole record, and beside the
  target stands what was known at each step's end (`quality.as_of`): a forecast's context
  is despiked with scenes up to its date only, a truth with all of them.

A date belongs to the season whose crop is in the ground (`season_of`): to this year's
until that crop's calendar ends, and to the next year's after it. A cereal's ends on
31 July, so August counts towards what is sown next; maize, soybean, beet, potato and
grassland keep their August and September.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from datetime import date

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.forecast.crops import calendar_for
from remote_sensing_crop_forecast.forecast.quality import (
    AS_OF_SUFFIX,
    DEFAULT_MIN_DEVIATION,
    despike,
    known_at_step_end,
)
from remote_sensing_crop_forecast.pixels import PixelField, SeasonParcel

#: Point-series columns that describe the point's own pixel: dropped.
SPECTRAL_COLUMNS = frozenset(
    {
        "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12",
        "ndvi", "evi", "evi2", "savi", "msavi2", "ndre", "cire", "ndmi", "ndwi", "nbr",
        "kndvi", "nirv", "gcvi", "mtci", "ireci", "lai", "fapar", "fcover", "observed",
    }
)  # fmt: skip

#: A date enters the field mean when at least this share of the season's interior
#: pixels had a usable reading; fewer, and a cloud edge would decide the mean.
MIN_OBSERVED_FRACTION = 0.5


#: A season ends on this day at the earliest: the cereals' last harvest. Also where the
#: parcel of a year is unknown, or its crop has no calendar.
EARLIEST_SEASON_END = (7, 31)


def season_of(day: date, parcels: Mapping[int, SeasonParcel | None]) -> int:
    """The harvest year of the season `day` belongs to, by the crop of that year."""
    parcel = parcels.get(day.year)
    calendar = None if parcel is None else calendar_for(parcel.snar_code)
    end = max(EARLIEST_SEASON_END, calendar.horizon_end) if calendar else EARLIEST_SEASON_END
    return day.year + int((day.month, day.day) > end)


def reading_seasons(field: PixelField) -> np.ndarray:
    """The season of each of the field's acquisition dates."""
    return np.array([season_of(day, field.parcels) for day in field.dates], dtype=int)


def field_mean_frame(
    field: PixelField,
    point_frame: pd.DataFrame,
    target: str = "lai",
    min_observed_fraction: float = MIN_OBSERVED_FRACTION,
) -> pd.DataFrame:
    """The field-mean curve on the point series' grid, with the site's weather."""
    seasons = reading_seasons(field)
    values = np.full(len(field.dates), np.nan)
    for season in np.unique(seasons):
        mask = field.interior.get(int(season))
        if mask is None or not mask.any():
            continue
        columns = np.flatnonzero(seasons == season)
        block = field.lai[mask][:, columns]
        observed = np.isfinite(block).mean(axis=0)
        enough = (observed > 0) & (observed >= min_observed_fraction)
        means = np.full(len(columns), np.nan)
        means[enough] = np.nanmean(block[:, enough], axis=0)
        values[columns] = means
    return _on_point_grid(field.dates, values, point_frame, target)


def pixel_frames(
    field: PixelField,
    point_frame: pd.DataFrame,
    season: int,
    target: str = "lai",
) -> Iterator[tuple[int, pd.DataFrame]]:
    """Each interior pixel of `season` as `(pixel index, series)` on the point grid.

    The series covers the pixel's whole record, not only the season: its earlier
    seasons are its history. Readings from seasons in which the pixel lay outside the
    site's parcel are gaps, because they belong to another field and crop.
    """
    mask = field.interior.get(season)
    if mask is None:
        return
    own = readings_in_parcel(field)
    for index in np.flatnonzero(mask):
        yield int(index), _on_point_grid(field.dates, own[index], point_frame, target)


def readings_in_parcel(field: PixelField) -> np.ndarray:
    """`field.lai` with the readings gone that were taken while the pixel lay outside the
    site's parcel of that season: they belong to another field."""
    seasons = reading_seasons(field)
    in_parcel = np.zeros(field.lai.shape, dtype=bool)
    for year, mask in field.interior.items():
        in_parcel[np.ix_(mask, seasons == year)] = True
    own: np.ndarray = np.where(in_parcel, field.lai, np.nan)
    return own


def despiked_steps(
    dates: list[date], values: np.ndarray, grid: pd.DatetimeIndex, target: str = "lai"
) -> tuple[np.ndarray, np.ndarray]:
    """One curve's scenes on `grid`, haze spikes struck: judged with the whole record, and
    as known at the end of each step (`quality.as_of`). A step `[grid[i], grid[i+1])` is
    the mean of its scenes, NaN without one."""
    order = np.argsort(np.array([day.toordinal() for day in dates], dtype=int), kind="stable")
    scenes = np.asarray(values, dtype=float)[order]
    stamps = pd.DatetimeIndex(dates)[order]
    step = grid[1] - grid[0] if len(grid) > 1 else pd.Timedelta(days=5)
    edges = grid.append(pd.DatetimeIndex([grid[-1] + step]))
    bins = np.searchsorted(edges.values, stamps.values, side="right") - 1
    cleaned = scenes
    if target in DEFAULT_MIN_DEVIATION:
        cleaned = despike(scenes, min_absolute_deviation=DEFAULT_MIN_DEVIATION[target])
    known = known_at_step_end(scenes, cleaned, bins)

    def on_grid(series: np.ndarray) -> np.ndarray:
        keep = np.isfinite(series) & (bins >= 0) & (bins < len(grid))
        count = np.bincount(bins[keep], minlength=len(grid))
        total = np.bincount(bins[keep], weights=series[keep], minlength=len(grid))
        out = np.full(len(grid), np.nan)
        np.divide(total, count, out=out, where=count > 0)
        return out

    return on_grid(cleaned), on_grid(known)


def _on_point_grid(
    dates: list[date], values: np.ndarray, point_frame: pd.DataFrame, target: str
) -> pd.DataFrame:
    series, known = despiked_steps(dates, values, point_frame.index, target)
    keep_columns = [
        c for c in point_frame.columns if c.removesuffix(AS_OF_SUFFIX) not in SPECTRAL_COLUMNS
    ]
    frame = point_frame[keep_columns].copy()
    frame.insert(0, f"observed{AS_OF_SUFFIX}", np.isfinite(known).astype(int))
    frame.insert(0, f"{target}{AS_OF_SUFFIX}", known)
    frame.insert(0, "observed", np.isfinite(series).astype(int))
    frame.insert(0, target, series)
    return frame
