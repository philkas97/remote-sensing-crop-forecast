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

A date belongs to the season harvested next: a season's cut opens on 1 August of the
year before, so a date from 1 August on uses the next season's interior pixels.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.pixels import PixelField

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


def season_of(day: date) -> int:
    """The harvest year whose cut a date belongs to (cuts open on 1 August)."""
    return day.year + 1 if day.month >= 8 else day.year


def field_mean_frame(
    field: PixelField,
    point_frame: pd.DataFrame,
    target: str = "lai",
    min_observed_fraction: float = MIN_OBSERVED_FRACTION,
) -> pd.DataFrame:
    """The field-mean curve on the point series' grid, with the site's weather."""
    seasons = np.array([season_of(d) for d in field.dates])
    values = np.full(len(field.dates), np.nan)
    for season in np.unique(seasons):
        mask = field.interior.get(int(season))
        if mask is None or not mask.any():
            continue
        columns = np.flatnonzero(seasons == season)
        block = field.lai[mask][:, columns]
        observed = np.isfinite(block).mean(axis=0)
        with np.errstate(invalid="ignore"):
            means = np.nanmean(np.where(np.isfinite(block), block, np.nan), axis=0)
        values[columns] = np.where(observed >= min_observed_fraction, means, np.nan)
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
    seasons = np.array([season_of(d) for d in field.dates])
    in_parcel = np.zeros((len(field.rows), len(field.dates)), dtype=bool)
    for year, year_mask in field.interior.items():
        in_parcel[np.ix_(year_mask, seasons == year)] = True
    for index in np.flatnonzero(mask):
        values = np.where(in_parcel[index], field.lai[index], np.nan)
        yield int(index), _on_point_grid(field.dates, values, point_frame, target)


def _on_point_grid(
    dates: list[date], values: np.ndarray, point_frame: pd.DataFrame, target: str
) -> pd.DataFrame:
    grid = point_frame.index
    readings = pd.Series(values, index=pd.DatetimeIndex(dates)).dropna()
    step = grid[1] - grid[0] if len(grid) > 1 else pd.Timedelta(days=5)
    edges = grid.append(pd.DatetimeIndex([grid[-1] + step]))
    bins = np.searchsorted(edges.values, readings.index.values, side="right") - 1
    keep = (bins >= 0) & (bins < len(grid))
    binned = readings[keep].groupby(bins[keep]).mean()

    series = pd.Series(np.nan, index=grid)
    series.iloc[binned.index.to_numpy()] = binned.to_numpy()
    observed = series.notna().astype(int)

    keep_columns = [c for c in point_frame.columns if c not in SPECTRAL_COLUMNS]
    frame = point_frame[keep_columns].copy()
    frame.insert(0, "observed", observed)
    frame.insert(0, target, series)
    return frame
