"""Backtest harness: how well can we predict a growth curve we already know?

Scores every forecaster on the same windows so the comparison is like-for-like, and
always includes the baselines. A foundation model that cannot beat persistence on
this data is not earning its inference cost, and only running both reveals that.

Results are reported per target, because a single averaged number across LAI and
NDVI would be meaningless — they live on different scales.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.collect import PointCollector
from remote_sensing_crop_forecast.forecast.baselines import DEFAULT_BASELINES, Baseline
from remote_sensing_crop_forecast.forecast.crop_cycle import cycle_bounds, season_bounds
from remote_sensing_crop_forecast.forecast.crops import season_start
from remote_sensing_crop_forecast.forecast.dataset import (
    ForecastWindow,
    build_windows,
    is_named_origin,
    windows_at_origins,
    windows_from_frame,
    windows_over_history,
)
from remote_sensing_crop_forecast.forecast.departure import (
    AlertRule,
    EdgeForecast,
    read_departure,
)
from remote_sensing_crop_forecast.forecast.events import read_events
from remote_sensing_crop_forecast.forecast.features import FeatureSpec
from remote_sensing_crop_forecast.forecast.metrics import evaluate_forecast
from remote_sensing_crop_forecast.forecast.quality import AS_OF_SUFFIX, as_of
from remote_sensing_crop_forecast.models import PointQuery

if TYPE_CHECKING:
    from remote_sensing_crop_forecast.forecast.season_model import CropProfile
    from remote_sensing_crop_forecast.sampling import SampleSite

logger = logging.getLogger(__name__)


def collect_point_year_windows(
    point_years: Sequence[tuple[float, float, int]],
    spec: FeatureSpec,
    stride: int = 1,
    green_up_focus_days: int | None = None,
    progress_every: int | None = None,
    restrict_to_cycle: bool = False,
    include_radar: bool = False,
    crop_by_point_year: Mapping[tuple[float, float, int], tuple[str | None, str | None]]
    | None = None,
) -> list[ForecastWindow]:
    """Fetch each (lat, lon, year) exactly as given and slice it into windows.

    Takes explicit point-years rather than a point list crossed with a year list,
    because a stratified sample assigns each point its own year: crossing 473 sampled
    points against eight years would request 3784 point-seasons of which 480 were
    ever collected, and every one of the rest is an uncached live fetch. Everything
    that *was* collected is cached, so re-running a sweep with a different
    `FeatureSpec` costs no network at all.

    `crop_by_point_year` maps `(lat, lon, year)` to `(crop_group, snar_code)` and
    switches the fetch from the fixed calendar season to `cycle_bounds` — the range
    `scripts/build_dataset.py collect --cycle` actually collected. It matters twice,
    and both times only for autumn-sown crops (24 % of the nationwide sample):

    * **Cache.** The requested dates are part of the cache key. A winter cereal
      collected as 1 Aug 2023 - 31 Oct 2024 and then asked for as 1 Mar - 31 Oct 2024
      is a guaranteed miss on every such point, which is the trap
      `season_bounds`' own docstring describes. Spring crops are unaffected: their
      cycle bounds are byte-identical to their season bounds.
    * **Content.** A winter cereal is sown the previous September. Windowing from
      1 March throws that establishment away — the half of the stand's history
      docs/research/forecasting.md ("Die Saison ist nicht der Kulturzyklus") measured
      as missing from every evaluation window.

    Left off by default so an existing sweep keeps asking for exactly what it asked
    for before; passing it is what makes a `--cycle` collection usable as it was
    collected.
    """
    windows: list[ForecastWindow] = []

    with PointCollector() as collector:
        for i, (lat, lon, year) in enumerate(point_years):
            if crop_by_point_year is not None and (lat, lon, year) in crop_by_point_year:
                group, snar_code = crop_by_point_year[(lat, lon, year)]
                start, end = cycle_bounds(year, group, snar_code)
            else:
                start, end = season_bounds(year, spec.season)
            query = PointQuery(lat=lat, lon=lon, start=start, end=end)
            bundle = collector.collect(query, include_soil=False, include_radar=include_radar)
            if bundle.errors:
                logger.warning("(%s, %s) %s: %s", lat, lon, year, bundle.errors)
            found = build_windows(
                bundle,
                spec,
                stride=stride,
                green_up_focus_days=green_up_focus_days,
                restrict_to_cycle=restrict_to_cycle,
            )
            logger.info("(%s, %s) %s -> %d windows", lat, lon, year, len(found))
            windows.extend(found)
            if progress_every and (i + 1) % progress_every == 0:
                print(
                    f"  collected {i + 1}/{len(point_years)} point-years, "
                    f"{len(windows)} windows so far",
                    flush=True,
                )

    return windows


def collect_windows(
    points: Sequence[tuple[float, float]],
    years: Sequence[int],
    spec: FeatureSpec,
    stride: int = 1,
    green_up_focus_days: int | None = None,
    restrict_to_cycle: bool = False,
) -> list[ForecastWindow]:
    """Fetch every given point in every given season and slice them into windows."""
    return collect_point_year_windows(
        [(lat, lon, year) for lat, lon in points for year in years],
        spec,
        stride=stride,
        green_up_focus_days=green_up_focus_days,
        restrict_to_cycle=restrict_to_cycle,
    )


def require_as_of(series_dir: Path | str) -> None:
    """Refuse stored series written before the as-of rule (`quality.as_of`).

    They were despiked over the whole record and do not say what was struck, so the last
    scene of a context read from them was judged by the scene after the forecast date.
    """
    for path in sorted(Path(series_dir).glob("*.csv.gz")):
        if f"lai{AS_OF_SUFFIX}" not in pd.read_csv(path, nrows=0).columns:
            raise ValueError(
                f"{path} has no as-of columns: its contexts would carry readings from after "
                "the forecast date. Rebuild it with scripts/rebuild_series.py."
            )


def load_site_windows(
    series_dir: Path | str,
    sites: Sequence[SampleSite],
    spec: FeatureSpec,
    *,
    years: Sequence[int] | None = None,
    stride: int = 1,
    green_up_focus_days: int | None = None,
    restrict_to_cycle: bool = False,
    require_vegetation_horizon: bool = False,
    history_context: bool = False,
    progress_every: int | None = None,
) -> list[ForecastWindow]:
    """Windows from the v3 site series on disk — no fetching, no cache reads.

    One site is one continuous multi-year frame carrying a crop *rotation*, but
    `windows_from_frame` scores against a single declared crop: it measures that
    crop's canopy collapse and emergence to decide which windows are defensible. So
    the frame is cut per year before it is sliced, and each cut is handed its own
    year's SNAR code. Cutting is what makes the rotation usable rather than a
    contradiction.

    Each year's cut opens on **1 August of the previous year**, the same bound
    `build_sites._collect_site` fetches on. A winter cereal's establishment happens
    in the autumn before the harvest year, and a context that starts in January
    would begin mid-stand — which is exactly the truncation the v3 layout exists to
    remove. Spring crops simply carry a longer run of bare-soil context, and that is
    site memory, not contamination.

    `history_context` decides how far back the context may reach. Off, the cut bounds
    both ends, so the context cannot exceed the season and tops out around 15 months.
    On, the horizon stays inside the cut but the context is drawn from the site's
    whole series, so `spec.context_length` can ask for years of previous cycles —
    which is the point of collecting sites continuously in the first place. See
    `windows_over_history`, including its note on `min_observed_fraction`.
    """
    series_dir = Path(series_dir)
    wanted = set(years) if years is not None else None
    windows: list[ForecastWindow] = []
    skipped_missing = 0

    for index, site in enumerate(sites, start=1):
        path = series_dir / f"{site.site_id}.csv.gz"
        if not path.exists():
            skipped_missing += 1
            continue

        frame = pd.read_csv(path, index_col="date", parse_dates=True)
        frame = frame.drop(columns=["site_id"], errors="ignore")
        per_site: list[ForecastWindow] = []

        for year, snar in sorted(site.crop_by_year.items()):
            if wanted is not None and year not in wanted:
                continue
            cut = frame.loc[f"{year - 1}-08-01" : f"{year}-12-31"]
            if cut.empty:
                continue
            if history_context:
                per_site.extend(
                    windows_over_history(
                        frame,
                        spec,
                        latitude=site.lat,
                        longitude=site.lon,
                        cycle_frame=cut,
                        crop_name=site.crop_names.get(year),
                        snar_code=snar,
                        stride=stride,
                        restrict_to_cycle=restrict_to_cycle,
                        require_vegetation_horizon=require_vegetation_horizon,
                    )
                )
            else:
                per_site.extend(
                    windows_from_frame(
                        cut,
                        spec,
                        latitude=site.lat,
                        longitude=site.lon,
                        crop_name=site.crop_names.get(year),
                        snar_code=snar,
                        stride=stride,
                        green_up_focus_days=green_up_focus_days,
                        restrict_to_cycle=restrict_to_cycle,
                        require_vegetation_horizon=require_vegetation_horizon,
                    )
                )

        windows.extend(_dedupe_overlap(per_site))

        if progress_every and index % progress_every == 0:
            print(f"[{index}/{len(sites)}] {len(windows)} windows", flush=True)

    if skipped_missing:
        logger.warning("%d of %d sites have no series on disk", skipped_missing, len(sites))
    return windows


def load_origin_windows(
    series_dir: Path | str,
    sites: Sequence[SampleSite],
    spec: FeatureSpec,
    *,
    years: Sequence[int],
    origins: Sequence[tuple[str, tuple[int, int]]],
    horizon_end: tuple[int, int],
    snar_codes: Sequence[str] | None = None,
    progress_every: int | None = None,
    every_step: bool = False,
) -> list[ForecastWindow]:
    """Calendar-anchored windows from the site series on disk.

    One window per site, harvest year and forecast date. `origins` and `horizon_end`
    are `(month, day)` pairs applied inside each year, so "mid-April to the end of
    July" is stated once and means the same date in every season — which is what
    makes the seasons comparable and what a sliding sweep cannot give.

    The context is the site's **whole** series, not the year's cut: the point of a
    continuous multi-year record is that a field's previous cycles are available to
    the forecast, and `spec.context_length` decides how much of it is used.

    `snar_codes` restricts which years of a site are scored — a rotation site carries
    maize in some years, and a winter-wheat study must not quietly score those.

    `every_step` (v3) puts an origin on every grid step from the first named origin
    to the season end (`dataset.windows_at_origins`); the named origins keep their
    labels and their windows.
    """
    series_dir = Path(series_dir)
    wanted_years = set(years)
    wanted_codes = frozenset(snar_codes) if snar_codes else None
    windows: list[ForecastWindow] = []
    skipped_missing = 0

    for index, site in enumerate(sites, start=1):
        path = series_dir / f"{site.site_id}.csv.gz"
        if not path.exists():
            skipped_missing += 1
            continue

        frame = pd.read_csv(path, index_col="date", parse_dates=True)
        frame = frame.drop(columns=["site_id"], errors="ignore")

        for year, snar in sorted(site.crop_by_year.items()):
            if year not in wanted_years:
                continue
            if wanted_codes is not None and snar not in wanted_codes:
                continue
            found = windows_at_origins(
                frame,
                spec,
                origins=[(label, date(year, month, day)) for label, (month, day) in origins],
                horizon_end=date(year, horizon_end[0], horizon_end[1]),
                latitude=site.lat,
                longitude=site.lon,
                crop_name=site.crop_names.get(year),
                snar_code=snar,
                every_step=every_step,
            )
            history = {int(y): str(code) for y, code in site.crop_by_year.items()}
            windows.extend(dataclasses.replace(w, crop_history=history) for w in found)

        if progress_every and index % progress_every == 0:
            print(f"[{index}/{len(sites)}] {len(windows)} windows", flush=True)

    if skipped_missing:
        logger.warning("%d of %d sites have no series on disk", skipped_missing, len(sites))
    return windows


def load_crop_curves(
    series_dir: Path | str,
    sites: Sequence[SampleSite],
    *,
    years: Sequence[int],
    snar_codes: Sequence[str],
    targets: Sequence[str] = ("lai",),
    season_start: tuple[int, int] = (10, 1),
    season_end: tuple[int, int] = (8, 31),
    start_in_previous_year: bool = True,
) -> dict[str, list[pd.Series]]:
    """Observed target values per site-year of a crop, for fitting a climatology.

    One series per (site, harvest year) carrying one of `snar_codes`, cut from
    `season_start` of the previous year to `season_end` of the harvest year — the
    autumn-sown cycle and nothing of the crops either side of it. A spring-sown crop
    passes `start_in_previous_year=False`, so its cut starts in the harvest year and
    the previous crop's summer stays out. Only steps flagged
    `observed` are kept: an interpolated value is our own estimate, and a
    climatology of it would partly be a climatology of the interpolator.

    The caller picks `years`, and they must not include a scored season.
    """
    series_dir = Path(series_dir)
    wanted_years = set(years)
    wanted_codes = frozenset(snar_codes)
    curves: dict[str, list[pd.Series]] = {target: [] for target in targets}

    for site in sites:
        hits = [
            year
            for year, snar in site.crop_by_year.items()
            if year in wanted_years and snar in wanted_codes
        ]
        if not hits:
            continue
        path = series_dir / f"{site.site_id}.csv.gz"
        if not path.exists():
            continue
        frame = pd.read_csv(path, index_col="date", parse_dates=True)
        observed = frame["observed"] > 0 if "observed" in frame.columns else None
        for year in sorted(hits):
            start = pd.Timestamp(year - 1 if start_in_previous_year else year, *season_start)
            end = pd.Timestamp(year, *season_end)
            for target in targets:
                if target not in frame.columns:
                    continue
                values = frame[target] if observed is None else frame[target].where(observed)
                curves[target].append(values.loc[start:end])
    return curves


def paired_bootstrap(
    differences: Sequence[float] | np.ndarray,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Mean of paired differences and its percentile bootstrap interval.

    Paired, because two forecasters scored on the same windows share every hard
    window: the spread of each one's error is mostly the windows, and an unpaired
    interval would call a consistent 3 % gain noise. Resample the unit the windows
    are independent in — one difference per site-year and origin here; sliding
    windows from one series are not independent and need a block per series.
    """
    values = np.asarray(differences, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, values.size, size=(n_resamples, values.size))
    means = values[draws].mean(axis=1)
    tail = 100.0 * (1.0 - confidence) / 2.0
    low, high = np.percentile(means, [tail, 100.0 - tail])
    return float(values.mean()), float(low), float(high)


#: What identifies one scored window across two backtest runs.
WINDOW_KEYS = ("crop_key", "lat", "lon", "origin", "label")


def paired_comparison(
    main: pd.DataFrame,
    dev: pd.DataFrame,
    *,
    n_resamples: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """`dev` against `main` on the windows both scored: pooled, per season, per crop.

    Each frame is one forecaster's score rows (`score_forecaster`, plus `crop_key`).
    The gain is `1 - MAE_dev / MAE_main` over the matched windows, and its 95 %
    interval comes from a bootstrap over **field-seasons** (site and season): the
    windows of one field-season share its weather and management and are not
    independent, the more so when there is one on every grid step. `worse` and
    `better` mark an interval wholly below or above zero, which is what ADR-0006 and
    ADR-0014 decide on. CRPS gets the same treatment; band coverage is reported.
    """
    keys = list(WINDOW_KEYS)
    columns = [*keys, "mae", "crps", "coverage_80"]

    def prepared(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame[columns].copy()
        out["lat"] = out["lat"].round(5)
        out["lon"] = out["lon"].round(5)
        out["origin"] = pd.to_datetime(out["origin"])
        return out

    both = prepared(main).merge(prepared(dev), on=keys, suffixes=("_main", "_dev"))
    both["season"] = both["origin"].dt.year
    both["unit"] = (
        both["lat"].astype(str) + "," + both["lon"].astype(str) + "/" + both["season"].astype(str)
    )
    rng = np.random.default_rng(seed)
    groups: list[tuple[str, pd.DataFrame]] = [("all", both)]
    groups += [(f"season {k}", g) for k, g in both.groupby("season")]
    groups += [(f"crop {k}", g) for k, g in both.groupby("crop_key")]
    rows = []
    for name, part in groups:
        mae, mae_low, mae_high = _ratio_gain(part, "mae", rng, n_resamples)
        crps, crps_low, crps_high = _ratio_gain(part, "crps", rng, n_resamples)
        rows.append(
            {
                "group": name,
                "n": len(part),
                "field_seasons": part["unit"].nunique(),
                "mae_main": part["mae_main"].mean(),
                "mae_dev": part["mae_dev"].mean(),
                "mae_gain_pct": mae,
                "lo": mae_low,
                "hi": mae_high,
                "crps_gain_pct": crps,
                "crps_lo": crps_low,
                "crps_hi": crps_high,
                "cov80_main": part["coverage_80_main"].mean(),
                "cov80_dev": part["coverage_80_dev"].mean(),
                "worse": mae_high < 0,
                "better": mae_low > 0,
            }
        )
    return pd.DataFrame(rows)


def _ratio_gain(
    frame: pd.DataFrame, metric: str, rng: np.random.Generator, n_resamples: int
) -> tuple[float, float, float]:
    """`100 * (1 - sum dev / sum main)` and its bootstrap interval over `unit`."""
    units = frame.groupby("unit")[[f"{metric}_main", f"{metric}_dev"]].sum()
    a, b = units[f"{metric}_main"].to_numpy(), units[f"{metric}_dev"].to_numpy()
    if a.size == 0 or a.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    draws = rng.integers(0, a.size, (n_resamples, a.size))
    boot = 1 - b[draws].sum(axis=1) / a[draws].sum(axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    return 100 * float(1 - b.sum() / a.sum()), 100 * float(low), 100 * float(high)


#: A crop's band is judged only with at least this many test forecasts (spec Q5).
MIN_BAND_FORECASTS = 50
#: The share of truths the 80 % band must hold for a judged crop (spec Q5).
BAND_RANGE = (0.75, 0.85)


def band_coverage(
    results: pd.DataFrame,
    min_forecasts: int = MIN_BAND_FORECASTS,
    band_range: tuple[float, float] = BAND_RANGE,
) -> pd.DataFrame:
    """Per crop, the share of truths inside the 80 % band and whether it holds.

    `results` are one forecaster's score rows (`score_forecaster`, plus `crop_key`).
    Coverage counts truths, not windows: each row's `coverage_80` is weighted by its
    `n_scored`, so a long horizon counts for its every step. A crop with fewer than
    `min_forecasts` rows is reported but not `judged`; `holds` is the coverage lying
    in `band_range`, for every crop.
    """
    frame = results.assign(inside=results["coverage_80"] * results["n_scored"])
    table = frame.groupby("crop_key").agg(
        forecasts=("coverage_80", "size"), inside=("inside", "sum"), truths=("n_scored", "sum")
    )
    table["coverage"] = table["inside"] / table["truths"]
    table["judged"] = table["forecasts"] >= min_forecasts
    low, high = band_range
    table["holds"] = table["coverage"].between(low, high)
    return table[["forecasts", "truths", "coverage", "judged", "holds"]].reset_index()


def band_holds(coverage: pd.DataFrame) -> bool:
    """Whether every judged crop of a `band_coverage` table holds (spec Q5)."""
    judged = coverage[coverage["judged"]]
    return bool(judged["holds"].all())


#: Lead buckets of the crop-date error, in days from the origin to the true date.
DATE_LEADS: tuple[tuple[str, int, int], ...] = (
    ("0-30", 0, 30),
    ("31-60", 31, 60),
    ("61-90", 61, 90),
    ("91+", 91, 10_000),
)


def crop_date_errors(rows: pd.DataFrame, *, n_resamples: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Error in days of forecast crop dates against the anchored calendar's (Q6).

    `rows`: one per forecast and crop date, with `crop_key`, `date` (peak, maturity,
    harvest), `lat`, `lon`, `origin`, the observed `truth`, the forecast's `model`
    date with its `earliest` and `latest`, and the `calendar`'s date (all datetimes,
    NaT where a curve has no such date). Rows without a truth are not scored.

    Out: per crop (and `all`), date and lead bucket, where the lead is days from the
    origin to the true date: `seen` for a date already behind the origin, `ahead` for
    every bucket after it. `mae_model`, `mae_calendar` and `bias_model` in days over
    the rows where both have the date; `gain_days` is the calendar's MAE minus the
    forecast's, with a 95 % bootstrap interval over field-seasons (`lo`, `hi`);
    `coverage` the share of truths inside the forecast's range; `no_date` the rows
    where the truth has the date and the forecast does not.
    """
    frame = rows[rows["truth"].notna()].copy()
    frame["lead_days"] = (frame["truth"] - frame["origin"]).dt.days
    frame["unit"] = (
        frame["lat"].round(5).astype(str)
        + ","
        + frame["lon"].round(5).astype(str)
        + "/"
        + frame["truth"].dt.year.astype(str)
    )
    rng = np.random.default_rng(seed)
    groups: list[tuple[str, str, str, pd.DataFrame]] = []
    for crop, by_crop in [("all", frame), *frame.groupby("crop_key")]:
        for name, by_date in by_crop.groupby("date"):
            lead = by_date["lead_days"]
            groups.append((str(crop), str(name), "seen", by_date[lead < 0]))
            groups.append((str(crop), str(name), "ahead", by_date[lead >= 0]))
            for label, first, last in DATE_LEADS:
                groups.append((str(crop), str(name), label, by_date[lead.between(first, last)]))
    out = []
    for crop, name, label, part in groups:
        scored = part[part["model"].notna() & part["calendar"].notna()]
        if scored.empty:
            continue
        model = (scored["model"] - scored["truth"]).dt.days.astype(float)
        calendar = (scored["calendar"] - scored["truth"]).dt.days.astype(float)
        inside = (scored["earliest"] <= scored["truth"]) & (scored["truth"] <= scored["latest"])
        gain, low, high = _days_gain(
            scored["unit"].to_numpy(),
            model.abs().to_numpy(),
            calendar.abs().to_numpy(),
            rng,
            n_resamples,
        )
        out.append(
            {
                "crop_key": crop,
                "date": name,
                "lead": label,
                "n": len(scored),
                "field_seasons": scored["unit"].nunique(),
                "mae_model": float(model.abs().mean()),
                "mae_calendar": float(calendar.abs().mean()),
                "gain_days": gain,
                "lo": low,
                "hi": high,
                "bias_model": float(model.mean()),
                "coverage": float(inside.mean()),
                "no_date": int((part["model"].isna() & part["calendar"].notna()).sum()),
            }
        )
    return pd.DataFrame(out)


def _days_gain(
    units: np.ndarray,
    model: np.ndarray,
    calendar: np.ndarray,
    rng: np.random.Generator,
    n_resamples: int,
) -> tuple[float, float, float]:
    """Mean of `calendar - model` and its bootstrap interval over `units`."""
    labels, index = np.unique(units, return_inverse=True)
    sums = np.bincount(index, weights=calendar - model, minlength=labels.size)
    counts = np.bincount(index, minlength=labels.size).astype(float)
    draws = rng.integers(0, labels.size, (n_resamples, labels.size))
    boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    return float(sums.sum() / counts.sum()), float(low), float(high)


def named_origins(results: pd.DataFrame) -> pd.DataFrame:
    """The score rows at the crops' named origins: the only ones v1 and v2 scored."""
    return results[results["label"].map(is_named_origin)]


#: Degrees within which two coordinates are the same field (~1 m).
COORDINATE_TOLERANCE = 1e-5


def at_sites(results: pd.DataFrame, coordinates: Iterable[tuple[float, float]]) -> pd.Series:
    """Which score rows belong to fields at these `(lat, lon)`, to 5 decimals (~1 m).

    Compared by distance, not by rounded value: `round` and pandas' `.round` disagree on
    a tie, and 14 of v3's 203 new fields have a 5 as their sixth decimal.
    """
    wanted = np.asarray(list(coordinates), dtype=float).reshape(-1, 2)
    places = results[["lat", "lon"]].drop_duplicates()
    gaps = np.abs(places.to_numpy(dtype=float)[:, None, :] - wanted[None, :, :])
    near = (gaps < COORDINATE_TOLERANCE).all(axis=2).any(axis=1)
    found = set(places[near].itertuples(index=False, name=None))
    rows = results[["lat", "lon"]].itertuples(index=False, name=None)
    return pd.Series([row in found for row in rows], index=results.index, dtype=bool)


def gains_over(results: pd.DataFrame, model: str, references: Sequence[str]) -> pd.DataFrame:
    """`paired_comparison` of `model` against each of `references` that was scored, on
    one frame of score rows with a `model` column; `vs` names the reference."""
    mine = results[results["model"] == model]
    tables = []
    for name in references:
        other = results[results["model"] == name]
        if other.empty:
            continue
        table = paired_comparison(other, mine)
        table.insert(0, "vs", name)
        tables.append(table)
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def _dedupe_overlap(windows: Sequence[ForecastWindow]) -> list[ForecastWindow]:
    """One window per start date, keeping the crop that is actually standing.

    Consecutive years' cuts share the autumn between them, because each opens on 1
    August of the previous year so an autumn-sown stand is not truncated. A window
    starting in that autumn is therefore built twice: once as year Y's post-harvest
    stubble, once as year Y+1's establishment. They are the same 48 steps of
    reflectance under two different declared crops, and scoring both would count the
    site twice and label half of it wrong.

    `regime` already encodes which reading is the real one — `classify_window` calls
    a horizon past the declared crop's canopy collapse something other than
    `standing` — so the standing one wins and ties fall to the first, which is the
    earlier harvest year.
    """
    from remote_sensing_crop_forecast.forecast.crop_cycle import STANDING

    best: dict[pd.Timestamp, ForecastWindow] = {}
    for window in windows:
        key = window.timestamps[0]
        held = best.get(key)
        if held is None or (held.regime != STANDING and window.regime == STANDING):
            best[key] = window
    return [best[k] for k in sorted(best)]


def score_forecaster(
    forecaster: object,
    windows: Sequence[ForecastWindow],
    batch_size: int = 32,
) -> pd.DataFrame:
    """Score one forecaster on every window, one row per (window, target).

    Windows already carry their own targets, context and horizon, so no FeatureSpec
    is needed here — which also means a set of windows can be re-scored by any
    forecaster without re-deriving how they were built.
    """
    predictions = _predict_all(forecaster, windows, batch_size)

    rows: list[dict[str, object]] = []
    for window, quantiles in zip(windows, predictions, strict=True):
        if quantiles is None:
            continue
        for index, target in enumerate(window.target_names):
            metrics = evaluate_forecast(
                truth=window.target_horizon[index],
                quantiles=quantiles[index],
                context=window.target_context[index],
            )
            rows.append(
                {
                    "model": getattr(forecaster, "name", type(forecaster).__name__),
                    "target": target,
                    "label": window.label,
                    "start": window.start_date(),
                    "origin": window.timestamps[window.context_length].date(),
                    "horizon_steps": window.horizon,
                    "crop": window.crop_name,
                    "phase": window.phase,
                    "context_phase": window.context_phase,
                    "regime": window.regime,
                    "lat": window.latitude,
                    "lon": window.longitude,
                    "observed_fraction": window.observed_fraction,
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def backtest(
    windows: Sequence[ForecastWindow],
    forecasters: Iterable[object],
    include_baselines: bool = True,
    batch_size: int = 32,
) -> pd.DataFrame:
    """Score several forecasters plus the baselines on identical windows."""
    models: list[object] = list(forecasters)
    if include_baselines:
        models.extend(DEFAULT_BASELINES)

    frames = []
    for model in models:
        name = getattr(model, "name", type(model).__name__)
        logger.info("scoring %s on %d windows", name, len(windows))
        frame = score_forecaster(model, windows, batch_size=batch_size)
        if not frame.empty:
            frames.append(frame)

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Mean metrics per model and target, sorted so the best MAE leads each target.

    The median is reported alongside the mean because a handful of windows spanning
    the seasonal turning point produce large errors and drag the mean around.
    """
    if results.empty:
        return results

    grouped = results.groupby(["target", "model"]).agg(
        mae=("mae", "mean"),
        mae_median=("mae", "median"),
        rmse=("rmse", "mean"),
        mase=("mase", "mean"),
        bias=("bias", "mean"),
        crps=("crps", "mean"),
        coverage_80=("coverage_80", "mean"),
        n_windows=("mae", "size"),
    )
    return grouped.sort_values(["target", "mae"]).reset_index()


def summarise_by_phase(results: pd.DataFrame) -> pd.DataFrame:
    """Mean MAE per model, target and growth phase.

    The stratification that makes the aggregate interpretable: a model can lose on
    average while winning decisively on the phases that matter.
    """
    if results.empty:
        return results
    grouped = results.groupby(["target", "phase", "model"]).agg(
        mae=("mae", "mean"),
        mase=("mase", "mean"),
        crps=("crps", "mean"),
        n=("mae", "size"),
    )
    return grouped.sort_values(["target", "phase", "mae"]).reset_index()


def skill_vs_baseline(summary: pd.DataFrame, baseline: str = "last_value") -> pd.DataFrame:
    """Relative MAE improvement over a baseline, per target.

    Positive is better. This is the number that decides whether the foundation model
    is worth using at all.
    """
    if summary.empty:
        return summary

    rows = []
    for target, group in summary.groupby("target"):
        reference = group.loc[group["model"] == baseline, "mae"]
        if reference.empty:
            continue
        base_mae = float(reference.iloc[0])
        for _, row in group.iterrows():
            if row["model"] == baseline or base_mae <= 0:
                continue
            rows.append(
                {
                    "target": target,
                    "model": row["model"],
                    "mae": row["mae"],
                    "baseline_mae": base_mae,
                    "skill_pct": 100.0 * (base_mae - row["mae"]) / base_mae,
                }
            )
    return pd.DataFrame(rows).sort_values(["target", "skill_pct"], ascending=[True, False])


def _predict_all(
    forecaster: object, windows: Sequence[ForecastWindow], batch_size: int
) -> list[np.ndarray | None]:
    """Use batched prediction when the forecaster offers it, else one at a time."""
    predict_batch = getattr(forecaster, "predict_batch", None)
    if predict_batch is not None:
        out: list[np.ndarray | None] = []
        for start in range(0, len(windows), batch_size):
            chunk = list(windows[start : start + batch_size])
            try:
                out.extend(predict_batch(chunk))
            except Exception:
                logger.exception("batch prediction failed; falling back to per-window")
                out.extend(_predict_each(forecaster, chunk))
        return out
    return _predict_each(forecaster, windows)


def _predict_each(forecaster: object, windows: Sequence[ForecastWindow]) -> list[np.ndarray | None]:
    results: list[np.ndarray | None] = []
    for window in windows:
        try:
            results.append(forecaster.predict(window))  # type: ignore[attr-defined]
        except Exception:
            logger.exception("prediction failed for window starting %s", window.start_date())
            results.append(None)
    return results


__all__ = [
    "BAND_RANGE",
    "MIN_BAND_FORECASTS",
    "Baseline",
    "backtest",
    "band_coverage",
    "band_holds",
    "collect_point_year_windows",
    "collect_windows",
    "crop_date_errors",
    "load_crop_curves",
    "load_origin_windows",
    "load_site_windows",
    "named_origins",
    "paired_bootstrap",
    "paired_comparison",
    "score_forecaster",
    "skill_vs_baseline",
    "summarise",
    "summarise_by_phase",
]


def first_alerts(
    dates: Sequence[date],
    values: np.ndarray,
    edges: Mapping[date, Mapping[float, EdgeForecast]],
    profile: CropProfile,
    rules: Sequence[AlertRule],
    *,
    known: np.ndarray | None = None,
) -> dict[AlertRule, date | None]:
    """When the departure alert of each rule is first raised in one field-season.

    The field outlook's rule (`departure.read_departure`) replayed on every grid step
    of the field's LAI series (NaN where cloudy) after the first stored forecast:
    `edges[t][level]` is the band edge at quantile `level` of the forecast made as of
    `t`, per forecast date.
    The events are read on the series up to each step, as the outlook reads them, and the
    series as it was known on that step: `known` holds each step's value at its own end
    (`quality.as_of`); without it the series is taken as never despiked.
    """
    values = np.asarray(values, dtype=float)
    start = season_start(dates[-1], profile.calendar.autumn_sown)
    raised: dict[AlertRule, date | None] = dict.fromkeys(rules)
    if not edges:
        return raised
    first = min(edges)
    for k, day in enumerate(dates):
        if day <= first or all(raised[rule] is not None for rule in rules):
            continue
        seen = values[: k + 1] if known is None else as_of(values[: k + 1], known[: k + 1])
        reading = read_events(dates[: k + 1], seen, profile)
        for rule in rules:
            if raised[rule] is not None:
                continue

            def edge_as_of(j: int, rule: AlertRule = rule) -> EdgeForecast | None:
                return edges.get(dates[j], {}).get(rule.edge)

            alert = read_departure(
                dates[: k + 1],
                seen,
                edge_as_of,
                reading,
                season_start=start,
                rule=rule,
            )
            if alert.active:
                raised[rule] = day
    return raised


#: The share of a crop's field-seasons the departure alert's truth calls bad.
BAD_SEASON_SHARE = 0.1


def departure_truth(frame: pd.DataFrame, fit_years: Sequence[int]) -> pd.Series:
    """Whether each field-season ended in the lowest tenth of its crop: its LAI sum to
    the season end (`lai_sum`) at or below the crop's 10th percentile over the fit
    seasons (`fit_years`). One row per field-season with `crop`, `season` and
    `lai_sum`; the cut is set on the fit seasons only, so a poor test year can have
    more bad seasons than a tenth."""
    fit = frame[frame["season"].isin(list(fit_years))]
    cuts = fit.groupby("crop")["lai_sum"].quantile(BAD_SEASON_SHARE)
    return frame["lai_sum"] <= frame["crop"].map(cuts)


def alert_scores(
    frame: pd.DataFrame, *, n_resamples: int = 2000, seed: int = 0
) -> dict[str, float]:
    """Precision, recall and lead time of the departure alert, one row per field-season.

    `bad` is the truth (`departure_truth`), `raised` the date the alert was first
    raised in the season (`first_alerts`, `None` if never), `season_end` the crop's
    season end. Precision is the share of alerted field-seasons that were bad, recall
    the share of bad ones alerted, the lead time the median days from the first alert
    to the season end over the bad seasons alerted. Each with a percentile bootstrap
    interval over field-seasons (`_lo`, `_hi`).
    """
    bad = frame["bad"].to_numpy(dtype=bool)
    raised = frame["raised"].notna().to_numpy()
    lead = np.array(
        [
            (end - first).days if first is not None and not pd.isna(first) else np.nan
            for first, end in zip(frame["raised"], frame["season_end"], strict=True)
        ],
        dtype=float,
    )

    def scores(rows: np.ndarray) -> tuple[float, float, float]:
        hit = bad[rows] & raised[rows]
        alerts, positives = raised[rows].sum(), bad[rows].sum()
        return (
            hit.sum() / alerts if alerts else np.nan,
            hit.sum() / positives if positives else np.nan,
            float(np.median(lead[rows][hit])) if hit.any() else np.nan,
        )

    out: dict[str, float] = {
        "field_seasons": len(frame),
        "bad": int(bad.sum()),
        "alerts": int(raised.sum()),
    }
    point = scores(np.arange(len(frame)))
    rng = np.random.default_rng(seed)
    draws = np.array([scores(rng.integers(0, len(frame), len(frame))) for _ in range(n_resamples)])
    for column, name in enumerate(("precision", "recall", "lead_days")):
        out[name] = float(point[column])
        low, high = np.nanquantile(draws[:, column], [0.025, 0.975])
        out[f"{name}_lo"], out[f"{name}_hi"] = float(low), float(high)
    return out
