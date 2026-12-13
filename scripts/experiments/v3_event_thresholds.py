"""v3 practical T4: set the event rules' date thresholds on the fit seasons only.

    uv run python scripts/experiments/v3_event_thresholds.py

For every crop calendar a climatology is fitted on the fit seasons (2019-2023), and
its median curve gives the calendar's emergence and canopy collapse
(`events.calendar_marks`). Every fit-season field-season of the crop then gives its own
emergence and collapse (`crop_cycle.detect_emergence`, `detect_canopy_collapse`, the
same rules). The thresholds follow from how far the fields scatter around the
calendar:

* `harvest_lead_days`, per crop: the 5th percentile of (field collapse - calendar
  collapse), as a lead: the harvest window opens that early, so 95 % of the fit
  seasons' canopy collapses fall inside it.
* `late_emergence_days`, per spring crop: the 95th percentile of (field emergence -
  calendar emergence): a field later than that is later than 95 % of the fit
  seasons' fields.

Both rounded up to the 5-day grid. A crop with fewer than 50 measured fields gets the
value pooled over all crops, and no crop gets less than the pooled value: a crop's
tail is measured on fewer fields, and an early harvest called an unexplained drop
costs more than a late drop called a harvest.

Then the rules run on every fit-season field-season at its season end, and the event
counts per crop are printed as a plausibility check (grassland should be cut a few
times a season, an arable crop should rarely show an unexplained drop). No test
season and no hand label is read. Writes `data/experiments/v3_event_thresholds/`.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.forecast.baselines import SeasonalClimatology
from remote_sensing_crop_forecast.forecast.crop_cycle import (
    CollapseConfig,
    detect_cycle,
    detect_emergence,
)
from remote_sensing_crop_forecast.forecast.crops import CROP_CALENDARS, CropCalendar
from remote_sensing_crop_forecast.forecast.evaluate import load_crop_curves
from remote_sensing_crop_forecast.forecast.events import (
    DEFAULT,
    EventRules,
    calendar_marks,
    read_events,
)
from remote_sensing_crop_forecast.forecast.season_model import CropProfile
from remote_sensing_crop_forecast.sampling import SampleSite

DEFAULT_SITES = [
    "data/sites",
    "data/wheat",
    "data/extra_legume",
    "data/extra_oilseed",
    "data/extra_root_crop",
    "data/extra_spring_cereal",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", nargs="+", default=DEFAULT_SITES)
    parser.add_argument("--fit-years", type=int, nargs="+", default=[2019, 2020, 2021, 2022, 2023])
    parser.add_argument("--out", default="data/experiments/v3_event_thresholds")
    args = parser.parse_args()
    if max(args.fit_years) >= 2024:
        parser.error("the thresholds are set on the fit seasons only (before 2024)")

    datasets = [
        (
            Path(d) / "series",
            [SampleSite(**json.loads(line)) for line in (Path(d) / "sites.jsonl").open()],
        )
        for d in args.sites
    ]
    rows = []
    seasons: dict[str, list[tuple[pd.Series, int]]] = {}
    profiles: dict[str, CropProfile] = {}
    for key, calendar in CROP_CALENDARS.items():
        curves = _curves(datasets, calendar, args.fit_years)
        if len(curves) < 5:
            continue
        profile = CropProfile(key, SeasonalClimatology.fit({"lai": [c for c, _ in curves]}), 20.0)
        profiles[key], seasons[key] = profile, curves
        if calendar.multi_cut:
            continue
        for curve, year in curves:
            marks = calendar_marks(profile, date(year, 6, 1))
            config = CollapseConfig()
            clear = curve.dropna()
            emergence = detect_emergence(clear, config, autumn_sown=calendar.autumn_sown)
            collapse = detect_cycle(clear, config, autumn_sown=calendar.autumn_sown).collapse
            rows.append(
                {
                    "crop": key,
                    "year": year,
                    "autumn_sown": calendar.autumn_sown,
                    "emergence_delay": _days(emergence, marks.emergence),
                    "collapse_delay": _days(collapse, marks.collapse),
                }
            )
    frame = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "marks.csv", index=False)

    print(
        frame.groupby("crop")[["emergence_delay", "collapse_delay"]]
        .describe(percentiles=[0.05, 0.5, 0.95])
        .round(0)
        .to_string()
    )
    spring = frame[~frame["autumn_sown"]]
    lead = _per_crop(-frame.set_index("crop")["collapse_delay"], 95)
    late = _per_crop(spring.set_index("crop")["emergence_delay"], 95)
    print(f"\nHARVEST_LEAD_DAYS = {lead}")
    print(f"LATE_EMERGENCE_DAYS = {late}")
    rules = EventRules(harvest_lead_days=lead, late_emergence_days=late)
    counts = []
    for key, curves in seasons.items():
        for curve, _year in curves:
            grid = curve.asfreq("5D")
            reading = read_events(
                [stamp.date() for stamp in grid.index], grid.to_numpy(float), profiles[key], rules
            )
            tally = Counter(event.type for event in reading.events)
            counts.append({"crop": key, **{t: tally.get(t, 0) for t in _TYPES}})
    events = pd.DataFrame(counts)
    events.to_csv(out / "events.csv", index=False)
    summary = events.groupby("crop").agg(n=("cut", "size"), **{t: (t, "mean") for t in _TYPES})
    print(f"\nevents per fit-season field-season with {rules}:")
    print(summary.round(2).to_string())


_TYPES = ("cut", "harvest", "resowing", "unexplained_drop")
#: Fewer measured fields than this and a crop's 5 % tail is a guess: the pooled one.
MIN_FIELDS = 50


def _curves(
    datasets: list[tuple[Path, list[SampleSite]]], calendar: CropCalendar, years: list[int]
) -> list[tuple[pd.Series, int]]:
    """One LAI series per fit-season field-season, NaN where not clear, with its year."""
    out = []
    for series_dir, sites in datasets:
        for year in years:
            found = load_crop_curves(
                series_dir,
                sites,
                years=[year],
                snar_codes=calendar.snar_codes,
                season_start=calendar.season_start,
                season_end=calendar.season_end,
                start_in_previous_year=calendar.season_start_previous_year,
            )
            out += [(curve, year) for curve in found["lai"] if curve.notna().sum() >= 8]
    return out


def _per_crop(days: pd.Series, percentile: float) -> dict[str, int]:
    """The percentile per crop, rounded up to the 5-day grid, for crops with at least
    `MIN_FIELDS` measured fields; the pooled one under `DEFAULT`, and no crop below it
    (a tight crop's tail is measured on fewer fields than the pooled one)."""
    pooled = _up_to_5(float(np.nanpercentile(days, percentile)))
    out = {DEFAULT: pooled}
    for crop, values in days.groupby(level=0):
        if values.notna().sum() >= MIN_FIELDS:
            out[str(crop)] = max(pooled, _up_to_5(float(np.nanpercentile(values, percentile))))
    return out


def _days(field: pd.Timestamp | None, calendar: date | None) -> float:
    if field is None or calendar is None:
        return float("nan")
    return float((pd.Timestamp(field) - pd.Timestamp(calendar)).days)


def _up_to_5(days: float) -> int:
    return int(5 * np.ceil(days / 5))


if __name__ == "__main__":
    main()
