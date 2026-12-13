"""Event labels (v3 T5): draw the field-seasons, draw their curves, build the page.

The hand labels are the only ground truth management-event detection is scored on
(spec "Event labels"). This script makes the sample and everything a labeller looks
at reproducible; the labels themselves are written by hand (or on the page) into
`docs/results/event_labels.csv` (`forecast/event_labels.py` reads and checks it).

    # 1. the sample: ~300 field-seasons, seeded, even over crop groups
    uv run python scripts/event_labels.py sample
    # 2. one PNG per field-season plus contact sheets of eight, for labelling
    uv run --extra notebooks python scripts/event_labels.py render
    # 3. the labelling page, from the Prüfstand's builder
    uv run python scripts/event_labels.py bundle
    uv run python scripts/build_review_page.py --template tools/event_labels.template.html \\
        --bundle data/experiments/v3_event_labels/bundle.json \\
        --out data/experiments/v3_event_labels/labelling.html
    # 4. the user's 30 for the spot-check and the counts report
    uv run python scripts/event_labels.py report

Each curve is the field's clear observations only (interpolated steps are left out)
over its crop calendar's season, drawn over that crop's calendar band (10-90 % and
median, from the shipped model's climatology). Nothing here runs or shows the rule
detector: the labels must stay independent of it.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.forecast.crops import CROP_CALENDARS, calendar_for
from remote_sensing_crop_forecast.forecast.event_labels import (
    EVENT_TYPES,
    FieldSeason,
    draw_sample,
    draw_spot_check,
    label_summary,
    read_labels,
    season_record,
    season_span,
)
from remote_sensing_crop_forecast.forecast.season_model import CropSeasonModel
from remote_sensing_crop_forecast.sampling import SampleSite

DATASETS = (
    "data/sites",
    "data/wheat",
    "data/extra_legume",
    "data/extra_oilseed",
    "data/extra_root_crop",
    "data/extra_spring_cereal",
)
#: Fit seasons 2019-2023 and test seasons 2024-2026.
YEARS = tuple(range(2019, 2027))
#: Fewer clear observations than this over the season and the curve shows no event.
MIN_OBSERVED = 12
SEED = 20261213

SAMPLE_FILE = Path("docs/results/event_label_sample.csv")
LABELS_FILE = Path("docs/results/event_labels.csv")
SPOT_CHECK_FILE = Path("docs/results/event_labels_spotcheck.csv")
REPORT_FILE = Path("docs/results/event_labels_report.md")
OUT_DIR = Path("data/experiments/v3_event_labels")

CONVENTIONS = """## How the labels were read

Each label comes from the field's clear observations drawn over its crop's calendar
band (`event_labels.py render`), without the rule detector's output.

- **Date**: the best estimate of when the event happened, between the last clear
  observation before it and the first after it. Across a cloud gap that is the middle
  of the gap, and the confidence is `low`.
- **harvest**: the date the green canopy reaches bare-soil level at the end of the
  crop's cycle. For cereals, rapeseed and pulses LAI cannot tell ripening from the
  cut, so it is the end of the fall; for potato the haulm collapse; for oil pumpkin
  the end of the vine canopy. No `harvest` label when the record ends with the canopy
  still standing (those field-seasons are `none` if nothing else happened).
- **cut**: a step down in grassland or clover grass, usually followed by regrowth.
  Forage mixtures cut once with no regrowth (vetch-, pea-cereal mixes) are `harvest`.
- **resowing_bare**: the field stays bare long past the calendar's green-up, or is
  bare over the winter for an autumn-sown crop. Date: the observed emergence if a
  canopy follows, otherwise the date by which the calendar has the crop green.
- **unexplained_drop**: a sustained fall of the canopy in mid-season, before the
  crop's usual ripening or harvest, with no sign of a management cause. Never given
  a cause in `type`; possible causes are in the note only.
- Not labelled: catch and cover crops ended before the crop's sowing, catch crops
  after harvest, and single-observation dips that recover (atmospheric spikes).
- `confidence` says how sure the type and date are: `high` (a clean step within
  about ten days), `medium`, `low` (gap, gradual change or doubtful type)."""

SAMPLE_COLUMNS = (
    "id",
    "key",
    "dataset",
    "site_id",
    "year",
    "snar_code",
    "crop_key",
    "crop_name",
    "lat",
    "lon",
    "bundesland",
)


def _sites(directory: Path) -> list[SampleSite]:
    return [SampleSite(**json.loads(line)) for line in (directory / "sites.jsonl").open()]


def _frame(directory: Path, site_id: str) -> pd.DataFrame | None:
    path = directory / "series" / f"{site_id}.csv.gz"
    if not path.exists():
        return None
    columns = ["date", "lai", "observed"]
    return pd.read_csv(path, index_col="date", parse_dates=True, usecols=columns)


def candidates(datasets: list[Path], years: tuple[int, ...]) -> Iterator[FieldSeason]:
    """Every field-season with a crop calendar and enough clear observations."""
    for directory in datasets:
        for site in _sites(directory):
            seasons = [
                FieldSeason(
                    dataset=directory.name,
                    site_id=site.site_id,
                    year=year,
                    snar_code=code,
                    crop_key=calendar.key,
                    crop_name=site.crop_names.get(year, ""),
                    lat=site.lat,
                    lon=site.lon,
                    bundesland=site.bundesland,
                )
                for year, code in sorted(site.crop_by_year.items())
                if year in years and (calendar := calendar_for(code)) is not None
            ]
            if not seasons:
                continue
            frame = _frame(directory, site.site_id)
            if frame is None:
                continue
            clear = frame["lai"].where(frame["observed"] > 0).dropna()
            for season in seasons:
                start, end = season_span(season)
                if len(clear.loc[start:end]) >= MIN_OBSERVED:
                    yield season


def read_sample(path: Path = SAMPLE_FILE) -> list[tuple[int, FieldSeason]]:
    with path.open(newline="") as handle:
        return [
            (
                int(row["id"]),
                FieldSeason(
                    dataset=row["dataset"],
                    site_id=row["site_id"],
                    year=int(row["year"]),
                    snar_code=row["snar_code"],
                    crop_key=row["crop_key"],
                    crop_name=row["crop_name"],
                    lat=float(row["lat"]),
                    lon=float(row["lon"]),
                    bundesland=row["bundesland"] or None,
                ),
            )
            for row in csv.DictReader(handle)
        ]


def stage_sample(args: argparse.Namespace) -> None:
    pool = list(candidates([Path(d) for d in args.sites], tuple(args.years)))
    sample = draw_sample(pool, n_total=args.n, seed=args.seed)
    SAMPLE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with SAMPLE_FILE.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SAMPLE_COLUMNS)
        writer.writeheader()
        for number, season in enumerate(sample, start=1):
            writer.writerow(
                {
                    "id": number,
                    "key": season.key,
                    "dataset": season.dataset,
                    "site_id": season.site_id,
                    "year": season.year,
                    "snar_code": season.snar_code,
                    "crop_key": season.crop_key,
                    "crop_name": season.crop_name,
                    "lat": season.lat,
                    "lon": season.lon,
                    "bundesland": season.bundesland or "",
                }
            )
    counts = pd.Series([s.crop_key for s in sample]).value_counts().sort_index()
    pool_counts = pd.Series([s.crop_key for s in pool]).value_counts()
    print(f"{len(pool)} eligible field-seasons, drew {len(sample)} -> {SAMPLE_FILE}")
    for crop, n in counts.items():
        print(f"  {crop:22s} {n:3d} of {pool_counts[crop]}")


def records(sample: list[tuple[int, FieldSeason]]) -> list[dict[str, Any]]:
    model = CropSeasonModel.load_default()
    climatologies = {} if model is None else model.climatologies()
    out = []
    for number, season in sample:
        frame = _frame(Path("data") / season.dataset, season.site_id)
        if frame is None:
            continue
        record = season_record(season, frame, climatologies.get(season.crop_key))
        record["id"] = number
        out.append(record)
    return out


def _draw(ax: Any, record: dict[str, Any]) -> None:
    import matplotlib.dates as mdates

    dates = pd.to_datetime(record["dates"])
    band = record["band"]
    if band:
        low = np.array([np.nan if v is None else v for v in band["p10"]], dtype=float)
        mid = np.array([np.nan if v is None else v for v in band["p50"]], dtype=float)
        high = np.array([np.nan if v is None else v for v in band["p90"]], dtype=float)
        ax.fill_between(dates, low, high, color="#2a78d6", alpha=0.15, lw=0)
        ax.plot(dates, mid, color="#2a78d6", lw=1, alpha=0.6)
    lai = pd.Series(record["lai"], index=dates, dtype=float).dropna()
    ax.plot(lai.index, lai.to_numpy(), color="#171c18", lw=1.1, marker="o", ms=2.6)
    ax.set_ylim(0, max(6.0, float(lai.max()) + 0.3) if len(lai) else 6.0)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.xaxis.set_minor_locator(mdates.DayLocator(bymonthday=(10, 20)))
    ax.grid(which="major", axis="x", color="#9aa49b", lw=0.6)
    ax.grid(which="minor", axis="x", color="#dee4db", lw=0.5)
    ax.grid(which="major", axis="y", color="#dee4db", lw=0.5)
    ax.tick_params(labelsize=7)
    ax.set_title(
        f"#{record['id']}  {record['crop_label']} {record['year']}  ·  {record['crop_name'][:28]}"
        f"  ·  {record['key']}",
        fontsize=7.5,
        loc="left",
    )


def stage_render(args: argparse.Namespace) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    drawn = records(read_sample())
    curves = OUT_DIR / "curves"
    sheets = OUT_DIR / "sheets"
    curves.mkdir(parents=True, exist_ok=True)
    sheets.mkdir(parents=True, exist_ok=True)
    for record in drawn:
        fig, ax = plt.subplots(figsize=(8, 3), dpi=100)
        _draw(ax, record)
        fig.tight_layout()
        fig.savefig(curves / f"{record['id']:03d}.png")
        plt.close(fig)
    per_sheet = args.per_sheet
    for first in range(0, len(drawn), per_sheet):
        chunk = drawn[first : first + per_sheet]
        rows = (len(chunk) + 1) // 2
        fig, axes = plt.subplots(rows, 2, figsize=(13, 2.9 * rows), dpi=80, squeeze=False)
        for ax, record in zip(axes.ravel(), chunk, strict=False):
            _draw(ax, record)
        for ax in axes.ravel()[len(chunk) :]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(sheets / f"sheet_{first // per_sheet + 1:02d}.png")
        plt.close(fig)
    print(f"wrote {len(drawn)} curves to {curves} and sheets to {sheets}")


def _labels_by_key() -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    if LABELS_FILE.exists():
        for label in read_labels(LABELS_FILE):
            out.setdefault(label.key, []).append(
                {
                    "type": label.type,
                    "date": label.date,
                    "confidence": label.confidence,
                    "labeller": label.labeller,
                    "labelled_on": label.labelled_on,
                    "note": label.note,
                }
            )
    return out


def _spot_check_keys() -> list[str]:
    if not SPOT_CHECK_FILE.exists():
        return []
    with SPOT_CHECK_FILE.open(newline="") as handle:
        return [row["key"] for row in csv.DictReader(handle)]


def stage_bundle(args: argparse.Namespace) -> None:
    drawn = records(read_sample())
    labels = _labels_by_key()
    for record in drawn:
        record["labels"] = labels.get(record["key"], [])
    bundle = {
        "generated": date.today().isoformat(),
        "event_types": list(EVENT_TYPES),
        "crop_labels": {key: c.label for key, c in CROP_CALENDARS.items()},
        "band_source": "shipped model climatology (crop_season_model.json)",
        "spot_check": _spot_check_keys(),
        "seasons": drawn,
    }
    out = OUT_DIR / "bundle.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(bundle, separators=(",", ":"), ensure_ascii=False))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(drawn)} field-seasons)")


def stage_report(args: argparse.Namespace) -> None:
    labels = read_labels(LABELS_FILE)
    sample = read_sample()
    spot = draw_spot_check(labels, n=args.spot_check, seed=args.seed)
    existing: dict[str, dict[str, str]] = {}
    if SPOT_CHECK_FILE.exists():
        with SPOT_CHECK_FILE.open(newline="") as handle:
            existing = {row["key"]: row for row in csv.DictReader(handle)}
    ids = {season.key: number for number, season in sample}
    by_key: dict[str, list[str]] = {}
    for label in labels:
        by_key.setdefault(label.key, []).append(
            label.type if label.date is None else f"{label.type} {label.date}"
        )
    with SPOT_CHECK_FILE.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "key", "labels", "verdict", "note"])
        writer.writeheader()
        for key in spot:
            writer.writerow(
                {
                    "id": ids.get(key, ""),
                    "key": key,
                    "labels": "; ".join(by_key[key]),
                    "verdict": existing.get(key, {}).get("verdict", ""),
                    "note": existing.get(key, {}).get("note", ""),
                }
            )

    summary = label_summary(labels)
    lines = [
        "# Event labels",
        "",
        f"Written by `scripts/event_labels.py report` on {date.today().isoformat()}; "
        "labels in `event_labels.csv`, sample in `event_label_sample.csv`.",
        "",
        f"{summary.loc['total', 'field_seasons']} of {len(sample)} sampled field-seasons "
        "labelled. Field-seasons and events per crop group (a field-season can carry "
        "several events; `none` is one per field-season without an event):",
        "",
        "| crop group | field-seasons | " + " | ".join(EVENT_TYPES) + " |",
        "|---|" + "---:|" * (len(EVENT_TYPES) + 1),
    ]
    for crop, row in summary.iterrows():
        cells = [str(row["field_seasons"]), *(str(row[t]) for t in EVENT_TYPES)]
        name = f"**{crop}**" if crop == "total" else str(crop)
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    confidence = pd.Series([label.confidence for label in labels]).value_counts()
    lines += [
        "",
        "Confidence over all rows: "
        + ", ".join(f"{level} {confidence.get(level, 0)}" for level in ("high", "medium", "low"))
        + ".",
        "",
        CONVENTIONS,
        "",
        f"## Spot-check (T6): {len(spot)} field-seasons, drawn at random (seed {args.seed})",
        "",
        "The user records agree / disagree / unsure in `event_labels_spotcheck.csv`.",
        "",
        "| # | field-season | labels | verdict |",
        "|---:|---|---|---|",
    ]
    for key in spot:
        verdict = existing.get(key, {}).get("verdict", "")
        lines.append(f"| {ids.get(key, '')} | `{key}` | {'; '.join(by_key[key])} | {verdict} |")
    REPORT_FILE.write_text("\n".join(lines) + "\n")
    print(summary.to_string())
    print(f"wrote {REPORT_FILE} and {SPOT_CHECK_FILE}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    sample = sub.add_parser("sample", help="draw the field-seasons to label")
    sample.add_argument("--sites", nargs="+", default=list(DATASETS))
    sample.add_argument("--years", type=int, nargs="+", default=list(YEARS))
    sample.add_argument("--n", type=int, default=300)
    sample.add_argument("--seed", type=int, default=SEED)
    sample.set_defaults(func=stage_sample)
    render = sub.add_parser("render", help="one PNG per field-season and contact sheets")
    render.add_argument("--per-sheet", type=int, default=8)
    render.set_defaults(func=stage_render)
    bundle = sub.add_parser("bundle", help="the labelling page's data")
    bundle.set_defaults(func=stage_bundle)
    report = sub.add_parser("report", help="spot-check draw and counts report")
    report.add_argument("--spot-check", type=int, default=30)
    report.add_argument("--seed", type=int, default=SEED)
    report.set_defaults(func=stage_report)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
