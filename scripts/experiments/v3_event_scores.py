"""v3 practical T7: score the event rules against the hand labels.

    # detection, date error, delay and its cloud share (light, a few minutes)
    uv run python scripts/experiments/v3_event_scores.py
    # plus the forecast gain after a restart (heavy: TiRex-2 on the test windows)
    nice -n 10 uv run --extra forecast python scripts/experiments/v3_event_scores.py \\
        --restart --device mps

The labels are `docs/results/event_labels.csv` (T5), the field-seasons
`docs/results/event_label_sample.csv`. The rules (`forecast/events.py`, T4) read each
labelled field-season's clear scenes up to its crop's season end, with the crop
calendars of v2's scored model (fitted on 2019-2023, `--model`), and are matched to
the labels by `forecast/event_scoring.py`: same type, date within the label's
confidence tolerance (high 10, medium 20, low 30 days, fixed before the first score).
The detection table is written twice: on every label and on the high- and
medium-confidence ones only (v3 T16).

The rules were set without labels (T4), so every label is held out for them. The
labels are still split into two seeded halves per crop (`--seed`), `tuning` and
`held_out`: anything tuned on labels later may only see `tuning`, and the 80 % check
reads `held_out`. Scores are reported over all labels and per half.

Delay: for every found label, the outlook is run online, step by step, and the first
step on which it reports the event is the detection; the delay is that minus the
labelled date, and its cloud part the grid steps in between without a clear scene.
Q16 (T14): radar joins detection only if the median delay exceeds 10 days and more
than half of the delay is cloud.

Restart (`--restart`): every grid-step window of the test seasons 2024-2026 (all six
datasets, every crop, as T2's `--all-origins`), forecast through the field outlook
twice where it restarted on a cut or a re-sowing: acting on the event and as v2 did
(`act_on_events` off), with v2's scored model and TiRex-2, paired over
field-seasons (`evaluate.paired_comparison`). Writes `data/experiments/v3_event_scores/`.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.forecast.correction import window_covariates
from remote_sensing_crop_forecast.forecast.crops import CROP_CALENDARS
from remote_sensing_crop_forecast.forecast.evaluate import load_origin_windows, paired_comparison
from remote_sensing_crop_forecast.forecast.event_labels import (
    FieldSeason,
    read_labels,
    season_span,
)
from remote_sensing_crop_forecast.forecast.event_scoring import (
    DATE_TOLERANCE_DAYS,
    LABEL_TYPE,
    cloud_gap_days,
    delay_scores,
    detection_scores,
    first_detection,
    match_events,
    radar_needed,
    restart_scores,
    split_halves,
)
from remote_sensing_crop_forecast.forecast.events import Event, read_events
from remote_sensing_crop_forecast.forecast.features import FeatureSpec
from remote_sensing_crop_forecast.forecast.quality import AS_OF_SUFFIX, as_of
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
SEED = 20261213
#: The labels whose event and date the labeller could read; `low` is an event dated in
#: the middle of a cloud gap, or a curve that does not say what happened.
CONFIDENT = ("high", "medium")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=Path("docs/results/event_labels.csv"))
    parser.add_argument("--sample", type=Path, default=Path("docs/results/event_label_sample.csv"))
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("data/experiments/crop_season_extra/scored_model.json"),
        help="v2's model as scored: fitted on 2019-2023",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=Path("data/experiments/v3_event_scores"))
    parser.add_argument("--restart", action="store_true", help="also score the restart (heavy)")
    parser.add_argument("--test-years", type=int, nargs="+", default=[2024, 2025, 2026])
    parser.add_argument("--sites", nargs="+", default=list(DATASETS))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    model = CropSeasonModel.load(args.model)
    labels = read_labels(args.labels)
    sample = _read_sample(args.sample)
    labelled = {label.key for label in labels}
    seasons = {key: season for key, season in sample.items() if key in labelled}
    print(f"{len(labels)} labels on {len(seasons)} field-seasons")

    detections: dict[str, list[Event]] = {}
    series: dict[str, tuple[list[date], np.ndarray, np.ndarray]] = {}
    for key, season in seasons.items():
        profile = model.profile_for(season.snar_code)
        assert profile is not None, season.snar_code
        dates, values, known = _season_series(season, args.sites)
        series[key] = (dates, values, known)
        # As of the season end: the scenes after it belong to no forecast of this season.
        detections[key] = list(read_events(dates, as_of(values, known), profile).events)

    label_frame, detection_frame = match_events(labels, detections)
    crops = {key: season.crop_key for key, season in seasons.items()}
    halves = split_halves(crops, args.seed)
    label_frame["half"] = label_frame["key"].map(halves)
    detection_frame["half"] = detection_frame["key"].map(halves)
    label_frame["nearest_other"] = [
        _nearest_other(row, detections[row.key]) for row in label_frame.itertuples()
    ]
    label_frame.to_csv(args.out / "labels_scored.csv", index=False)
    detection_frame.to_csv(args.out / "detections.csv", index=False)

    tables = []
    for confidences in (None, CONFIDENT):
        for half in ("all", "held_out", "tuning"):
            keys = set(crops) if half == "all" else {k for k, h in halves.items() if h == half}
            scores = detection_scores(
                label_frame[label_frame["key"].isin(keys)],
                detection_frame[detection_frame["key"].isin(keys)],
                {k: v for k, v in crops.items() if k in keys},
                confidences=confidences,
            )
            scores.insert(0, "half", half)
            scores.insert(0, "confidences", "+".join(confidences or ("all",)))
            tables.append(scores.reset_index())
    detection = pd.concat(tables, ignore_index=True)
    detection.to_csv(args.out / "detection_scores.csv", index=False)
    print("\nDetection per type (tolerance by confidence:", dict(DATE_TOLERANCE_DAYS), ")")
    print(detection.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    found = label_frame[label_frame["found"]]
    print(
        "\nFound labels per type and confidence:\n"
        + label_frame.groupby(["type", "confidence"])["found"].agg(["sum", "size"]).to_string()
    )
    print(
        "\nHarvest per crop:\n"
        + label_frame[label_frame["type"] == "harvest"]
        .groupby("crop_key")["found"]
        .agg(["sum", "size", "mean"])
        .round(2)
        .to_string()
    )
    print(
        "\nMissed labels, nearest other detection within tolerance:\n"
        + label_frame[~label_frame["found"]]
        .groupby(["type", "nearest_other"], dropna=False)
        .size()
        .to_string()
    )
    false = detection_frame[~detection_frame["matched"]].copy()
    false["crop_key"] = false["key"].map(crops)
    print(
        "\nFalse detections per type and crop:\n"
        + false.groupby(["type", "crop_key"]).size().to_string()
    )

    started = time.time()
    delay_rows = []
    for row in found.itertuples():
        season = seasons[row.key]
        profile = model.profile_for(season.snar_code)
        assert profile is not None
        dates, values, known = series[row.key]
        detected = first_detection(
            dates, values, profile, row.type, row.date, int(row.tolerance_days), known=known
        )
        if detected is None:  # only possible if the rules disagree online and at the end
            detected = row.detected_on
        delay_rows.append(
            {
                "key": row.key,
                "crop_key": row.crop_key,
                "type": row.type,
                "confidence": row.confidence,
                "half": row.half,
                "label_date": row.date,
                "occurred": row.found_on,
                "detected": detected,
                "delay_days": (detected - row.date).days,
                "gap_days": cloud_gap_days(row.date, detected, dates, np.isfinite(known)),
            }
        )
    delays = pd.DataFrame(delay_rows)
    delays.to_csv(args.out / "delays.csv", index=False)
    delay = delay_scores(delays)
    delay.to_csv(args.out / "delay_scores.csv")
    print(f"\nDelay (online, {time.time() - started:.0f} s):")
    print(delay.to_string(float_format=lambda v: f"{v:.2f}"))
    print(f"\nQ16 (T14): radar needed = {radar_needed(delay)}")

    if args.restart:
        _restart(args, model, seasons, detection_frame)


def _restart(
    args: argparse.Namespace,
    model: CropSeasonModel,
    seasons: dict[str, FieldSeason],
    detections: pd.DataFrame,
) -> None:
    from remote_sensing_crop_forecast.forecast.tirex import TiRexForecaster

    tirex = TiRexForecaster(device=args.device)
    spec = FeatureSpec(
        targets=("lai",),
        past_covariates=window_covariates(),
        future_covariates=(),
        freq="5D",
        context_length=460,
        horizon=1,
        interpolate_targets=True,
        min_observed_fraction=0.15,
    )
    datasets = [(Path(d) / "series", _sites(Path(d))) for d in args.sites]
    frames = []
    for key, calendar in CROP_CALENDARS.items():
        if model.profiles.get(key) is None:
            continue
        started = time.time()
        windows = []
        for series_dir, sites in datasets:
            windows += load_origin_windows(
                series_dir,
                sites,
                spec,
                years=args.test_years,
                origins=calendar.origins,
                horizon_end=calendar.horizon_end,
                snar_codes=calendar.snar_codes,
                every_step=True,
            )
        scores = restart_scores(windows, model, tirex)
        print(
            f"{key}: {len(windows)} test windows, {len(scores) // 2} restarted "
            f"({time.time() - started:.0f} s)",
            flush=True,
        )
        if not scores.empty:
            frames.append(scores)
    if not frames:
        print("no restarted window")
        return
    scores = pd.concat(frames, ignore_index=True)
    # Which restarts a hand label backs: a labelled field-season whose detection of
    # this type on this date found a label.
    by_place = {(round(s.lat, 5), round(s.lon, 5), s.year): key for key, s in seasons.items()}
    found = {
        (row.key, row.type, row.occurred) for row in detections[detections["matched"]].itertuples()
    }
    keys = [
        by_place.get((round(lat, 5), round(lon, 5), origin.year))
        for lat, lon, origin in zip(scores["lat"], scores["lon"], scores["origin"], strict=True)
    ]
    scores["label_key"] = keys
    scores["label_backed"] = [
        key is not None and (key, event, day) in found
        for key, event, day in zip(keys, scores["event"], scores["event_date"], strict=True)
    ]
    scores.to_csv(args.out / "restart_windows.csv", index=False)

    tables = []
    groups = [("all restarts", scores)]
    groups += [(f"after {kind}", part) for kind, part in scores.groupby("event")]
    groups += [("label-backed", scores[scores["label_backed"]])]
    for name, part in groups:
        v2, restart = part[part["arm"] == "v2"], part[part["arm"] == "restart"]
        if v2.empty:
            continue
        table = paired_comparison(v2, restart)
        table.insert(0, "subset", name)
        tables.append(table)
    paired = pd.concat(tables, ignore_index=True)
    paired.to_csv(args.out / "restart_paired.csv", index=False)
    print("\nRestart gain (MAE and CRPS, restart against v2, paired over field-seasons):")
    print(paired.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    _check_against_v2_run(scores)


def _check_against_v2_run(scores: pd.DataFrame) -> None:
    """The `v2` arm should reproduce v2's own scores on the same windows (T2's run
    scored v2's model on every test grid step as `crop_season_ref`)."""
    path = Path("data/experiments/v3_anyday/windows.csv")
    if not path.exists():
        return
    columns = ["model", "crop_key", "lat", "lon", "origin", "label", "mae"]
    ref = pd.read_csv(path, usecols=columns)
    ref = ref[ref["model"] == "crop_season_ref"].drop(columns="model")
    mine = scores[scores["arm"] == "v2"][["crop_key", "lat", "lon", "origin", "label", "mae"]]
    for frame in (ref, mine):
        frame["lat"], frame["lon"] = frame["lat"].round(5), frame["lon"].round(5)
        frame["origin"] = pd.to_datetime(frame["origin"])
    both = mine.merge(ref, on=["crop_key", "lat", "lon", "origin", "label"], suffixes=("", "_ref"))
    if both.empty:
        print("\nv2 arm: no window matched T2's run")
        return
    print(
        f"\nv2 arm against T2's crop_season_ref on {len(both)} matched windows: "
        f"MAE {both['mae'].mean():.4f} vs {both['mae_ref'].mean():.4f}, "
        f"median |diff| {np.median(np.abs(both['mae'] - both['mae_ref'])):.4f}"
    )


def _season_series(
    season: FieldSeason, sites: list[str]
) -> tuple[list[date], np.ndarray, np.ndarray]:
    """The field-season's grid from its crop's season start to its end, LAI on clear
    scenes and NaN elsewhere: judged with the whole record, and as known at each step."""
    directory = next(Path(d) for d in sites if Path(d).name == season.dataset)
    frame = pd.read_csv(
        directory / "series" / f"{season.site_id}.csv.gz",
        index_col="date",
        parse_dates=True,
        usecols=["date", "lai", f"lai{AS_OF_SUFFIX}"],
    )
    start, end = season_span(season)
    rows = frame.loc[start:end]
    values, known = rows[["lai", f"lai{AS_OF_SUFFIX}"]].to_numpy(dtype=float).T
    return [stamp.date() for stamp in rows.index], values, known


def _nearest_other(row: object, events: list[Event]) -> str | None:
    """For a missed label: the type of the nearest detection of another type within
    its tolerance, or `None`."""
    label_date: date = row.date  # type: ignore[attr-defined]
    tolerance: int = row.tolerance_days  # type: ignore[attr-defined]
    near = sorted(
        (abs((event.occurred - label_date).days), LABEL_TYPE[event.type])
        for event in events
        if LABEL_TYPE[event.type] != row.type  # type: ignore[attr-defined]
        and abs((event.occurred - label_date).days) <= tolerance
    )
    return near[0][1] if near else None


def _read_sample(path: Path) -> dict[str, FieldSeason]:
    with path.open(newline="") as handle:
        rows: Iterator[dict[str, str]] = csv.DictReader(handle)
        seasons = [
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
            )
            for row in rows
        ]
    return {season.key: season for season in seasons}


def _sites(directory: Path) -> list[SampleSite]:
    return [SampleSite(**json.loads(line)) for line in (directory / "sites.jsonl").open()]


if __name__ == "__main__":
    main()
