"""Event scoring (v3 practical T7): the rule detector against the hand labels.

The hand labels (`event_labels.py`, T5) are the only ground truth for management
events and unexplained drops. This module scores the rules of `events.py` against
them, in the backtest harness:

* **found**: a labelled event is found when the detector reports an event of its
  type whose date (`Event.occurred`) lies within the label's date tolerance. One
  detection finds at most one label, the nearest. A detection that finds no label is
  a **false detection**.
* **date tolerance**, set before the first score and not changed after it, by the
  label's confidence: `high` +-10 days (a clean step, about two grid steps),
  `medium` +-20, `low` +-30 (an event across a cloud gap, dated in its middle).
* **date error**: detected date minus labelled date, in days.

Pure: the caller reads the labels and runs the detector.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping, Sequence
from datetime import date, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.forecast.event_labels import EventLabel
from remote_sensing_crop_forecast.forecast.events import Event, EventRules, read_events
from remote_sensing_crop_forecast.forecast.metrics import evaluate_forecast
from remote_sensing_crop_forecast.forecast.quality import as_of

if TYPE_CHECKING:
    from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow
    from remote_sensing_crop_forecast.forecast.season_model import CropProfile, CropSeasonModel

#: Days a detection may lie from a label and still find it, by the label's confidence.
#: Set before scoring (module docstring).
DATE_TOLERANCE_DAYS: Mapping[str, int] = {"high": 10, "medium": 20, "low": 30}

#: The detector's event types in the labels' vocabulary.
LABEL_TYPE: Mapping[str, str] = {
    "cut": "cut",
    "harvest": "harvest",
    "resowing": "resowing_bare",
    "unexplained_drop": "unexplained_drop",
}

#: The labelled event types scored, in report order.
SCORED_TYPES: tuple[str, ...] = ("cut", "harvest", "resowing_bare", "unexplained_drop")


def match_events(
    labels: Iterable[EventLabel],
    detections: Mapping[str, Sequence[Event]],
    tolerance: Mapping[str, int] = DATE_TOLERANCE_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The labels with what found them, and the detections with whether they found one.

    `detections` holds the detector's events per field-season key. Returns two
    frames: one row per labelled event (`none` labels left out) with `found`,
    `found_on` (the detection's date), `error_days` and `in_season` (the type was
    detected somewhere in the field-season, at any date); and one row per detection
    with `matched`. Pairs are taken nearest first, one detection per label.
    """
    events = [label for label in labels if label.type != "none" and label.date is not None]
    label_dates = [date.fromisoformat(str(label.date)) for label in events]
    found = [
        (key, LABEL_TYPE[event.type], event)
        for key, season_events in detections.items()
        for event in season_events
    ]
    pairs = sorted(
        (abs((event.occurred - label_dates[i]).days), i, j)
        for i, label in enumerate(events)
        for j, (key, kind, event) in enumerate(found)
        if key == label.key
        and kind == label.type
        and abs((event.occurred - label_dates[i]).days) <= tolerance[label.confidence]
    )
    taken_labels: dict[int, int] = {}
    taken_detections: set[int] = set()
    for _, i, j in pairs:
        if i not in taken_labels and j not in taken_detections:
            taken_labels[i] = j
            taken_detections.add(j)

    label_rows = []
    for i, label in enumerate(events):
        match = found[taken_labels[i]][2] if i in taken_labels else None
        label_rows.append(
            {
                "key": label.key,
                "crop_key": label.crop_key,
                "type": label.type,
                "date": label_dates[i],
                "confidence": label.confidence,
                "tolerance_days": tolerance[label.confidence],
                "found": match is not None,
                "found_on": None if match is None else match.occurred,
                "detected_on": None if match is None else match.detected,
                "error_days": None if match is None else (match.occurred - label_dates[i]).days,
                "in_season": any(k == label.key and t == label.type for k, t, _ in found),
            }
        )
    detection_rows = [
        {
            "key": key,
            "type": kind,
            "occurred": event.occurred,
            "detected": event.detected,
            "matched": j in taken_detections,
        }
        for j, (key, kind, event) in enumerate(found)
    ]
    label_columns = [
        "key",
        "crop_key",
        "type",
        "date",
        "confidence",
        "tolerance_days",
        "found",
        "found_on",
        "detected_on",
        "error_days",
        "in_season",
    ]
    detection_columns = ["key", "type", "occurred", "detected", "matched"]
    return (
        pd.DataFrame(label_rows, columns=label_columns),
        pd.DataFrame(detection_rows, columns=detection_columns),
    )


#: The share of labels a type must find on held-out labels, or a learned detector is
#: proposed (spec, Q4).
DETECTION_TARGET = 0.8


def detection_scores(
    labels: pd.DataFrame,
    detections: pd.DataFrame,
    seasons: Mapping[str, str],
    *,
    confidences: Sequence[str] | None = None,
    n_resamples: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Per labelled type: the share of labels found, the false detections per
    field-season, and the date error.

    `confidences` keeps only labels of these confidences in the share found and the
    date error. False detections are unchanged by it: a detection that found an
    uncertain label is still not a false one.

    `labels` and `detections` are `match_events`' two frames; `seasons` maps every
    scored field-season (those labelled `none` too) to its crop key. A cut can only
    be detected on a multi-cut crop, the other types only on the rest, so false
    detections are counted per field-season where the type can occur.

    The share's interval is the wider of a Wilson interval over labels and a
    bootstrap over field-seasons (the cuts of one meadow are not independent; with
    few field-seasons the bootstrap alone is too narrow). `verdict` reads it against
    `DETECTION_TARGET`: `passes` above, `below` under, `undecided` when the interval
    holds it. False detections per field-season get a bootstrap interval over
    field-seasons.
    """
    from remote_sensing_crop_forecast.forecast.crops import CROP_CALENDARS

    if confidences is not None:
        labels = labels[labels["confidence"].isin(list(confidences))]
    rng = np.random.default_rng(seed)
    rows = []
    for kind in SCORED_TYPES:
        multi_cut = kind == "cut"
        eligible = sorted(
            key for key, crop in seasons.items() if CROP_CALENDARS[crop].multi_cut == multi_cut
        )
        mine = labels[labels["type"] == kind]
        found = int(mine["found"].sum())
        share = found / len(mine) if len(mine) else float("nan")
        lo, hi = _share_interval(mine, rng, n_resamples)
        false_counts = (
            detections[(detections["type"] == kind) & ~detections["matched"]]
            .groupby("key")
            .size()
            .reindex(eligible, fill_value=0)
            .to_numpy(dtype=float)
        )
        false_lo, false_hi = _mean_interval(false_counts, rng, n_resamples)
        errors = mine["error_days"].dropna().to_numpy(dtype=float)
        rows.append(
            {
                "type": kind,
                "labels": len(mine),
                "found": found,
                "share": share,
                "lo": lo,
                "hi": hi,
                "verdict": _verdict(lo, hi),
                "in_season_share": float(mine["in_season"].mean()) if len(mine) else np.nan,
                "seasons": len(eligible),
                "false": int(false_counts.sum()),
                "false_per_season": float(false_counts.mean()) if eligible else np.nan,
                "false_lo": false_lo,
                "false_hi": false_hi,
                "error_median": float(np.median(errors)) if errors.size else np.nan,
                "error_mae": float(np.abs(errors).mean()) if errors.size else np.nan,
            }
        )
    return pd.DataFrame(rows).set_index("type")


def first_detection(
    dates: Sequence[date],
    values: np.ndarray,
    profile: CropProfile,
    label_type: str,
    label_date: date,
    tolerance_days: int,
    rules: EventRules | None = None,
    *,
    known: np.ndarray | None = None,
) -> date | None:
    """The first grid step on which the outlook, reading the series only up to that
    step, reports an event of `label_type` within `tolerance_days` of `label_date`;
    `None` if it never does.

    Read online, step by step, as the outlook would have run every week: an event the
    rules name differently until later (a drop that only becomes a re-sowing once the
    crop comes up again) is detected when its name is right. `known` holds each step's
    value as known at its end (`quality.as_of`); without it the series is taken as never
    despiked.
    """
    earliest = label_date - timedelta(days=tolerance_days)
    for stop in range(1, len(dates) + 1):
        if dates[stop - 1] < earliest:
            continue
        seen = values[:stop] if known is None else as_of(values[:stop], known[:stop])
        reading = read_events(dates[:stop], seen, profile, rules)
        if any(
            LABEL_TYPE[event.type] == label_type
            and abs((event.occurred - label_date).days) <= tolerance_days
            for event in reading.events
        ):
            return dates[stop - 1]
    return None


def cloud_gap_days(start: date, end: date, dates: Sequence[date], observed: np.ndarray) -> int:
    """Days of the delay from `start` to `end` that fell into cloud gaps: one grid
    step's length for every step after `start` up to `end` with no clear scene."""
    step = (dates[1] - dates[0]).days
    return step * sum(
        1 for day, clear in zip(dates, observed, strict=True) if start < day <= end and not clear
    )


#: Q16: radar joins event detection only if the median delay exceeds this many days...
RADAR_MEDIAN_DELAY_DAYS = 10
#: ... and more than this share of the delay falls into cloud gaps.
RADAR_CLOUD_SHARE = 0.5


def delay_scores(delays: pd.DataFrame, *, n_resamples: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Per type and over `all`: the median delay from labelled event to detection
    and the share of the delay that fell into cloud gaps.

    `delays` has one row per detected label: `key`, `type`, `delay_days`
    (detection minus label) and `gap_days` (`cloud_gap_days`). The cloud share is
    pooled, total gap days over total delay days, with a detection before the
    labelled date counted as no delay. Intervals bootstrap over field-seasons.
    """
    rng = np.random.default_rng(seed)
    groups = [*((kind, delays[delays["type"] == kind]) for kind in SCORED_TYPES), ("all", delays)]
    rows = []
    for name, part in groups:
        row: dict[str, object] = {"type": name, "events": len(part)}
        if part.empty:
            rows.append(row)
            continue
        delay = part["delay_days"].to_numpy(dtype=float)
        gap = part["gap_days"].to_numpy(dtype=float)
        positive = np.clip(delay, 0, None)
        keys = part["key"].to_numpy()
        units = [np.flatnonzero(keys == key) for key in np.unique(keys)]
        medians, shares = [], []
        for draw in rng.integers(0, len(units), (n_resamples, len(units))):
            index = np.concatenate([units[i] for i in draw])
            medians.append(np.median(delay[index]))
            total = positive[index].sum()
            shares.append(gap[index].sum() / total if total > 0 else np.nan)
        lo, hi = np.quantile(medians, [0.025, 0.975])
        share_lo, share_hi = np.nanquantile(shares, [0.025, 0.975])
        row |= {
            "median_delay": float(np.median(delay)),
            "lo": float(lo),
            "hi": float(hi),
            "mean_delay": float(delay.mean()),
            "cloud_share": float(gap.sum() / positive.sum()) if positive.sum() > 0 else np.nan,
            "cloud_lo": float(share_lo),
            "cloud_hi": float(share_hi),
            "median_gap": float(np.median(gap)),
        }
        rows.append(row)
    return pd.DataFrame(rows).set_index("type")


def restart_scores(
    windows: Iterable[ForecastWindow],
    model: CropSeasonModel,
    tirex: Any | None,
    *,
    step_days: int = 5,
) -> pd.DataFrame:
    """The windows after a restart, each forecast twice through the field outlook:
    `arm` `restart` as it acts on the events, `v2` as if nothing had happened
    (`OutlookSettings.act_on_events` off), against the window's truth.

    A window counts when the outlook, reading the field's series up to the window's
    origin, has restarted on an event of the current season: a cut.
    After a harvest the outlook ends and has nothing to score. The rows carry the
    columns `evaluate.paired_comparison` pairs on (`crop_key`, `lat`, `lon`,
    `origin`, `label`, `mae`, `crps`, `coverage_80`), plus the restarting `event`
    and its `event_date`.
    """
    from remote_sensing_crop_forecast.forecast.field_outlook import (
        AlertRule,
        FieldSeries,
        OutlookSettings,
        field_outlook,
    )

    rows: list[dict[str, object]] = []
    for window in windows:
        profile = model.profile_for(window.snar_code)
        if profile is None:
            continue
        context = window.timestamps[: window.context_length]
        dates = [stamp.date() for stamp in context]
        values = np.where(window.observed_context > 0, window.target_context[0], np.nan)
        reading = read_events(dates, values, profile)
        restarts = [event for event in reading.events if event.restarted]
        if not restarts or reading.ended:
            continue
        series = FieldSeries(
            dates=dates,
            values=[None if not np.isfinite(v) else float(v) for v in values],
            covariates=window.past_context,
            covariate_names=window.past_covariate_names,
            latitude=window.latitude,
            longitude=window.longitude,
        )
        truth = window.target_horizon[0]
        for arm, act in (("v2", False), ("restart", True)):
            outlook = field_outlook(
                series,
                window.snar_code,
                model,
                dates[-1],
                crop_history=window.crop_history,
                settings=OutlookSettings(
                    step_days=step_days,
                    horizon=window.horizon,
                    max_horizon=window.horizon,
                    act_on_events=act,
                    # The alert asks for a forecast as of every earlier scene and has no
                    # bearing on the fan: a count no season reaches leaves it off.
                    alert=AlertRule(count=10_000),
                ),
                tirex=tirex,
            )
            metrics = evaluate_forecast(truth, outlook.fan, window.target_context[0])
            rows.append(
                {
                    "arm": arm,
                    "crop_key": profile.crop,
                    "lat": window.latitude,
                    "lon": window.longitude,
                    "origin": window.timestamps[window.context_length].date(),
                    "label": window.label,
                    "horizon_steps": window.horizon,
                    "event": LABEL_TYPE[restarts[-1].type],
                    "event_date": restarts[-1].occurred,
                    "mae": metrics["mae"],
                    "crps": metrics["crps"],
                    "coverage_80": metrics["coverage_80"],
                    "n_scored": metrics["n_scored"],
                }
            )
    return pd.DataFrame(rows)


def radar_needed(scores: pd.DataFrame) -> bool:
    """Q16 on `delay_scores` over all types: the median delay exceeds
    `RADAR_MEDIAN_DELAY_DAYS` and more than `RADAR_CLOUD_SHARE` of it is cloud."""
    overall = scores.loc["all"]
    return bool(
        overall["median_delay"] > RADAR_MEDIAN_DELAY_DAYS
        and overall["cloud_share"] > RADAR_CLOUD_SHARE
    )


def split_halves(seasons: Mapping[str, str], seed: int) -> dict[str, str]:
    """Every field-season (key to crop key) in one of two seeded halves, `tuning` or
    `held_out`, split evenly within each crop.

    The held-out half is what the 80 % check reads: whatever is later tuned on labels
    (a learned detector, a changed threshold) may only see the tuning half.
    """
    rng = random.Random(seed)
    halves: dict[str, str] = {}
    for crop in sorted(set(seasons.values())):
        keys = sorted(key for key, value in seasons.items() if value == crop)
        rng.shuffle(keys)
        for index, key in enumerate(keys):
            halves[key] = "held_out" if index % 2 == 0 else "tuning"
    return halves


def _share_interval(
    labels: pd.DataFrame, rng: np.random.Generator, n_resamples: int
) -> tuple[float, float]:
    if labels.empty:
        return float("nan"), float("nan")
    found, total = int(labels["found"].sum()), len(labels)
    wilson_lo, wilson_hi = _wilson(found, total)
    per_season = labels.groupby("key")["found"].agg(["sum", "size"]).to_numpy(dtype=float)
    draws = rng.integers(0, len(per_season), (n_resamples, len(per_season)))
    boot = per_season[draws, 0].sum(axis=1) / per_season[draws, 1].sum(axis=1)
    boot_lo, boot_hi = np.quantile(boot, [0.025, 0.975])
    return min(wilson_lo, float(boot_lo)), max(wilson_hi, float(boot_hi))


def _wilson(successes: int, total: int, z: float = 1.959964) -> tuple[float, float]:
    share = successes / total
    centre = (share + z**2 / (2 * total)) / (1 + z**2 / total)
    half = z * np.sqrt(share * (1 - share) / total + z**2 / (4 * total**2)) / (1 + z**2 / total)
    return max(0.0, float(centre - half)), min(1.0, float(centre + half))


def _mean_interval(
    values: np.ndarray, rng: np.random.Generator, n_resamples: int
) -> tuple[float, float]:
    if values.size == 0:
        return float("nan"), float("nan")
    means = values[rng.integers(0, values.size, (n_resamples, values.size))].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def _verdict(lo: float, hi: float) -> str:
    if not np.isfinite(lo):
        return "no labels"
    if lo >= DETECTION_TARGET:
        return "passes"
    if hi < DETECTION_TARGET:
        return "below"
    return "undecided"


__all__ = [
    "DATE_TOLERANCE_DAYS",
    "DETECTION_TARGET",
    "LABEL_TYPE",
    "RADAR_CLOUD_SHARE",
    "RADAR_MEDIAN_DELAY_DAYS",
    "SCORED_TYPES",
    "cloud_gap_days",
    "delay_scores",
    "detection_scores",
    "first_detection",
    "match_events",
    "radar_needed",
    "restart_scores",
    "split_halves",
]
