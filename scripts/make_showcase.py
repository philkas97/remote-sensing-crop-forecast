"""Draw the showcase figure at the top of the README: four winter-wheat forecasts.

    uv run --extra notebooks python scripts/make_showcase.py
    uv run --extra notebooks python scripts/make_showcase.py --list   # the candidates

Every held-out winter-wheat field with a forecast on 15 April 2024 or 2025 is forecast
with the model as scored (`data/experiments/crop_season/scored_model.json`, fitted on
the fit seasons only). The four drawn are **picked, not typical**: from the fields with
at least 11 later observations, at least 90 % of them inside the 80 % band and a
forecast error below 0.55, chosen to show a field below and fields above the usual
curve. `--list` prints every candidate with its error, so the pick can be checked.
The bar chart underneath is the honest part: mean error over all held-out
forecasts, read from `docs/results/crop_season_summary.csv`.

It also draws `docs/figures/limitations.png` for the README's "Where it fails": three
held-out forecasts of other crops that missed (`FAILURES`, picked from the worst of
their crop), under the share of all held-out forecasts off by more than 1 LAI, read
from `data/experiments/crop_season/windows.csv`.
"""

# ruff: noqa: RUF001 — figure text uses typographic dashes on purpose.

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.forecast.correction import window_covariates
from remote_sensing_crop_forecast.forecast.crops import CROP_CALENDARS
from remote_sensing_crop_forecast.forecast.evaluate import load_origin_windows, require_as_of
from remote_sensing_crop_forecast.forecast.features import FeatureSpec
from remote_sensing_crop_forecast.forecast.metrics import MEDIAN_INDEX
from remote_sensing_crop_forecast.forecast.season_model import (
    CropSeasonForecaster,
    CropSeasonModel,
)
from remote_sensing_crop_forecast.forecast.tirex import TiRexForecaster
from remote_sensing_crop_forecast.sampling import SampleSite

# (latitude, longitude, year) — the hero first.
PICKS = [
    (47.38271, 16.34245, 2025),
    (48.10603, 13.75387, 2024),
    (48.68484, 15.83207, 2025),
    (48.01490, 13.45687, 2025),
]
# Three held-out forecasts that went wrong, for `docs/figures/limitations.png`:
# (crop, forecast date, latitude, longitude, year, title, what happened).
FAILURES = [
    ("grassland_forage", "may01", 47.34474, 11.66140, 2025, "Grassland", "mown days later"),
    ("soybean", "jun01", 47.05787, 16.46515, 2024, "Soybean", "stayed bare until August"),
    ("sugar_beet", "jun01", 48.20742, 15.88166, 2024, "Sugar beet", "peaked and fell early"),
]
SITE_DIRS = ("sites", "wheat")
BLUE, ORANGE, GREY = "#257de0", "#e8692a", "#9aa29e"
INK, MUTED, BG, RULE = "#16201b", "#5a6560", "#f7f9f8", "#c9d1cd"
MISS = "#b3261e"


def forecasts(
    scored: Path,
    device: str,
    crop: str = "winter_wheat",
    origin: str | None = None,
    years: tuple[int, ...] = (2024, 2025),
    sites: tuple[tuple[float, float], ...] | None = None,
    *,
    data_root: Path,
) -> list[dict]:
    """Every held-out season of `crop` forecast from `origin` (default: its first)."""
    model = CropSeasonModel.load(scored)
    spec = FeatureSpec(
        targets=("lai",),
        past_covariates=window_covariates(model.correction.groups),
        future_covariates=(),
        freq="5D",
        context_length=460,
        horizon=1,
        interpolate_targets=True,
        min_observed_fraction=0.15,
    )
    calendar = CROP_CALENDARS[crop]
    origins = [o for o in calendar.origins if origin in (None, o[0])][:1]
    windows = []
    for folder in (data_root / name for name in SITE_DIRS):
        require_as_of(folder / "series")
        lines = (folder / "sites.jsonl").read_text().splitlines()
        found = [SampleSite(**json.loads(line)) for line in lines]
        if sites is not None:
            found = [
                s
                for s in found
                if any(abs(s.lat - a) < 1e-3 and abs(s.lon - b) < 1e-3 for a, b in sites)
            ]
        windows += load_origin_windows(
            folder / "series",
            found,
            spec,
            years=list(years),
            origins=origins,
            horizon_end=calendar.horizon_end,
            snar_codes=calendar.snar_codes,
        )
    windows = [w for w in windows if np.isfinite(w.target_horizon).sum() >= 8]
    profile = model.profiles[crop]
    predictions = CropSeasonForecaster(model, TiRexForecaster(device=device)).predict_batch(windows)
    out = []
    for window, fan in zip(windows, predictions, strict=True):
        if fan is None:
            continue
        q = fan[0]
        usual = profile.climatology.predict(window)[0][MEDIAN_INDEX]
        truth = window.target_horizon[0]
        ok = np.isfinite(truth)
        out.append(
            {
                "window": window,
                "q": q,
                "usual": usual,
                "year": pd.Timestamp(window.timestamps[window.context_length]).year,
                "mae": float(np.mean(np.abs(truth[ok] - q[MEDIAN_INDEX][ok]))),
                "mae_usual": float(np.mean(np.abs(truth[ok] - usual[ok]))),
                "inside": float(np.mean((truth[ok] >= q[0][ok]) & (truth[ok] <= q[-1][ok]))),
                "n": int(ok.sum()),
            }
        )
    return out


def _find(rows: list[dict], lat: float, lon: float, year: int) -> dict:
    for row in rows:
        w = row["window"]
        if row["year"] == year and abs(w.latitude - lat) < 1e-4 and abs(w.longitude - lon) < 1e-4:
            return row
    raise SystemExit(f"no forecast for {lat}, {lon} in {year} — has the data changed?")


def _panel(ax: plt.Axes, row: dict, big: bool) -> pd.Timestamp:
    w = row["window"]
    stamps = pd.DatetimeIndex(w.timestamps)
    n = w.context_length
    origin, horizon, q = stamps[n], stamps[n:], row["q"]
    truth = w.target_horizon[0]
    ok = np.isfinite(truth)
    start = origin - pd.Timedelta(days=110 if big else 75)
    seen = (stamps[:n] >= start) & (w.observed_context > 0)
    end = horizon[-1] + pd.Timedelta(days=6)
    ax.set_facecolor(BG)
    ax.axvspan(origin, end, color="#eaf2fb", lw=0, zorder=0)
    ax.scatter(
        stamps[:n][seen], w.target_context[0][seen], s=60 if big else 30, color=GREY, zorder=3
    )
    ax.plot(horizon, row["usual"], color=ORANGE, lw=2.6 if big else 2, ls=(0, (4, 3)), zorder=3)
    ax.fill_between(horizon, q[0], q[-1], color=BLUE, alpha=0.18, lw=0, zorder=2)
    ax.plot(horizon, q[MEDIAN_INDEX], color=BLUE, lw=4 if big else 3, zorder=4)
    ax.scatter(
        horizon[ok],
        truth[ok],
        s=110 if big else 55,
        marker="x",
        color=INK,
        lw=2.6 if big else 2,
        zorder=5,
    )
    ax.axvline(origin, color=MUTED, lw=1.4, ls="--", zorder=1)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=None if big else range(1, 13, 2)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    top = max(
        4.6, np.nanmax(row["usual"]) * 1.12, np.nanmax(q[-1]) * 1.05, np.nanmax(truth[ok]) * 1.08
    )
    ax.set_ylim(0, top)
    ax.set_xlim(start, end)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e3e8e5", lw=1)
    ax.set_axisbelow(True)
    return origin


def draw(rows: list[dict], summary: pd.DataFrame, out: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 15,
            "axes.edgecolor": RULE,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.labelcolor": MUTED,
        }
    )
    picks = [_find(rows, *pick) for pick in PICKS]
    fig = plt.figure(figsize=(12, 15), dpi=100, facecolor=BG)
    fig.text(
        0.06,
        0.965,
        "Forecasting crop growth from space with TiRex-2",
        fontsize=32,
        fontweight="bold",
        color=INK,
        va="top",
    )
    fig.text(
        0.06,
        0.93,
        "From satellite images up to today, forecast how the crop grows until "
        "harvest.\nWinter wheat fields in Austria the model never saw (2024–2025).",
        fontsize=17,
        color=MUTED,
        va="top",
        linespacing=1.45,
    )

    hero = picks[0]
    ax = fig.add_axes((0.08, 0.575, 0.88, 0.27))
    origin = _panel(ax, hero, big=True)
    below = np.nanmax(hero["q"][MEDIAN_INDEX]) < np.nanmax(hero["usual"])
    story = "stays well below a normal year" if below else "grows well above a normal year"
    ax.set_title(
        f"Forecast on {origin:%-d %B %Y}: this field {story} — and it did",
        loc="left",
        fontsize=20,
        color=INK,
        pad=12,
        fontweight="bold",
    )
    ax.set_ylabel("Green leaf area (LAI)", fontsize=15)
    top = ax.get_ylim()[1]
    ax.text(
        origin + pd.Timedelta(days=2), top * 0.97, "  forecast", color=MUTED, fontsize=15, va="top"
    )
    ax.text(
        origin - pd.Timedelta(days=2),
        top * 0.97,
        "satellite so far  ",
        color=MUTED,
        fontsize=15,
        va="top",
        ha="right",
    )
    w = hero["window"]
    horizon = pd.DatetimeIndex(w.timestamps)[w.context_length :]
    peak = int(np.nanargmax(hero["usual"]))
    ax.annotate(
        "What winter wheat\nusually does",
        xy=(horizon[peak], hero["usual"][peak]),
        xytext=(horizon[peak] + pd.Timedelta(days=24), hero["usual"][peak] + 0.05),
        color=ORANGE,
        fontsize=16,
        fontweight="bold",
        va="center",
        arrowprops={"arrowstyle": "-", "color": ORANGE, "lw": 1.5},
    )
    ax.annotate(
        "My forecast model, built on TiRex-2\n(line: most likely, band: 80 % range)",
        xy=(horizon[6], hero["q"][MEDIAN_INDEX][6]),
        xytext=(origin - pd.Timedelta(days=100), 3.1),
        color=BLUE,
        fontsize=16,
        fontweight="bold",
        va="center",
        arrowprops={"arrowstyle": "-", "color": BLUE, "lw": 1.5},
    )
    truth = w.target_horizon[0]
    first = np.flatnonzero(np.isfinite(truth))[1]
    ax.annotate(
        "What actually happened\n(hidden from the model)",
        xy=(horizon[first], truth[first]),
        xytext=(origin - pd.Timedelta(days=100), 1.9),
        color=INK,
        fontsize=16,
        fontweight="bold",
        va="center",
        arrowprops={"arrowstyle": "-", "color": INK, "lw": 1.5},
    )

    for x, row in zip((0.08, 0.40, 0.72), picks[1:], strict=True):
        small = fig.add_axes((x, 0.335, 0.25, 0.15))
        origin = _panel(small, row, big=False)
        weaker = np.nanmax(row["q"][MEDIAN_INDEX]) < np.nanmax(row["usual"])
        small.set_title(
            f"Forecast on {origin:%-d %b %Y}\n{'weaker' if weaker else 'stronger'} than usual",
            loc="left",
            fontsize=16,
            color=INK,
            pad=8,
        )
        small.tick_params(labelsize=12)

    def pooled(model: str) -> float:
        rows = summary[summary.model == model]
        return float((rows.mae * rows.n).sum() / rows.n.sum())

    n = int(summary[summary.model == "crop_season"].n.sum())
    crops = summary[summary.model == "crop_season"].crop_key.nunique()
    bars = [
        ("What the crop usually does", pooled("climatology"), ORANGE, 0.55),
        ("… adjusted to this field", pooled("climatology_anchored"), ORANGE, 0.85),
        ("TiRex-2 + learned correction", pooled("crop_season"), BLUE, 1.0),
    ]
    fig.text(
        0.06,
        0.26,
        f"Is it better than the usual curve? Across all {crops} crops:",
        fontsize=20,
        fontweight="bold",
        color=INK,
        va="center",
    )
    fig.text(
        0.06,
        0.235,
        f"average forecast error until harvest · {n:,} forecasts for fields "
        "and years the model never saw",
        fontsize=14,
        color=MUTED,
        va="center",
    )
    box = (0.42, 0.075, 0.46, 0.13)
    bx = fig.add_axes(box)
    bx.set_facecolor(BG)
    for i, (name, value, colour, alpha) in enumerate(bars):
        y = len(bars) - 1 - i
        weight = "bold" if colour == BLUE else "normal"
        bx.barh(y, value, height=0.56, color=colour, alpha=alpha)
        bx.text(
            value + 0.015, y, f"{value:.2f}", va="center", fontsize=17, color=INK, fontweight=weight
        )
        fig.text(
            0.40,
            box[1] + box[3] * (y + 0.5) / len(bars),
            name,
            ha="right",
            va="center",
            fontsize=17,
            color=INK,
            fontweight=weight,
        )
    bx.set_xlim(0, 1.05)
    bx.set_ylim(-0.5, len(bars) - 0.5)
    bx.axis("off")
    gain = 1 - bars[2][1] / bars[1][1]
    fig.text(
        0.96,
        box[1] + box[3] * 0.5 / len(bars),
        f"−{gain:.0%}\nerror".replace("%", " %"),
        ha="right",
        va="center",
        fontsize=22,
        fontweight="bold",
        color=BLUE,
        linespacing=1.0,
    )

    fig.text(
        0.06,
        0.025,
        "github.com/philkas97/remote-sensing-crop-forecast",
        fontsize=16,
        color=INK,
        fontweight="bold",
        va="center",
    )
    fig.text(
        0.96,
        0.025,
        "Copernicus Sentinel-2 · AMA INVEKOS · TiRex-2 (NXAI)",
        fontsize=13,
        color=MUTED,
        va="center",
        ha="right",
    )
    fig.savefig(out, dpi=100, facecolor=BG)
    plt.close(fig)


def draw_limitations(rows: list[dict], windows: pd.DataFrame, out: Path) -> None:
    """Three forecasts that missed, under the share of held-out forecasts that miss."""
    scored = windows[windows.model == "crop_season"]
    off = scored.groupby("crop_key").mae.apply(lambda e: float((e > 1).mean()))
    fig = plt.figure(figsize=(12, 6.4), dpi=100, facecolor=BG)
    fig.text(
        0.06, 0.94, "Where the forecast fails", fontsize=26, fontweight="bold", color=INK, va="top"
    )
    fig.text(
        0.06,
        0.855,
        (
            f"{(scored.mae > 1).mean():.0%} of the {len(scored):,} held-out forecasts are off "
            f"by more than 1 LAI on average: sugar beet {off['sugar_beet']:.0%},\n"
            f"grassland {off['grassland_forage']:.0%}, winter wheat {off['winter_wheat']:.0%}. "
            "When to mow, sow or harvest is the farmer's decision —\n"
            "the satellite cannot see it coming."
        ).replace("%", " %"),
        fontsize=15,
        color=MUTED,
        va="top",
        linespacing=1.45,
    )
    for x, (row, pick) in zip((0.08, 0.40, 0.72), zip(rows, FAILURES, strict=True), strict=True):
        ax = fig.add_axes((x, 0.11, 0.25, 0.44))
        origin = _panel(ax, row, big=False)
        name, note = pick[-2:]
        ax.set_title(f"{name} · {origin:%-d %b %Y}", loc="left", fontsize=16, color=INK, pad=30)
        ax.text(
            0,
            1.04,
            f"missed: {note}",
            transform=ax.transAxes,
            fontsize=16,
            color=MISS,
            fontweight="bold",
            va="bottom",
        )
        ax.tick_params(labelsize=12)
    fig.text(
        0.06,
        0.025,
        "Grey: satellite before the forecast date · blue: forecast and 80 % band · "
        "dashed: the crop's usual curve · ×: what happened",
        fontsize=12,
        color=MUTED,
        va="center",
    )
    fig.savefig(out, dpi=100, facecolor=BG)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scored-model", default="data/experiments/crop_season/scored_model.json")
    parser.add_argument("--results", default="docs/results/crop_season_summary.csv")
    parser.add_argument("--out", default="docs/figures/showcase.png")
    parser.add_argument("--limitations-out", default="docs/figures/limitations.png")
    parser.add_argument(
        "--windows",
        default="data/experiments/crop_season/windows.csv",
        help="Per-forecast scores from crop_backtest.py, for the share that misses",
    )
    parser.add_argument(
        "--data-root", default="data", help="Folder with sites/ and wheat/, e.g. data/asof"
    )
    parser.add_argument("--device", default="cpu", help="TiRex-2 device: cpu, mps or cuda")
    parser.add_argument("--list", action="store_true", help="Print the candidates and stop")
    args = parser.parse_args()
    scored = Path(args.scored_model)
    if not scored.exists():
        raise SystemExit(f"{scored} is missing — run scripts/crop_backtest.py first")
    root = Path(args.data_root)
    rows = forecasts(scored, args.device, data_root=root)
    if args.list:
        table = pd.DataFrame(
            {
                "lat": round(r["window"].latitude, 5),
                "lon": round(r["window"].longitude, 5),
                "year": r["year"],
                "n": r["n"],
                "inside": r["inside"],
                "mae": r["mae"],
                "mae_usual": r["mae_usual"],
            }
            for r in rows
        )
        good = table[(table.n >= 11) & (table.inside >= 0.9) & (table.mae < 0.55)]
        print(good.sort_values("mae").round(2).to_string(index=False))
        median = table.mae.median()
        print(f"\n{len(good)} of {len(table)} fields pass; median error of all {median:.2f}")
        return
    draw(rows, pd.read_csv(args.results), Path(args.out))
    print(f"wrote {args.out}")
    failures = [
        _find(
            forecasts(scored, args.device, crop, origin, (year,), ((lat, lon),), data_root=root),
            lat,
            lon,
            year,
        )
        for crop, origin, lat, lon, year, *_ in FAILURES
    ]
    draw_limitations(failures, pd.read_csv(args.windows), Path(args.limitations_out))
    print(f"wrote {args.limitations_out}")


if __name__ == "__main__":
    main()
