"""Draw the README figures from the result tables and the shipped model.

    uv run --extra notebooks python scripts/make_figures.py
    uv run --extra notebooks python scripts/make_figures.py --no-examples   # no TiRex-2

Reads `docs/results/crop_season_summary.csv` (written by `scripts/crop_backtest.py`)
and the model in the package, writes PNGs into `docs/figures/`. The example panel
re-forecasts a few held-out site-years with the model as scored — fitted on the fit
seasons only, `data/experiments/crop_season/scored_model.json` — so it needs that
file, the collected series under `data/` and, for the correction, TiRex-2.

Colours follow the project's chart rules: one categorical slot per model in a fixed
order, persistence as a neutral reference, one hue for the calendars. Every figure
in the README sits next to a table with the same numbers.
"""

# ruff: noqa: RUF001, RUF002 — figure text uses typographic dashes on purpose.

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.forecast.crops import CROP_CALENDARS
from remote_sensing_crop_forecast.forecast.metrics import MEDIAN_INDEX
from remote_sensing_crop_forecast.forecast.season_model import CropSeasonModel

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
REFERENCE = "#9c9c9c"
#: Fixed slot order, validated all-pairs: blue, orange, aqua.
MODELS = {
    "crop_season": ("Season forecast (calendar + correction)", "#257de0", "o"),
    "climatology_anchored": ("Crop calendar, anchored", "#f47230", "s"),
    "tirex2": ("TiRex-2 zero-shot, raw curve", "#00b894", "D"),
    "last_value": ("Persistence", REFERENCE, "|"),
}


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_2,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "font.size": 9,
            "legend.frameon": False,
        }
    )


def skill_by_crop(summary: pd.DataFrame, out: Path) -> None:
    """Dot plots, one per forecast date: MAE per crop from that date to season end.

    Kept apart by date, never averaged over them: the horizons differ in length and in
    which part of the cycle they cross.
    """
    scored = set(summary["crop_key"])
    keys = [key for key in CROP_CALENDARS if key in scored]
    overall = summary[summary["model"] == "crop_season"].groupby("crop_key")["mae"].mean()
    order = sorted(keys, key=lambda key: -overall.get(key, 0.0))
    table = summary.set_index(["crop_key", "label", "model"])["mae"]
    fig, axes = plt.subplots(
        1, 3, figsize=(11, 0.34 * len(order) + 1.6), sharex=True, squeeze=False
    )
    y = np.arange(len(order))
    for column, ax in enumerate(axes[0]):
        ticks = []
        for model, (label, colour, marker) in reversed(MODELS.items()):
            xs, ys = [], []
            for row, key in enumerate(order):
                origins = CROP_CALENDARS[key].origins
                if column >= len(origins) or (key, origins[column][0], model) not in table:
                    continue
                xs.append(table[key, origins[column][0], model])
                ys.append(row)
            if not xs:
                continue
            ax.scatter(
                xs, ys,
                s=60 if marker == "|" else 34,
                marker=marker,
                color=colour,
                edgecolor=SURFACE if marker != "|" else None,
                linewidth=1.0 if marker != "|" else 2.0,
                label=label,
                zorder=3,
            )  # fmt: skip
        for key in order:
            origins = CROP_CALENDARS[key].origins
            when = (
                pd.Timestamp(2025, *origins[column][1]).strftime("%-d %b")
                if column < len(origins)
                else ""
            )
            ticks.append(f"{CROP_CALENDARS[key].label} · {when}" if column == 0 else when)
        ax.set_yticks(y, ticks)
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(left=0)
        ax.set_title(("First", "Second", "Third")[column] + " forecast date", loc="left")
    axes[0, 1].set_xlabel("Mean absolute error to season end, LAI (m² m⁻²) — lower is better")
    fig.suptitle(
        "Season forecast error by crop and forecast date, held-out seasons 2024–2026",
        x=0.01,
        ha="left",
        fontsize=10,
        fontweight="bold",
        color=TEXT,
    )
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles[::-1], names[::-1], loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def crop_calendars(model: CropSeasonModel, out: Path) -> None:
    """Small multiples: the usual LAI curve of every crop, median and 10–90 %."""
    keys = [key for key in CROP_CALENDARS if key in model.profiles]
    cols = 4
    rows = int(np.ceil(len(keys) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 2.3 * rows), sharey=True, squeeze=False)
    days = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    blue = MODELS["crop_season"][1]
    for ax, key in zip(axes.flat, keys, strict=False):
        profile = model.profiles[key]
        table = profile.climatology.tables["lai"]
        calendar = CROP_CALENDARS[key]
        # Autumn-sown crops start in October of the previous year: draw Oct..Sep.
        if calendar.autumn_sown:
            order = np.r_[273:365, 0:273]
            dates = pd.date_range("2024-10-01", periods=365, freq="D")
        else:
            order = np.arange(365)
            dates = days[:365]
        rows_ = table[order]
        ax.fill_between(dates, rows_[:, 0], rows_[:, -1], color=blue, alpha=0.18, lw=0)
        ax.plot(dates, rows_[:, MEDIAN_INDEX], color=blue, lw=2)
        ax.set_title(calendar.label, loc="left", fontsize=9)
        ax.text(
            0.99, 0.97, f"n={profile.n_curves}", transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color=TEXT_2,
        )  # fmt: skip
        ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=(1, 4, 7, 10)))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    for ax in list(axes.flat)[len(keys) :]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("LAI")
    fig.suptitle(
        "Crop calendars: median LAI and 10–90 % range across Austrian fields, 2019–2026",
        x=0.01,
        ha="left",
        fontsize=10,
        fontweight="bold",
        color=TEXT,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def example_forecasts(
    model: CropSeasonModel, out: Path, crops: list[str], label_index: int, data_root: Path
) -> None:
    """A held-out season per crop: context, forecast fan, calendar, and what happened.

    `model` must be the scored one, fitted on the fit seasons only: the shipped model
    has seen 2024-2026, and its examples would look better than the table says.
    """
    from remote_sensing_crop_forecast.forecast.correction import window_covariates
    from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow
    from remote_sensing_crop_forecast.forecast.evaluate import load_origin_windows, require_as_of
    from remote_sensing_crop_forecast.forecast.features import FeatureSpec
    from remote_sensing_crop_forecast.forecast.season_model import CropSeasonForecaster
    from remote_sensing_crop_forecast.forecast.tirex import TiRexForecaster
    from remote_sensing_crop_forecast.sampling import SampleSite

    spec = FeatureSpec(
        targets=("lai",),
        # Weather and soil for the correction, plus what its feature groups read.
        past_covariates=window_covariates(model.correction.groups),
        future_covariates=(),
        freq="5D",
        context_length=460,
        horizon=1,
        interpolate_targets=True,
        min_observed_fraction=0.15,
    )
    forecaster = CropSeasonForecaster(model, TiRexForecaster())
    rng = np.random.default_rng(7)
    blue, orange = MODELS["crop_season"][1], MODELS["climatology_anchored"][1]
    chosen: list[tuple[str, ForecastWindow]] = []
    for key in crops:
        if key not in model.profiles:
            print(f"{key}: not in the scored model, left out of the examples")
            continue
        calendar = CROP_CALENDARS[key]
        origin = calendar.origins[label_index]
        windows = []
        for directory in (data_root / "sites", data_root / "wheat"):
            require_as_of(directory / "series")
            sites = [
                SampleSite(**json.loads(x))
                for x in (directory / "sites.jsonl").read_text().splitlines()
            ]
            windows += load_origin_windows(
                directory / "series",
                sites,
                spec,
                years=[2024, 2025],
                origins=[origin],
                horizon_end=calendar.horizon_end,
                snar_codes=calendar.snar_codes,
            )
        dense = [w for w in windows if np.isfinite(w.target_horizon).sum() >= 4]
        if not dense:
            print(f"{key}: no held-out season with four observations after {origin[0]}")
            continue
        chosen.append((key, dense[int(rng.integers(len(dense)))]))
    if not chosen:
        raise SystemExit("no example to draw")
    cols = min(3, len(chosen))
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(10, 2.7 * rows), squeeze=False)
    for ax in list(axes.flat)[len(chosen) :]:
        ax.set_visible(False)
    for ax, (key, window) in zip(axes.flat, chosen, strict=False):
        calendar = CROP_CALENDARS[key]
        quantiles = forecaster.predict(window)[0]
        stamps = pd.DatetimeIndex(window.timestamps)
        split = window.context_length
        start = stamps[split] - pd.Timedelta(days=150)
        context_mask = (stamps[:split] >= start) & (window.observed_context > 0)
        ax.scatter(
            stamps[:split][context_mask],
            window.target_context[0][context_mask],
            s=12,
            color=REFERENCE,
            label="Observed before the forecast date",
            zorder=3,
        )
        horizon = stamps[split:]
        ax.fill_between(horizon, quantiles[0], quantiles[-1], color=blue, alpha=0.18, lw=0)
        ax.plot(
            horizon, quantiles[MEDIAN_INDEX], color=blue, lw=2, label="Forecast, median & 10–90 %"
        )
        cal = model.profiles[key].climatology.quantiles_on("lai", horizon)[:, MEDIAN_INDEX]
        ax.plot(
            horizon, cal, color=orange, lw=1.5, ls=(0, (1, 2)), label="Usual curve for the crop"
        )
        truth = window.target_horizon[0]
        seen = np.isfinite(truth)
        ax.scatter(
            horizon[seen], truth[seen], s=16, color=TEXT, marker="x", lw=1.2,
            label="Observed after (not seen by the model)", zorder=4,
        )  # fmt: skip
        ax.axvline(stamps[split], color=GRID, lw=1.5, zorder=1)
        ax.set_title(f"{calendar.label} · {stamps[split]:%d %b %Y}", loc="left", fontsize=9)
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
        ax.set_ylim(bottom=0)
    for ax in axes[:, 0]:
        ax.set_ylabel("LAI")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="docs/results")
    parser.add_argument("--out", default="docs/figures")
    parser.add_argument(
        "--scored-model",
        default="data/experiments/crop_season/scored_model.json",
        help="The model as scored (fit seasons only), written by crop_backtest.py",
    )
    parser.add_argument(
        "--data-root", default="data", help="Folder with sites/ and wheat/, e.g. data/asof"
    )
    parser.add_argument("--no-examples", action="store_true")
    args = parser.parse_args()
    _style()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(Path(args.results) / "crop_season_summary.csv")
    skill_by_crop(summary, out / "skill_by_crop.png")
    model = CropSeasonModel.load_default()
    if model is None:
        raise SystemExit("no shipped model — run scripts/crop_backtest.py first")
    crop_calendars(model, out / "crop_calendars.png")
    if not args.no_examples:
        scored = Path(args.scored_model)
        if not scored.exists():
            raise SystemExit(f"{scored} is missing — run scripts/crop_backtest.py first")
        example_forecasts(
            CropSeasonModel.load(scored),
            out / "example_forecasts.png",
            ["winter_wheat", "grain_maize", "soybean", "sugar_beet", "winter_rapeseed", "potato"],
            label_index=1,
            data_root=Path(args.data_root),
        )
    print(f"wrote figures to {out}")


if __name__ == "__main__":
    main()
