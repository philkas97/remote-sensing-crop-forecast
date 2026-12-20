"""Fit and score the season forecaster for every crop, then ship the fitted model.

    uv run --extra train python scripts/crop_backtest.py            # ~25 min on MPS
    uv run python scripts/crop_backtest.py --crops soybean          # one crop
    uv run python scripts/crop_backtest.py --no-tirex               # calendar only

1. **Fit** each crop's climatology on the fit seasons (default 2019-2021 and 2023 —
   2022 is missing from Sentinel-2 Collection 1, see `docs/research/forecasting.md`),
   and the anchoring timescale on forecasts made in those seasons.
2. **Fit the correction** (`forecast.correction`) on the fit seasons, out of fold:
   each fit season is forecast with climatologies fitted *without* it — for its own
   crop and for the crops of the field's earlier seasons — so neither the calendar
   nor the correction learns from a season that already knew the answer.
3. **Score** on the test seasons (default 2024-2026) against the baselines, the
   climatology, zero-shot TiRex-2 on the raw curve and TiRex-2 on the residual.
4. Save the scored model, fitted on the fit seasons only, as
   `data/experiments/crop_season/scored_model.json` — the figures' held-out examples
   are drawn with it.
5. **Refit** climatologies, timescales and the correction on every season (out of
   fold again) for the shipped model, and write it into the package — the web app
   forecasts with it.

Every site-year is scored at the calendar's fixed origins to the calendar's fixed
season end, so April and June stay separate questions. With `--all-origins` (v3, a
forecast from any day) every 5-day grid step from the crop's first origin to its
season end is an origin, for fitting the correction and the band as for scoring; the
named origins keep their labels, so they can still be reported and paired with v2.
`--reference-model` scores a saved model (v2's `scored_model.json`) on the same test
windows as `crop_season_ref` and pairs the two (`compare_all.csv`,
`compare_named.csv` in `--out-dir`).

`--extra-sites` (v3, T16) adds fields to the fit without moving the headline: their
windows join the fit, but their test windows are scored apart (`compare_new_*.csv`,
`crop_season_new_fields.csv`), so a run with and one without them are compared on the
same test windows. `--score-all-origins` fits on the named origins (v2's fit) and
scores every grid step; the results tables then keep the named origins, and
`crop_season_all_origins.csv` has the gains on every one.

With `--adapter` (v3, T15) TiRex-2's forecast of the departure from the calendar goes
through a crop adapter on its frozen head (`forecast.adapter`), trained on every grid
step of the fit seasons whatever origins the trees are fitted on. Its setting and
epochs are chosen by leave-one-season-out on the fit seasons before anything is
scored (`adapter_selection.json`); the trees' out-of-fold rows of a season read the
adapter trained without that season, and the model file records the adapter trained
on all of them.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.forecast.baselines import AnchoredClimatology, SeasonalClimatology
from remote_sensing_crop_forecast.forecast.climatology import ClimatologyResidual
from remote_sensing_crop_forecast.forecast.correction import (
    FEATURES,
    TreeEnsemble,
    feature_names,
    fit_band_scales,
    window_covariates,
)
from remote_sensing_crop_forecast.forecast.crops import CROP_CALENDARS, CropCalendar
from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow
from remote_sensing_crop_forecast.forecast.evaluate import (
    at_sites,
    backtest,
    gains_over,
    load_crop_curves,
    load_origin_windows,
    named_origins,
    paired_bootstrap,
    paired_comparison,
    require_as_of,
)
from remote_sensing_crop_forecast.forecast.features import FeatureSpec
from remote_sensing_crop_forecast.forecast.metrics import MEDIAN_INDEX
from remote_sensing_crop_forecast.forecast.season_model import (
    DEFAULT_MODEL_FILE,
    CropProfile,
    CropSeasonForecaster,
    CropSeasonModel,
    _with_mask,
    correction_features,
)
from remote_sensing_crop_forecast.sampling import SampleSite

if TYPE_CHECKING:
    # `forecast.adapter` needs torch, which a `--no-tirex` run does without.
    from remote_sensing_crop_forecast.forecast.adapter import (
        AdapterSelection,
        CropAdapter,
        FittedAdapters,
    )

logger = logging.getLogger(__name__)

PACKAGE_MODEL = Path("src/remote_sensing_crop_forecast/forecast") / DEFAULT_MODEL_FILE
#: Written next to `windows.csv`: the profiles that were scored, before the refit.
SCORED_MODEL_FILE = "scored_model.json"

#: Targets the shipped climatology carries. Only the first is backtested and decides
#: the blend weights; the others give the web app a calendar for every metric it
#: offers that has one.
DEPLOY_TARGETS = ("lai", "cire", "ndvi")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", nargs="+", default=["data/sites", "data/wheat"])
    parser.add_argument(
        "--extra-sites",
        nargs="*",
        default=[],
        metavar="DIR",
        help="datasets that join the fit and are scored apart from --sites",
    )
    parser.add_argument("--crops", nargs="+", default=list(CROP_CALENDARS))
    parser.add_argument("--target", default="lai")
    parser.add_argument("--fit-years", type=int, nargs="+", default=[2019, 2020, 2021, 2023])
    parser.add_argument("--test-years", type=int, nargs="+", default=[2024, 2025, 2026])
    parser.add_argument("--context", type=int, default=460, help="Context steps of 5 days")
    parser.add_argument("--min-observed", type=float, default=0.15)
    parser.add_argument("--no-tirex", action="store_true")
    parser.add_argument(
        "--band-by-lead",
        action="store_true",
        help="calibrate the band per crop and lead bucket (correction.LEAD_EDGES)",
    )
    parser.add_argument(
        "--per-crop",
        action="store_true",
        help="fit a correction per crop where it beats the shared one on the fit seasons",
    )
    parser.add_argument(
        "--features",
        nargs="*",
        default=[],
        metavar="GROUP",
        help="optional feature groups for the correction (correction.FEATURE_GROUPS)",
    )
    parser.add_argument(
        "--all-origins",
        action="store_true",
        help="fit and score on every grid step of each crop's season, not its named origins",
    )
    parser.add_argument(
        "--reference-model",
        default="",
        help="a saved model scored on the same test windows as crop_season_ref and paired",
    )
    parser.add_argument(
        "--adapter",
        action="store_true",
        help="forecast the departure with a crop adapter on TiRex-2's head (T15)",
    )
    parser.add_argument(
        "--adapter-max-epochs", type=int, default=12, help="adapter.DEFAULT_MAX_EPOCHS"
    )
    parser.add_argument(
        "--adapter-control",
        action="store_true",
        help="with --adapter, also fit and score the same model without it, as "
        "crop_season_control, and pair the two",
    )
    parser.add_argument(
        "--score-all-origins",
        action="store_true",
        help="score on every grid step even when fitting on the named origins",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--out-dir", default="data/experiments/crop_season")
    parser.add_argument("--results-dir", default="docs/results")
    parser.add_argument(
        "--model-out",
        default=str(PACKAGE_MODEL),
        help="Where the refitted model is written; '' to skip",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    feature_names(args.features)  # an unknown group fails here, not after an hour
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)

    overlap = set(args.fit_years) & set(args.test_years)
    if overlap:
        raise SystemExit(f"--fit-years overlaps --test-years: {sorted(overlap)}")

    datasets = [(Path(d) / "series", _sites(Path(d))) for d in (*args.sites, *args.extra_sites)]
    for series_dir, _ in datasets:
        require_as_of(series_dir)
    extra_places = [(s.lat, s.lon) for d in args.extra_sites for s in _sites(Path(d))]
    spec = FeatureSpec(
        targets=(args.target,),
        # Weather and soil for the correction only: the forecaster strips them before
        # TiRex-2 sees a window, and the TiRex-2 baselines are wrapped in `_Plain`.
        past_covariates=window_covariates(args.features),
        future_covariates=(),
        freq="5D",
        context_length=args.context,
        horizon=1,
        interpolate_targets=True,
        min_observed_fraction=args.min_observed,
    )

    tirex = None
    if not args.no_tirex:
        from remote_sensing_crop_forecast.forecast.tirex import TiRexForecaster

        tirex = TiRexForecaster(device=args.device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    curves = _CurveCache(datasets, args.target)
    crops = [key for key in args.crops if key in CROP_CALENDARS]
    profiles: dict[str, CropProfile] = {}
    fit_windows: dict[str, list[ForecastWindow]] = {}
    test_windows: dict[str, list[ForecastWindow]] = {}
    fit_report: list[dict[str, object]] = []

    for key in crops:
        calendar = CROP_CALENDARS[key]
        found = curves.get(key, args.fit_years)
        if len(found) < 8:
            print(f"{key}: {len(found)} fit curves — too few for a calendar, skipped")
            continue
        climatology = SeasonalClimatology.fit({args.target: found})
        fit_windows[key] = _windows(datasets, calendar, args.fit_years, spec, args.all_origins)
        test_windows[key] = _windows(
            datasets, calendar, args.test_years, spec, args.all_origins or args.score_all_origins
        )
        anchored = AnchoredClimatology.fit_timescale(climatology, fit_windows[key])
        profiles[key] = CropProfile(
            crop=key,
            climatology=climatology,
            timescale_days=anchored.timescale_days,
            fit_years=tuple(args.fit_years),
            n_curves=len(found),
        )
        print(
            f"{key}: {len(found)} fit curves, {len(fit_windows[key])} fit / "
            f"{len(test_windows[key])} test windows, timescale {anchored.timescale_days:.0f} d"
        )
        fit_report.append(
            {
                "crop": key,
                "fit_curves": len(found),
                "fit_windows": len(fit_windows[key]),
                "test_windows": len(test_windows[key]),
                "timescale_days": anchored.timescale_days,
            }
        )

    correction = None
    crop_corrections: dict[str, TreeEnsemble] = {}
    adapters = None
    if tirex is not None and args.adapter:
        adapters = _fit_adapters(
            curves, _adapter_windows(datasets, profiles, fit_windows, args, spec), tirex, args
        )
        (out_dir / ADAPTER_SELECTION_FILE).write_text(json.dumps(adapters.report, indent=1))
    if tirex is not None:
        started = time.time()
        correction, band_scales, crop_corrections = _fit_correction(
            *_out_of_fold(
                curves,
                fit_windows,
                args.fit_years,
                tirex,
                args,
                None if adapters is None else adapters.fitted.by_held_season,
            ),
            args.features,
            args.per_crop,
            args.band_by_lead,
        )
        print(f"correction fitted in {time.time() - started:.0f} s, band scales {band_scales}")
    else:
        band_scales = {}
    control = None
    if tirex is not None and adapters is not None and args.adapter_control:
        control = CropSeasonModel(
            profiles,
            *_fit_correction(
                *_out_of_fold(curves, fit_windows, args.fit_years, tirex, args),
                args.features,
                args.per_crop,
                args.band_by_lead,
            ),
            **_fitting(args),
        )
    model = CropSeasonModel(
        profiles,
        correction,
        band_scales,
        crop_corrections,
        **_fitting(args),
        adapter=None if adapters is None else adapters.fitted.final.to_dict(),
    )
    reference = CropSeasonModel.load(args.reference_model) if args.reference_model else None

    frames: list[pd.DataFrame] = []
    for key, profile in profiles.items():
        if not test_windows[key]:
            continue
        started = time.time()
        anchored = AnchoredClimatology(profile.climatology, profile.timescale_days)
        models: list[object] = [profile.climatology, anchored]
        if tirex is not None:
            models += [
                _Plain(tirex),
                _Plain(ClimatologyResidual(tirex, profile.climatology)),
                CropSeasonForecaster(model, tirex),
            ]
            if reference is not None:
                models.append(CropSeasonForecaster(reference, tirex, name=REFERENCE_NAME))
            if control is not None:
                models.append(CropSeasonForecaster(control, tirex, name=CONTROL_NAME))
        windows = test_windows[key]
        for horizon_key in sorted({(w.label, w.horizon) for w in windows}):
            subset = [w for w in windows if (w.label, w.horizon) == horizon_key]
            result = backtest(subset, models, include_baselines=True, batch_size=args.batch_size)
            if result.empty:
                continue
            result["crop_key"] = key
            frames.append(result)
        print(f"  {key} scored in {time.time() - started:.0f} s")

    if not frames:
        print("nothing scored")
        return

    results = pd.concat(frames, ignore_index=True)
    results["new_field"] = at_sites(results, extra_places)
    results.to_csv(out_dir / "windows.csv", index=False)
    new = results[results["new_field"]]
    results = results[~results["new_field"]]
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    if args.all_origins or args.score_all_origins:
        gains = gains_over(results, "crop_season", BASELINES)
        gains.to_csv(results_dir / "crop_season_all_origins.csv", index=False)
        print("\nevery origin\n" + gains.to_string(index=False, float_format="{:.3f}".format))
    if not new.empty:
        gains = gains_over(new, "crop_season", BASELINES)
        gains.to_csv(results_dir / "crop_season_new_fields.csv", index=False)
        print("\nthe new fields\n" + gains.to_string(index=False, float_format="{:.3f}".format))
    reported = results if args.all_origins else named_origins(results)
    summary = _summary(reported)
    paired = _paired(reported)
    summary.to_csv(results_dir / "crop_season_summary.csv", index=False)
    paired.to_csv(results_dir / "crop_season_paired.csv", index=False)
    pd.DataFrame(fit_report).to_csv(results_dir / "crop_season_fit.csv", index=False)
    print("\n" + summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n" + paired.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if reference is not None:
        _compare_with_reference(results, out_dir)
        if not new.empty:
            _compare_with_reference(new, out_dir, prefix="compare_new")
    if control is not None:
        _compare_with_reference(results, out_dir, CONTROL_NAME, "compare_control")
    # The model as scored, fitted on the fit seasons only: make_figures.py draws its
    # held-out examples with it, so the figure shows the same skill as the table.
    model.save(out_dir / SCORED_MODEL_FILE)

    if args.model_out:
        deployed = _refit_for_deployment(
            datasets,
            curves,
            profiles,
            args,
            spec,
            tirex,
            None if adapters is None else adapters.fitted.selection,
        )
        deployed.save(args.model_out)
        print(f"\nwrote {args.model_out} ({len(deployed.profiles)} crops)")


#: What `crop_season_all_origins.csv` pairs the season forecaster with.
BASELINES = ("climatology_anchored", "climatology", "tirex2-resid", "tirex2", "last_value")
#: The name `--reference-model` is scored under.
REFERENCE_NAME = "crop_season_ref"
#: The name `--adapter-control` scores the model without the adapter under.
CONTROL_NAME = "crop_season_control"
#: Written to `--out-dir` with `--adapter`: the candidates' held-out losses and the choice.
ADAPTER_SELECTION_FILE = "adapter_selection.json"


@dataclasses.dataclass
class _Adapters:
    fitted: FittedAdapters
    report: dict[str, Any]


def _adapter_windows(
    datasets: list[tuple[Path, list[SampleSite]]],
    profiles: dict[str, CropProfile],
    windows_by_crop: dict[str, list[ForecastWindow]],
    args: argparse.Namespace,
    spec: FeatureSpec,
    years: list[int] | None = None,
) -> dict[str, list[ForecastWindow]]:
    """Every grid step of `years` (the fit seasons) per crop: what the adapter trains on."""
    if args.all_origins:
        return windows_by_crop
    years = years or args.fit_years
    return {key: _windows(datasets, CROP_CALENDARS[key], years, spec, True) for key in profiles}


def _fit_adapters(
    curves: _CurveCache,
    windows_by_crop: dict[str, list[ForecastWindow]],
    tirex: Any,
    args: argparse.Namespace,
    years: list[int] | None = None,
    selection: AdapterSelection | None = None,
) -> _Adapters:
    """The crop adapter on TiRex-2's departure forecast, out of fold by season.

    Each season's windows are turned into departures from a calendar fitted without
    that season, as `_out_of_fold` does for the trees, and run through the frozen trunk
    once. With no `selection` the setting is chosen by leave-one-season-out on these
    seasons; the shipped refit passes the choice made on the fit seasons.
    """
    from remote_sensing_crop_forecast.forecast.adapter import (
        HeadItem,
        adapters_for,
        fit_adapters,
        head_items,
        is_trending,
    )
    from remote_sensing_crop_forecast.forecast.finetune import cache_trunk

    years = years or args.fit_years
    model = tirex.model.model
    crops = tuple(sorted(windows_by_crop))
    items: list[HeadItem] = []
    seasons: list[int] = []
    trending = 0
    started = time.time()
    for held in years:
        climatologies = curves.climatologies([year for year in years if year != held])
        for key, windows in windows_by_crop.items():
            if key not in climatologies:
                continue
            departure = ClimatologyResidual(None, climatologies[key])
            prepared = [departure.to_residual(_with_mask(w)) for w in windows if _season(w) == held]
            kept = [w for w in prepared if not is_trending(model, w)]
            trending += len(prepared) - len(kept)
            if not kept:
                continue
            trunk = cache_trunk(model, kept, args.batch_size)
            crop = crops.index(key)
            items.extend(item.to("cpu") for item in head_items(model, trunk, [crop] * len(trunk)))
            seasons.extend([held] * len(trunk))
        print(f"  adapter windows: {held} done, {len(items)} in all", flush=True)
    cached = time.time() - started
    started = time.time()
    if selection is None:
        fitted = fit_adapters(model, items, seasons, crops, max_epochs=args.adapter_max_epochs)
    else:
        fitted = adapters_for(model, items, seasons, crops, selection)
    for year in years:
        # A season without adapter windows is not in the final adapter either, so that
        # one is already trained without it.
        fitted.by_held_season.setdefault(year, fitted.final)
    chosen = fitted.selection
    trained = time.time() - started
    print(
        f"adapter: {chosen.config}, {chosen.epochs} epochs, "
        f"{fitted.final.n_parameters()} parameters; trunk {cached:.0f} s, "
        f"training {trained:.0f} s; {trending} trending windows left out"
    )
    report = {
        **chosen.to_dict(),
        "crops": list(crops),
        "seasons": list(years),
        "n_windows": len(items),
        "n_trending_left_out": trending,
        "n_parameters": fitted.final.n_parameters(),
        "trunk_seconds": round(cached),
        "training_seconds": round(trained),
    }
    return _Adapters(fitted, report)


def _fitting(args: argparse.Namespace) -> dict[str, str]:
    """What the model file records about how it was fitted."""
    return {
        "origins": "all" if args.all_origins else "named",
        "band_method": "per_crop_lead" if args.band_by_lead else "per_crop",
    }


def _compare_with_reference(
    results: pd.DataFrame,
    out_dir: Path,
    reference: str = REFERENCE_NAME,
    prefix: str = "compare",
) -> None:
    """`crop_season` against the reference model on every origin and on the named ones,
    paired per window with a bootstrap over field-seasons (ADR-0014)."""
    dev = results[(results["model"] == "crop_season") & (results["target"] == "lai")]
    main = results[(results["model"] == reference) & (results["target"] == "lai")]
    for name, a, b in (
        ("all", main, dev),
        ("named", named_origins(main), named_origins(dev)),
    ):
        table = paired_comparison(a, b)
        table.to_csv(out_dir / f"{prefix}_{name}.csv", index=False)
        print(f"\ncrop_season vs {reference}, {name} origins")
        print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


class _CurveCache:
    """Crop curves loaded once per crop and season, combined per set of seasons.

    The out-of-fold fits need every crop's climatology without each season in turn;
    reading the site series once per season instead of once per combination keeps
    that to a few minutes.
    """

    def __init__(self, datasets: list[tuple[Path, list[SampleSite]]], target: str) -> None:
        self.datasets = datasets
        self.target = target
        self._by_year: dict[tuple[str, int, tuple[str, ...]], dict[str, list[pd.Series]]] = {}

    def get(self, key: str, years: list[int], targets: tuple[str, ...] | None = None) -> list:
        return self.get_all(key, years, targets or (self.target,))[(targets or (self.target,))[0]]

    def get_all(
        self, key: str, years: list[int], targets: tuple[str, ...]
    ) -> dict[str, list[pd.Series]]:
        out: dict[str, list[pd.Series]] = {target: [] for target in targets}
        for year in years:
            cache_key = (key, year, targets)
            if cache_key not in self._by_year:
                self._by_year[cache_key] = _curves(
                    self.datasets, CROP_CALENDARS[key], [year], targets
                )
            for target, series in self._by_year[cache_key].items():
                out[target].extend(series)
        return out

    def climatologies(self, years: list[int]) -> dict[str, SeasonalClimatology]:
        """Every crop with enough curves in `years`, for the fields' earlier seasons."""
        out = {}
        for key in CROP_CALENDARS:
            found = self.get(key, years)
            if len(found) >= 8:
                out[key] = SeasonalClimatology.fit({self.target: found})
        return out


def _sites(directory: Path) -> list[SampleSite]:
    return [SampleSite(**json.loads(line)) for line in (directory / "sites.jsonl").open()]


def _curves(
    datasets: list[tuple[Path, list[SampleSite]]],
    calendar: CropCalendar,
    years: list[int],
    targets: tuple[str, ...],
) -> dict[str, list[pd.Series]]:
    curves: dict[str, list[pd.Series]] = {target: [] for target in targets}
    for series_dir, sites in datasets:
        found = load_crop_curves(
            series_dir,
            sites,
            years=years,
            snar_codes=calendar.snar_codes,
            targets=targets,
            season_start=calendar.season_start,
            season_end=calendar.season_end,
            start_in_previous_year=calendar.season_start_previous_year,
        )
        for target, series in found.items():
            curves[target].extend(series)
    return curves


def _windows(
    datasets: list[tuple[Path, list[SampleSite]]],
    calendar: CropCalendar,
    years: list[int],
    spec: FeatureSpec,
    every_step: bool = False,
) -> list[ForecastWindow]:
    windows: list[ForecastWindow] = []
    for series_dir, sites in datasets:
        windows.extend(
            load_origin_windows(
                series_dir,
                sites,
                spec,
                years=years,
                origins=calendar.origins,
                horizon_end=calendar.horizon_end,
                snar_codes=calendar.snar_codes,
                every_step=every_step,
            )
        )
    return windows


def _out_of_fold(
    curves: _CurveCache,
    windows_by_crop: dict[str, list[ForecastWindow]],
    years: list[int],
    tirex: object,
    args: argparse.Namespace,
    adapters: Mapping[int, CropAdapter] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Correction rows for every window of `years`, each season forecast without itself.

    With `adapters` (by held season) TiRex-2's departure forecast of a season comes
    from the adapter trained without that season.

    Returns, one entry per horizon step: the features, the target (what the anchored
    calendar's median got wrong, NaN where the step was cloudy), the season, the crop
    and the anchored fan — the last three for calibrating the band.
    """
    if adapters is not None:
        from remote_sensing_crop_forecast.forecast.adapter import AdaptedTiRex
    rows: list[np.ndarray] = []
    target: list[np.ndarray] = []
    seasons: list[np.ndarray] = []
    crops: list[np.ndarray] = []
    fans_out: list[np.ndarray] = []
    for held in years:
        rest = [year for year in years if year != held]
        climatologies = curves.climatologies(rest)
        for key, windows in windows_by_crop.items():
            if key not in climatologies:
                continue
            held_windows = [w for w in windows if _season(w) == held]
            if not held_windows:
                continue
            anchored = AnchoredClimatology.fit_timescale(
                climatologies[key], [w for w in windows if _season(w) != held]
            )
            profile = CropProfile(key, climatologies[key], anchored.timescale_days)
            departure_model = None if adapters is None else AdaptedTiRex(tirex, adapters[held], key)
            for horizon in sorted({w.horizon for w in held_windows}):
                group = [w for w in held_windows if w.horizon == horizon]
                for start in range(0, len(group), args.batch_size):
                    chunk = group[start : start + args.batch_size]
                    fans = [anchored.predict(w) for w in chunk]
                    features = correction_features(
                        profile,
                        chunk,
                        tirex,
                        climatologies,
                        anchored=fans,
                        groups=args.features,
                        departure_model=departure_model,
                    )
                    for window, fan, block in zip(chunk, fans, features, strict=True):
                        rows.append(block)
                        target.append(window.target_horizon[0] - fan[0, MEDIAN_INDEX])
                        seasons.append(np.full(window.horizon, held))
                        crops.append(np.full(window.horizon, key))
                        fans_out.append(fan[0].T)
        print(f"  out of fold: {held} done, {sum(len(t) for t in target)} steps", flush=True)
    return (
        np.vstack(rows),
        np.concatenate(target),
        np.concatenate(seasons),
        np.concatenate(crops),
        np.vstack(fans_out),
    )


#: Tree settings a crop's own correction is chosen from (`--per-crop`), besides the
#: shared correction itself: v1's, smaller trees, finer leaves, stronger shrinkage.
CROP_TREE_GRID: tuple[dict[str, Any], ...] = (
    {},
    {"max_leaf_nodes": 7, "min_samples_leaf": 100, "max_iter": 200},
    {"min_samples_leaf": 50},
    {"max_leaf_nodes": 7, "min_samples_leaf": 400, "learning_rate": 0.03},
)
#: Scored steps a crop needs before it may get a correction of its own.
MIN_CROP_STEPS = 2000


def _fit_correction(
    rows: np.ndarray,
    target: np.ndarray,
    seasons: np.ndarray,
    crops: np.ndarray,
    anchored: np.ndarray,
    groups: Sequence[str] = (),
    per_crop: bool = False,
    band_by_lead: bool = False,
) -> tuple[TreeEnsemble, dict[str, Any], dict[str, TreeEnsemble]]:
    """The shared correction, band scales from a season-by-season cross-fit and, with
    `per_crop`, a correction per crop where one beats the shared one.

    The band is calibrated on corrections the trees made for a season they were not
    fitted on; on their own training rows they would look too good. A crop's own
    correction is chosen the same way: by its leave-one-season-out error on the rows
    given here (the fit seasons), against the shared correction's.
    """
    correction = TreeEnsemble.fit(rows, target, groups)
    out_of_fold = _leave_season_out(rows, target, seasons, groups)
    crop_corrections: dict[str, TreeEnsemble] = {}
    if per_crop:
        for crop in sorted(set(crops.tolist())):
            mine = crops == crop
            scored = mine & np.isfinite(target)
            if scored.sum() < MIN_CROP_STEPS:
                continue
            best = float(np.nanmean(np.abs(target[scored] - out_of_fold[scored])))
            chosen: tuple[dict[str, Any], bool, np.ndarray] | None = None
            # With feature groups on, a crop may also drop them: its trees see the
            # group columns as missing throughout, so they never split on them.
            for drop in (False, True) if groups else (False,):
                crop_rows = _without_groups(rows[mine]) if drop else rows[mine]
                for params in CROP_TREE_GRID:
                    oof = _leave_season_out(crop_rows, target[mine], seasons[mine], groups, params)
                    error = float(np.nanmean(np.abs(target[mine] - oof)[np.isfinite(target[mine])]))
                    if error < best:
                        best, chosen = error, (params, drop, oof)
            if chosen is None:
                print(f"  {crop}: shared correction")
                continue
            params, drop, oof = chosen
            label = (params or "v1 settings", "without groups" if drop else "")
            print(f"  {crop}: own correction {label}, MAE {best:.3f}")
            crop_rows = _without_groups(rows[mine]) if drop else rows[mine]
            crop_corrections[crop] = TreeEnsemble.fit(crop_rows, target[mine], groups, params)
            out_of_fold[mine] = oof
    truth = target + anchored[:, MEDIAN_INDEX]
    leads = rows[:, FEATURES.index("lead")] if band_by_lead else None
    bands = fit_band_scales(crops, truth, anchored, out_of_fold, leads=leads)
    return correction, bands, crop_corrections


def _without_groups(rows: np.ndarray) -> np.ndarray:
    """The rows with every feature-group column missing (never split on, see `fit`)."""
    out = rows.copy()
    out[:, len(FEATURES) :] = np.nan
    return out


def _leave_season_out(
    rows: np.ndarray,
    target: np.ndarray,
    seasons: np.ndarray,
    groups: Sequence[str],
    params: dict[str, Any] | None = None,
) -> np.ndarray:
    """Each season's correction from trees fitted on the other seasons (NaN if alone)."""
    out = np.full(len(target), np.nan)
    for season in np.unique(seasons):
        held = seasons == season
        if held.all():
            continue
        fold = TreeEnsemble.fit(rows[~held], target[~held], groups, params)
        out[held] = fold.predict(rows[held])
    return out


class _Plain:
    """A forecaster that never sees the window's past covariates.

    The windows carry weather and soil for the correction; TiRex-2 as a baseline must
    be scored as it always was, on the curve alone.
    """

    def __init__(self, base: Any) -> None:
        self.base = base
        self.name = getattr(base, "name", type(base).__name__)

    def predict_batch(self, windows: list[ForecastWindow]) -> list[np.ndarray]:
        plain = [
            dataclasses.replace(w, past_context=None, past_covariate_names=()) for w in windows
        ]
        return list(self.base.predict_batch(plain))

    def predict(self, window: ForecastWindow) -> np.ndarray:
        return self.predict_batch([window])[0]


def _season(window: ForecastWindow) -> int:
    return int(window.timestamps[window.context_length].year)


def _refit_for_deployment(
    datasets: list[tuple[Path, list[SampleSite]]],
    curves: _CurveCache,
    profiles: dict[str, CropProfile],
    args: argparse.Namespace,
    spec: FeatureSpec,
    tirex: object | None,
    selection: AdapterSelection | None = None,
) -> CropSeasonModel:
    """Climatology, timescale and correction on every season; with `selection`, the
    crop adapter too, in the setting chosen on the fit seasons."""
    years = sorted({*args.fit_years, *args.test_years})
    deployed: dict[str, CropProfile] = {}
    windows_by_crop: dict[str, list[ForecastWindow]] = {}
    for key in profiles:
        found = curves.get_all(key, years, DEPLOY_TARGETS)
        climatology = SeasonalClimatology.fit(found)
        windows_by_crop[key] = _windows(
            datasets, CROP_CALENDARS[key], years, spec, args.all_origins
        )
        anchored = AnchoredClimatology.fit_timescale(climatology, windows_by_crop[key])
        deployed[key] = CropProfile(
            crop=key,
            climatology=climatology,
            timescale_days=anchored.timescale_days,
            fit_years=tuple(years),
            n_curves=len(found[DEPLOY_TARGETS[0]]),
        )
    correction = None
    if tirex is not None:
        adapters = None
        if selection is not None:
            adapters = _fit_adapters(
                curves,
                _adapter_windows(datasets, profiles, windows_by_crop, args, spec, years),
                tirex,
                args,
                years,
                selection,
            ).fitted
        correction, band_scales, crop_corrections = _fit_correction(
            *_out_of_fold(
                curves,
                windows_by_crop,
                years,
                tirex,
                args,
                None if adapters is None else adapters.by_held_season,
            ),
            args.features,
            args.per_crop,
            args.band_by_lead,
        )
        print(f"deployed band scales {band_scales}")
        return CropSeasonModel(
            deployed,
            correction,
            band_scales,
            crop_corrections,
            **_fitting(args),
            adapter=None if adapters is None else adapters.final.to_dict(),
        )
    return CropSeasonModel(deployed, correction, **_fitting(args))


def _summary(results: pd.DataFrame) -> pd.DataFrame:
    grouped = results.groupby(["crop_key", "label", "model"]).agg(
        mae=("mae", "mean"),
        crps=("crps", "mean"),
        coverage_80=("coverage_80", "mean"),
        n=("mae", "size"),
    )
    return grouped.reset_index().sort_values(["crop_key", "label", "mae"])


def _paired(results: pd.DataFrame) -> pd.DataFrame:
    """`crop_season` against each reference, paired on the window, with an interval."""
    keys = ["crop_key", "label", "lat", "lon", "origin"]
    table = results.pivot_table(index=keys, columns="model", values="mae", aggfunc="mean")
    rows = []
    for reference in ("climatology_anchored", "tirex2", "last_value"):
        if "crop_season" not in table or reference not in table:
            continue
        for (crop, label), group in table.groupby(level=["crop_key", "label"]):
            pair = group[["crop_season", reference]].dropna()
            if len(pair) < 3:
                continue
            mean, low, high = paired_bootstrap((pair[reference] - pair["crop_season"]).to_numpy())
            base = float(pair[reference].mean())
            rows.append(
                {
                    "crop_key": crop,
                    "label": label,
                    "vs": reference,
                    "crop_season_mae": float(pair["crop_season"].mean()),
                    "vs_mae": base,
                    "gain_pct": 100 * mean / base,
                    "ci_low_pct": 100 * low / base,
                    "ci_high_pct": 100 * high / base,
                    "n": len(pair),
                }
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    sys.exit(main())
