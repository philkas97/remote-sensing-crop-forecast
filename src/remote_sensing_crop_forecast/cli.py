"""Command line interface.

Thin by design: every command parses arguments, calls into `collect.py`, and prints.
No data logic lives here.
"""

from __future__ import annotations

import dataclasses
import json
from datetime import date
from pathlib import Path
from typing import Annotated

import numpy as np
import typer

from remote_sensing_crop_forecast.collect import (
    PointCollector,
    build_growth_series,
)
from remote_sensing_crop_forecast.models import PointQuery
from remote_sensing_crop_forecast.sources import InvekosSource

app = typer.Typer(
    help="Point-based remote sensing, weather, soil and crop data for Austria.",
    no_args_is_help=True,
)

LatOpt = Annotated[float, typer.Option("--lat", help="Latitude (WGS84)")]
LonOpt = Annotated[float, typer.Option("--lon", help="Longitude (WGS84)")]
StartOpt = Annotated[str, typer.Option("--start", help="Start date, YYYY-MM-DD")]
EndOpt = Annotated[str, typer.Option("--end", help="End date, YYYY-MM-DD")]


def _query(lat: float, lon: float, start: str, end: str) -> PointQuery:
    query = PointQuery(
        lat=lat, lon=lon, start=date.fromisoformat(start), end=date.fromisoformat(end)
    )
    if not query.in_austria:
        typer.secho(
            f"warning: ({lat}, {lon}) is outside Austria — INVEKOS crop data and "
            "eBOD soil data will be unavailable. Did you swap lat and lon?",
            fg=typer.colors.YELLOW,
            err=True,
        )
    return query


@app.command()
def collect(
    lat: LatOpt,
    lon: LonOpt,
    start: StartOpt,
    end: EndOpt,
    out: Annotated[Path | None, typer.Option("--out", help="Write bundle JSON here")] = None,
    max_scenes: Annotated[int | None, typer.Option(help="Cap Sentinel-2 scenes")] = None,
    no_satellite: Annotated[bool, typer.Option("--no-satellite")] = False,
) -> None:
    """Fetch everything known about a point over a date range."""
    query = _query(lat, lon, start, end)
    with PointCollector() as collector:
        bundle = collector.collect(query, include_satellite=not no_satellite, max_scenes=max_scenes)

    usable = len(bundle.usable_observations)
    typer.echo(
        f"observations: {len(bundle.observations)} ({usable} cloud-free)  "
        f"weather series: {len(bundle.weather)}  "
        f"soil profiles: {len(bundle.soil)}  "
        f"crop years: {len(bundle.crops)}"
    )
    for parcel in bundle.crops:
        edge = (
            f", {parcel.distance_to_edge_m:.0f} m to edge"
            if parcel.distance_to_edge_m is not None
            else ""
        )
        typer.echo(f"  {parcel.year}: {parcel.crop_name} ({parcel.snar_code}){edge}")
    for name, message in bundle.errors.items():
        typer.secho(f"  ! {name}: {message}", fg=typer.colors.RED, err=True)
    for line in bundle.attributions():
        typer.secho(f"  © {line}", fg=typer.colors.BLUE)

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(bundle.model_dump_json(indent=2))
        typer.echo(f"wrote {out}")


@app.command()
def series(
    lat: LatOpt,
    lon: LonOpt,
    start: StartOpt,
    end: EndOpt,
    index: Annotated[str, typer.Option("--index", help="Vegetation index to use")] = "ndvi",
    freq: Annotated[str, typer.Option("--freq", help="Resampling cadence")] = "5D",
    out: Annotated[Path | None, typer.Option("--out", help="Write CSV here")] = None,
) -> None:
    """Build a regular growth-curve series ready for forecasting."""
    query = _query(lat, lon, start, end)
    with PointCollector() as collector:
        bundle = collector.collect(query, include_soil=False)

    frame = build_growth_series(bundle, index=index, freq=freq)
    if frame.empty:
        typer.secho("no usable observations in this range", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)

    typer.echo(frame.to_string(max_rows=60))
    typer.echo(
        f"\n{len(frame)} steps, {int(frame['observed'].sum())} real observations "
        f"({frame['observed'].mean():.0%} coverage)"
    )
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out)
        typer.echo(f"wrote {out}")


@app.command()
def crop(
    lat: LatOpt,
    lon: LonOpt,
    start_year: Annotated[int, typer.Option("--from", help="First year")] = 2015,
    end_year: Annotated[int, typer.Option("--to", help="Last year")] = date.today().year,
) -> None:
    """Show the crop rotation history at a point."""
    query = PointQuery(lat=lat, lon=lon, start=date(start_year, 1, 1), end=date(end_year, 12, 31))
    with InvekosSource() as source:
        parcels = source.fetch(query)

    if not parcels:
        typer.echo("no INVEKOS parcel covers this point in the given years")
        raise typer.Exit(1)
    for parcel in parcels:
        organic = " [bio]" if parcel.organic else ""
        typer.echo(
            f"{parcel.year}  {parcel.snar_code:>4}  {parcel.crop_name}"
            f"  {parcel.area_ha:.2f} ha{organic}"
        )
    typer.secho("© Agrarmarkt Austria (AMA), CC BY 4.0", fg=typer.colors.BLUE)


@app.command()
def scenes(
    lat: LatOpt,
    lon: LonOpt,
    start: StartOpt,
    end: EndOpt,
    bands: Annotated[str, typer.Option("--bands", help="Comma-separated band ids")] = "B04,B08",
) -> None:
    """List Sentinel-2 scenes over a point with per-pixel usability."""
    from remote_sensing_crop_forecast.sources import Sentinel2Source

    query = _query(lat, lon, start, end)
    source = Sentinel2Source()
    observations = source.fetch(query, bands=bands.split(","))
    for observation in observations:
        scl = observation.scene_class.name if observation.scene_class else "?"
        ndvi = observation.indices.get("ndvi")
        ndvi_text = f"ndvi={ndvi:+.3f}" if ndvi is not None else "ndvi=--"
        typer.echo(
            f"{observation.datetime:%Y-%m-%d %H:%M}  {scl:<18} "
            f"tile_cloud={observation.scene_cloud_cover or 0:5.1f}%  {ndvi_text}"
        )
    usable = sum(1 for o in observations if o.is_usable)
    typer.echo(f"\n{len(observations)} scenes, {usable} cloud-free at this pixel")


@app.command()
def forecast(
    lat: LatOpt,
    lon: LonOpt,
    year: Annotated[int, typer.Option("--year", help="Growing season to forecast in")] = 2024,
    target: Annotated[str, typer.Option("--target", help="Variable to forecast")] = "lai",
    context: Annotated[int, typer.Option(help="Context length in grid steps")] = 24,
    horizon: Annotated[int, typer.Option(help="Forecast horizon in grid steps")] = 6,
    freq: Annotated[str, typer.Option(help="Grid cadence")] = "5D",
) -> None:
    """Forecast a growth curve forward with TiRex-2 and score it against the truth."""
    from remote_sensing_crop_forecast.forecast.baselines import LastValue
    from remote_sensing_crop_forecast.forecast.evaluate import collect_windows
    from remote_sensing_crop_forecast.forecast.features import FeatureSpec
    from remote_sensing_crop_forecast.forecast.metrics import MEDIAN_INDEX, evaluate_forecast
    from remote_sensing_crop_forecast.forecast.tirex import TiRexForecaster

    spec = FeatureSpec(targets=(target,), freq=freq, context_length=context, horizon=horizon)
    windows = collect_windows([(lat, lon)], [year], spec, stride=max(1, horizon))
    if not windows:
        typer.secho(
            "no scorable window — the season may be too cloudy, or the point may not "
            "be arable land",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(1)

    window = windows[len(windows) // 2]
    typer.echo(f"{spec.describe()}\ncrop: {window.crop_name or 'unknown'}")
    typer.echo(
        f"window starts {window.start_date()}, context {window.observed_fraction:.0%} observed\n"
    )

    quantiles = TiRexForecaster().predict(window)[0]
    truth = window.target_horizon[0]
    dates = window.timestamps[context:]

    typer.echo(f"{'date':<12} {'truth':>8} {'p50':>8} {'p10':>8} {'p90':>8}")
    for i, moment in enumerate(dates):
        actual = f"{truth[i]:8.3f}" if np.isfinite(truth[i]) else "   cloud"
        typer.echo(
            f"{moment:%Y-%m-%d} {actual} {quantiles[MEDIAN_INDEX][i]:8.3f} "
            f"{quantiles[0][i]:8.3f} {quantiles[8][i]:8.3f}"
        )

    scores = evaluate_forecast(truth, quantiles, window.target_context[0])
    baseline = LastValue().predict(window)[0]
    baseline_scores = evaluate_forecast(truth, baseline, window.target_context[0])

    typer.echo(
        f"\ntirex2      MAE {scores['mae']:.3f}  MASE {scores['mase']:.3f}  "
        f"CRPS {scores['crps']:.3f}  80% coverage {scores['coverage_80']:.0%}"
    )
    typer.echo(
        f"last_value  MAE {baseline_scores['mae']:.3f}  "
        f"MASE {baseline_scores['mase']:.3f}  CRPS {baseline_scores['crps']:.3f}"
    )


@app.command()
def season(
    lat: LatOpt,
    lon: LonOpt,
    on: Annotated[
        str, typer.Option("--date", help="Forecast date, YYYY-MM-DD; defaults to today")
    ] = "",
    target: Annotated[str, typer.Option("--target", help="lai, cire or ndvi")] = "lai",
    history_days: Annotated[
        int,
        typer.Option(
            help="How much of the field's past the forecast sees. Earlier seasons let "
            "the correction use how this field ran before; the backtest saw about six."
        ),
    ] = 1500,
) -> None:
    """Forecast the rest of the season at a point, in its crop's calendar.

    Reads the crop from INVEKOS, collects Sentinel-2 up to the forecast date and
    forecasts to the crop's season end with the shipped season model — the crop
    calendar anchored at the last clear scene, corrected by TiRex-2 and the field's
    earlier seasons. Where the season is already over, the observed values are
    printed next to the forecast, with the baselines' scores.
    """
    from datetime import timedelta

    import pandas as pd

    from remote_sensing_crop_forecast.forecast.baselines import AnchoredClimatology, LastValue
    from remote_sensing_crop_forecast.forecast.climatology import climatology_curve
    from remote_sensing_crop_forecast.forecast.correction import field_memory, window_covariates
    from remote_sensing_crop_forecast.forecast.crops import calendar_for
    from remote_sensing_crop_forecast.forecast.dataset import (
        frame_as_of,
        windows_at_origins,
    )
    from remote_sensing_crop_forecast.forecast.features import FeatureSpec
    from remote_sensing_crop_forecast.forecast.metrics import MEDIAN_INDEX, evaluate_forecast
    from remote_sensing_crop_forecast.forecast.season_model import (
        CropSeasonForecaster,
        CropSeasonModel,
    )

    origin = date.fromisoformat(on) if on else date.today()
    model = CropSeasonModel.load_default()
    if model is None:
        typer.secho("no season model shipped — run scripts/crop_backtest.py", fg="red", err=True)
        raise typer.Exit(1)

    history_start = origin - timedelta(days=history_days)
    year_query = PointQuery(
        lat=lat, lon=lon, start=date(history_start.year, 1, 1), end=date(origin.year + 1, 12, 31)
    )
    invekos = InvekosSource()
    found = invekos.fetch(year_query)
    declared = {p.year: p for p in found}

    # The parcel of the season the date lies in: this year's while its crop stands,
    # else the winter crop sown since, which is declared for next year.
    season_year, ended = None, ""
    for year in (origin.year, origin.year + 1):
        parcel = declared.get(year)
        calendar = None if parcel is None else calendar_for(parcel.snar_code)
        if calendar is None:
            continue
        end = calendar.season_ends(origin)
        if end.year == year and origin < end:
            season_year = year
            break
        if year == origin.year:
            ended = (
                f"the {calendar.label.lower()} season ended on {date(year, *calendar.horizon_end)}"
            )
    if season_year is None:
        current = declared.get(origin.year)
        if current is None:
            reason = f"no INVEKOS parcel at this point in {origin.year}"
            if not invekos.is_published(origin.year):
                reason = f"INVEKOS has not published the {origin.year} declaration yet"
        elif calendar_for(current.snar_code) is None:
            reason = f"{current.crop_name} (SNAR {current.snar_code}) has no crop calendar yet"
        else:
            reason = ended
            if not invekos.is_published(origin.year + 1):
                reason += (
                    f", and INVEKOS has not published the {origin.year + 1} declaration yet, "
                    "so a crop sown since is not known"
                )
        typer.secho(reason, fg="red", err=True)
        raise typer.Exit(1)
    parcel = declared[season_year]
    calendar = calendar_for(parcel.snar_code)
    profile = model.profile_for(parcel.snar_code)
    if calendar is None or profile is None:
        typer.secho(
            f"{parcel.crop_name} (SNAR {parcel.snar_code}) has no crop calendar yet",
            fg="red",
            err=True,
        )
        raise typer.Exit(1)
    end = calendar.season_ends(origin)
    # The field's earlier crops let the correction compare each earlier season with
    # its own crop's calendar.
    crop_history = {p.year: p.snar_code for p in found if p.snar_code and p.year <= season_year}

    query = PointQuery(
        lat=lat, lon=lon, start=origin - timedelta(days=history_days), end=min(end, date.today())
    )
    with PointCollector() as collector:
        # Weather and soil feed the correction (never TiRex-2), as in training.
        bundle = collector.collect(query, include_soil=True)
    groups = () if model.correction is None else model.correction.groups
    spec = FeatureSpec(
        targets=(target,),
        past_covariates=window_covariates(groups),
        future_covariates=(),
        freq="5D",
        context_length=history_days // 5,
        horizon=1,
        interpolate_targets=True,
        min_observed_fraction=0.0,
    )
    # Nothing from after the date reaches the context, the same rule as the API's.
    frame = frame_as_of(bundle, spec, on=origin, end=end)
    if frame.empty or target not in frame:
        typer.secho("no Sentinel-2 observation at this point", fg="red", err=True)
        raise typer.Exit(1)
    windows = windows_at_origins(
        frame,
        spec,
        # The horizon starts with the first step after the date, as the forecast map's.
        origins=[("origin", origin + timedelta(days=1))],
        horizon_end=end,
        latitude=lat,
        longitude=lon,
        crop_name=parcel.crop_name,
        snar_code=parcel.snar_code,
        require_scorable=False,
    )
    if not windows:
        typer.secho("could not build a forecast window here", fg="red", err=True)
        raise typer.Exit(1)
    window = dataclasses.replace(windows[0], crop_history=crop_history)

    try:
        import tirex2  # noqa: F401

        from remote_sensing_crop_forecast.forecast.tirex import TiRexForecaster

        residual: object | None = TiRexForecaster()
    except ImportError:
        residual = None
    forecaster = CropSeasonForecaster(model, residual)
    quantiles = forecaster.predict(window)[0]
    dates = pd.DatetimeIndex(window.timestamps[window.context_length :])
    usual = climatology_curve(profile.climatology, target, dates)
    truth = window.target_horizon[0]

    _, memory_seasons = field_memory(window, crop_history, model.climatologies(), target)
    method = (
        f"corrected by TiRex-2 and {memory_seasons} earlier season(s) of this field"
        if forecaster.corrects(window)
        else "anchored calendar alone"
    )
    typer.echo(
        f"{parcel.crop_name} (SNAR {parcel.snar_code}) -> {calendar.label} calendar, {method}"
    )
    observed = int(window.observed_context.sum())
    typer.echo(f"forecast from {origin} to {end}, {observed} clear scenes in the history\n")
    typer.echo(f"{'date':<12} {'p10':>7} {'p50':>7} {'p90':>7} {'usual':>7} {'truth':>7}")
    for i, moment in enumerate(dates):
        actual = f"{truth[i]:7.2f}" if np.isfinite(truth[i]) else "      ."
        typer.echo(
            f"{moment:%Y-%m-%d} {quantiles[0][i]:7.2f} {quantiles[MEDIAN_INDEX][i]:7.2f} "
            f"{quantiles[-1][i]:7.2f} {usual[i]:7.2f} {actual}"
        )
    if np.isfinite(truth).any():
        # Never a score alone: the anchored calendar is the reference a season
        # forecast has to beat, persistence the one everyone knows.
        references = {
            "season forecast": quantiles,
            "calendar, anchored": AnchoredClimatology(
                profile.climatology, profile.timescale_days
            ).predict(window)[0],
            "persistence": LastValue().predict(window)[0],
        }
        typer.echo("")
        for name, forecast in references.items():
            scores = evaluate_forecast(truth, forecast, window.target_context[0])
            coverage = (
                f"  80% coverage {scores['coverage_80']:.0%}" if name != "persistence" else ""
            )
            typer.echo(f"{name:<19} MAE {scores['mae']:.2f}  CRPS {scores['crps']:.2f}{coverage}")
    typer.echo("\n" + "\n".join(bundle.attributions()))


@app.command()
def sources() -> None:
    """Show the configured endpoints and probe each for reachability."""
    from remote_sensing_crop_forecast.config import settings

    rows = [
        ("sentinel-2 (STAC)", settings.stac_url, settings.s2_collection),
        ("weather AT", settings.geosphere_url, settings.geosphere_daily_resource),
        ("weather global", settings.open_meteo_archive_url, "ERA5"),
        ("soil global", settings.soilgrids_url, "SoilGrids v2.0"),
        ("soil AT", settings.ebod_tile_url, f"eBOD z{settings.ebod_zoom}"),
        ("crop AT", settings.invekos_url, "INVEKOS Schläge"),
    ]
    for label, url, detail in rows:
        typer.echo(f"{label:<20} {detail:<24} {url}")
    typer.echo(f"\ncache: {settings.cache_dir} (enabled={settings.cache_enabled})")


@app.command()
def indices() -> None:
    """List the vegetation indices this project computes."""
    from remote_sensing_crop_forecast.indices import INDEX_FUNCTIONS

    for name, fn in INDEX_FUNCTIONS.items():
        doc = (fn.__doc__ or "").strip().splitlines()[0]
        typer.echo(f"{name:<8} {doc}")


@app.command("collections")
def list_collections(
    contains: Annotated[str, typer.Option(help="Substring filter")] = "schlaege",
) -> None:
    """List the INVEKOS collections the service currently offers."""
    with InvekosSource() as source:
        ids = [c for c in source.available_collections() if contains in c]
    typer.echo(json.dumps(ids, indent=2))


if __name__ == "__main__":
    app()
