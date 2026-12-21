"""Runtime configuration.

Every endpoint lives here rather than inline in a source module, so that swapping a
provider (e.g. Earth Search -> Copernicus Data Space) is a config change plus one new
source, not a hunt through string literals.

Override any field via environment variable with the `RSCF_` prefix, e.g.
`RSCF_CACHE_DIR=/tmp/rscf-cache` or `RSCF_HTTP_TIMEOUT=120`.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RSCF_", env_file=".env", extra="ignore")

    # --- Caching -----------------------------------------------------------------
    cache_dir: Path = Field(default=Path("data/cache"))
    cache_enabled: bool = True
    cache_ttl_days: int = Field(
        default=30,
        description="Entries older than this are refetched. Historical archives are "
        "immutable, but recent dates get revised, so we do not cache forever.",
    )
    cache_settle_days: int = Field(
        default=7,
        description="A result over a date range is settled once the range ended this "
        "many days before it was fetched: scenes are ingested and weather revised "
        "for a few days after the fact (`JsonCache.get_range`).",
    )
    cache_open_range_hours: float = Field(
        default=6.0,
        description="How long a result over a range that was still open when fetched "
        "is reused: a repeat request stays fast, the next day's data still arrives.",
    )

    # --- Weekly precompute (scripts/precompute_outlooks.py) ---------------------
    known_fields_file: Path = Field(
        default=Path("config/known_fields.json"),
        description="The fields the weekly precompute computes the field outlook for.",
    )
    outlook_file: Path = Field(
        default=Path("data/outlooks/field_outlooks.json"),
        description="Where the precompute writes the outlooks and the API reads them; "
        "a missing file means every forecast is computed live.",
    )

    # --- Field outlook -----------------------------------------------------------
    departure_alert: bool = Field(
        default=False,
        description="Serve the departure alert with season forecasts of LAI. Off in v3: "
        "of the fields it flagged on the test seasons 17 % ended in the lowest tenth of "
        "their crop, against 15 % of fields picked at random (ADR-0016). Rerun the "
        "weekly precompute after switching it on.",
    )

    # --- HTTP --------------------------------------------------------------------
    http_timeout: float = 60.0
    http_retries: int = 4
    user_agent: str = "remote-sensing-crop-forecast/0.1 (+https://github.com/philkas97/remote-sensing-crop-forecast)"

    # --- Sentinel-2 / STAC -------------------------------------------------------
    stac_url: str = "https://earth-search.aws.element84.com/v1"
    s2_collection: str = Field(
        default="sentinel-2-c1-l2a",
        description="Collection-1 L2A: uniformly reprocessed, hence radiometrically "
        "consistent across years. Do not switch to 'sentinel-2-l2a' for time series.",
    )
    s2_fill_collection: str | None = Field(
        default=None,
        description="A second collection searched only for `s2_fill_years`, the years "
        "the main one lacks (Collection 1 has no 2022). Off by default: "
        "'sentinel-2-l2a' carries 2022, with the offset per item "
        "(`earthsearch:boa_offset_applied`). Check it against Collection 1 on the "
        "overlap years before training on it (`scripts/check_harmonization.py`).",
    )
    s2_fill_years: tuple[int, ...] = (2022,)
    s2_max_scene_cloud_cover: float = Field(
        default=90.0,
        description="Tile-level prefilter only. A point can be clear under a 90%% "
        "cloudy tile, so this is deliberately permissive; SCL decides per pixel.",
    )
    # Earth Search asset name -> Sentinel-2 band. Asset names verified against the
    # live catalogue; they are NOT the raw band ids.
    s2_assets: dict[str, str] = Field(
        default_factory=lambda: {
            "coastal": "B01",
            "blue": "B02",
            "green": "B03",
            "red": "B04",
            "rededge1": "B05",
            "rededge2": "B06",
            "rededge3": "B07",
            "nir": "B08",
            "nir08": "B8A",
            "nir09": "B09",
            "swir16": "B11",
            "swir22": "B12",
        }
    )
    s2_band_workers: int = Field(
        default=4,
        description="Concurrent COG reads per scene. Each open costs 2-3 HTTP range "
        "requests, so serial band reads dominate wall-clock time.",
    )
    s2_scene_workers: int = Field(
        default=2,
        description="Concurrent scenes. Total connections are the product of this "
        "and s2_band_workers. Pushing that product past ~10 triggered S3 throttling "
        "and GDAL retry storms in testing, which cost far more than it saved.",
    )
    s2_read_timeout_s: int = Field(
        default=30,
        description="Total time one COG read may take (GDAL_HTTP_TIMEOUT). Enough for a "
        "point read; a whole-field read pulls whole 1024 x 1024 tiles (~1.45 MB), which "
        "at the ~12 kB/s us-west-2 delivered to Austria take two minutes, so "
        "`build_pixels.py` raises it. Stalled connections are caught separately "
        "(GDAL_HTTP_LOW_SPEED_*).",
    )
    s2_scale: float = 10000.0
    s2_offset: float = Field(
        default=-1000.0,
        description="Processing-baseline 04.00+ radiometric offset, in DN.",
    )

    # --- Weather -----------------------------------------------------------------
    geosphere_url: str = "https://dataset.api.hub.geosphere.at/v1"
    geosphere_daily_resource: str = "spartacus-v3-1d-1km"
    geosphere_hourly_resource: str = "inca-v1-1h-1km"
    #: AROME. `nwp-v1-1h-2500m` has had no issuance since 2026-11-04 and answers HTTP 200
    #: without hours; v2 names and accumulates its parameters differently
    #: (docs/research/data-sources.md 2.1).
    geosphere_forecast_resource: str = "nwp-v2-1h-1km"
    #: Daily global radiation at 100 m. Verified live 2026-09-05: `DIF` + `DIR_hori`
    #: in kWh m-2, 2012-06-11 to present. This is what replaced Open-Meteo's
    #: `shortwave_radiation_sum` — four times finer and without a daily quota, which
    #: was the wall a 10 000-point collection ran into. SPARTACUS cannot substitute:
    #: its `SA` is sunshine *duration* in seconds, not irradiance.
    geosphere_radiation_resource: str = "apolis-v2-1d-100m"
    open_meteo_archive_url: str = "https://archive-api.open-meteo.com/v1/archive"
    open_meteo_forecast_url: str = "https://api.open-meteo.com/v1/forecast"
    #: EC46 (46 days, 51 members) and SEAS5, open data since 2025-10. Verified live
    #: 2026-12-02; see sources/subseasonal.py for the control-run trap.
    open_meteo_seasonal_url: str = "https://seasonal-api.open-meteo.com/v1/seasonal"
    #: ECMWF Data Store (S2S archive), ADR-0009: evaluation only, behind a free account.
    #: The key comes from RSCF_ECDS_KEY or ~/.ecdsapirc — never ~/.cdsapirc, which
    #: belongs to the Copernicus CDS.
    ecds_url: str = "https://ecds.ecmwf.int/api"
    ecds_key: str | None = None
    ecds_rc_file: Path = Field(default=Path.home() / ".ecdsapirc")
    s2s_dir: Path = Field(default=Path("data/s2s"))

    # --- Soil --------------------------------------------------------------------
    soilgrids_url: str = "https://rest.isric.org/soilgrids/v2.0/properties/query"
    ebod_tile_url: str = "https://bodenkarte.at/data/bodenkarte-tiles/{z}/{x}/{y}.pbf"
    ebod_zoom: int = Field(default=15, description="Max zoom of the eBOD tile set.")

    # --- Regional yield statistics (Eurostat) ------------------------------------
    eurostat_yield_url: str = (
        "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/apro_cpshr"
    )

    # --- Administrative regions (Eurostat GISCO NUTS) ----------------------------
    nuts_geojson_url: str = (
        "https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/"
        "NUTS_RG_{resolution}_{year}_4326_LEVL_{level}.geojson"
    )
    nuts_year: int = Field(
        default=2024, description="NUTS classification vintage published by GISCO."
    )
    nuts_resolution: str = Field(
        default="01M",
        description="Generalisation level. 01M is ~30 MB for all of Europe but keeps "
        "borders accurate to ~100 m, which matters because we label points that sit "
        "a few hundred metres from a boundary.",
    )

    # --- Crop (AMA INVEKOS via LFRZ OGC API Features) ----------------------------
    invekos_url: str = "https://gis.lfrz.gv.at/api/geodata/i009501/ogc/features/v1"
    invekos_collection_template: str = "i009501:invekos_schlaege_{key}_polygon"


settings = Settings()
