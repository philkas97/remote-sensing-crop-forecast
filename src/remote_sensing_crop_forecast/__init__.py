"""Point-based remote sensing, weather, soil and crop data collection for Austria."""

from remote_sensing_crop_forecast.models import (
    CropParcel,
    Observation,
    PointBundle,
    PointQuery,
    SoilProfile,
    WeatherSeries,
)

__all__ = [
    "CropParcel",
    "Observation",
    "PointBundle",
    "PointQuery",
    "SoilProfile",
    "WeatherSeries",
    "__version__",
]

__version__ = "0.1.0"
