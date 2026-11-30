"""One module per external API.

A source module owns exactly one provider: its URL shape, its field names, and its
unit conventions. It returns `models.py` types with values already converted to SI,
so nothing above this package needs to know which provider the data came from.
"""

from remote_sensing_crop_forecast.sources.crop import InvekosSource
from remote_sensing_crop_forecast.sources.nuts import NutsRegion, NutsSource
from remote_sensing_crop_forecast.sources.sentinel1 import Sentinel1Source
from remote_sensing_crop_forecast.sources.sentinel2 import Sentinel2Source
from remote_sensing_crop_forecast.sources.soil import EbodSource, SoilGridsSource
from remote_sensing_crop_forecast.sources.weather import GeoSphereSource, OpenMeteoSource

__all__ = [
    "EbodSource",
    "GeoSphereSource",
    "InvekosSource",
    "NutsRegion",
    "NutsSource",
    "OpenMeteoSource",
    "Sentinel1Source",
    "Sentinel2Source",
    "SoilGridsSource",
]
