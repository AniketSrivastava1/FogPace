"""Canonical schema, aliases, and physical bounds for FogPace weather & AQ intake."""
from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Tuple

DEFAULT_TIMEZONE = os.getenv("FOGPACE_TZ", "Asia/Kolkata")

# Exact variable order expected by india_weather_ml_pipeline/weather_pipeline.py
WEATHER_ML_VARS: List[str] = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "pressure_msl",
    "cloud_cover",
]

# Extra weather variable required by FogPace IMD fog band classification (meters)
FOGPACE_EXTRA_WEATHER_VARS: List[str] = ["visibility"]

WEATHER_VARS: List[str] = WEATHER_ML_VARS + FOGPACE_EXTRA_WEATHER_VARS

# Air-quality variables (OpenAQ / Open-Meteo Air Quality); pm25 feeds FogPace hazard()
AQ_VARS: List[str] = ["pm25", "pm10", "no2", "o3", "so2", "co"]

ALL_CANONICAL_VARS: List[str] = WEATHER_VARS + AQ_VARS

META_COLUMNS: List[str] = [
    "time",
    "city",
    "station_id",
    "lat",
    "lng",
    "provenance",
    "data_sources",
]

CANONICAL_COLUMNS: List[str] = ["time"] + ALL_CANONICAL_VARS + [
    c for c in META_COLUMNS if c != "time"
]

# FogPace provenance vocabulary (core/fogpace_core/constants.py)
VALID_PROVENANCE = ("live", "estimate", "simulated")

# Conservative physical bounds used to flag corrupt sensor readings -> NaN.
PHYSICAL_BOUNDS: Dict[str, Tuple[Optional[float], Optional[float]]] = {
    "temperature_2m": (-50.0, 60.0),          # °C
    "relative_humidity_2m": (0.0, 100.0),     # %
    "precipitation": (0.0, 500.0),            # mm/h
    "wind_speed_10m": (0.0, 300.0),           # km/h
    "pressure_msl": (850.0, 1100.0),          # hPa
    "cloud_cover": (0.0, 100.0),              # %
    "visibility": (0.0, 100_000.0),           # m
    "pm25": (0.0, 5_000.0),                   # µg/m³
    "pm10": (0.0, 10_000.0),                  # µg/m³
    "no2": (0.0, 5_000.0),                    # µg/m³ or converted from ppm
    "o3": (0.0, 5_000.0),
    "so2": (0.0, 5_000.0),
    "co": (0.0, 100_000.0),
}

# Mapping Open-Meteo Air Quality hourly parameter names -> canonical AQ names
OPEN_METEO_AQ_MAP: Dict[str, str] = {
    "pm2_5": "pm25",
    "pm10": "pm10",
    "nitrogen_dioxide": "no2",
    "ozone": "o3",
    "sulphur_dioxide": "so2",
    "carbon_monoxide": "co",
}

# OpenAQ v3 common parameter IDs (https://docs.openaq.org/resources/parameters)
OPENAQ_PARAMETER_IDS: Dict[str, int] = {
    "pm10": 1,
    "pm25": 2,
    "o3": 3,
    "so2": 4,
    "no2": 5,
    "co": 7,
    "relative_humidity_2m": 98,
    "temperature_2m": 100,
}

# Aliases normalized via _slug() (lowercase alphanumeric only)
_RAW_ALIASES: Dict[str, List[str]] = {
    "time": [
        "time",
        "timestamp",
        "datetime",
        "datetime_utc",
        "datetime_local",
        "date_utc",
        "date_local",
        "observed_at",
        "recorded_at",
        "ts",
        "date",
    ],
    "temperature_2m": [
        "temperature_2m",
        "temperature",
        "temp",
        "temp_c",
        "air_temperature",
        "t2m",
    ],
    "relative_humidity_2m": [
        "relative_humidity_2m",
        "relative_humidity",
        "relativehumidity",
        "rh",
        "humidity",
        "humidity_pct",
    ],
    "precipitation": [
        "precipitation",
        "precip",
        "rain",
        "rainfall",
        "precipitation_mm",
        "rain_mm",
    ],
    "wind_speed_10m": [
        "wind_speed_10m",
        "wind_speed",
        "windspeed",
        "wind_kmh",
        "wind",
    ],
    "pressure_msl": [
        "pressure_msl",
        "pressure",
        "msl_pressure",
        "sea_level_pressure",
        "pressure_hpa",
        "mslp",
    ],
    "cloud_cover": [
        "cloud_cover",
        "cloudcover",
        "clouds",
        "cloud_pct",
    ],
    "visibility": [
        "visibility",
        "vis_m",
        "visibility_m",
        "vis",
    ],
    "pm25": [
        "pm25",
        "pm2_5",
        "pm2.5",
        "pm_2_5",
        "pm25_ugm3",
    ],
    "pm10": [
        "pm10",
        "pm_10",
        "pm10_ugm3",
    ],
    "no2": ["no2", "nitrogen_dioxide"],
    "o3": ["o3", "ozone"],
    "so2": ["so2", "sulphur_dioxide", "sulfur_dioxide"],
    "co": ["co", "carbon_monoxide"],
    "city": ["city", "city_name", "location_city"],
    "station_id": ["station_id", "location_id", "location", "station", "sensor_id"],
    "lat": ["lat", "latitude", "coordinates_latitude"],
    "lng": ["lng", "lon", "long", "longitude", "coordinates_longitude"],
}


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.strip().lower())


ALIAS_TO_CANONICAL: Dict[str, str] = {
    _slug(alias): canonical
    for canonical, aliases in _RAW_ALIASES.items()
    for alias in aliases
}

# Long-format OpenAQ / dashboard export column names
LONG_PARAM_ALIASES = {"parameter", "parametername", "metric", "variable", "pollutant"}
LONG_VALUE_ALIASES = {"value", "measurement", "val", "reading"}


def resolve_column_name(col: str, extra_map: Optional[Dict[str, str]] = None) -> Optional[str]:
    """Map a raw column or parameter name to its canonical FogPace name."""
    if extra_map:
        if col in extra_map:
            return extra_map[col]
        lower_map = {_slug(k): v for k, v in extra_map.items()}
        hit = lower_map.get(_slug(col))
        if hit:
            return hit
    return ALIAS_TO_CANONICAL.get(_slug(col))
