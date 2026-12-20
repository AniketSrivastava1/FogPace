"""Open-Meteo weather & air-quality intake client (no API key required).

Follows both:
- `india_weather_ml_pipeline/weather_pipeline.py` (Archive API hourly ML vars)
- `FogPace/backend/app/station_fetcher.py` (Forecast visibility/RH + Air Quality PM2.5)

Important API detail:
Open-Meteo's Historical Archive API (`/v1/archive`) does NOT expose hourly
`visibility`. For visibility history use the Historical Forecast API
(`historical-forecast-api.open-meteo.com/v1/forecast`), and for live/recent
visibility use the Forecast API (`api.open-meteo.com/v1/forecast`).
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
import requests

from .normalize import merge_weather_and_aq, normalize_dataframe
from .schema import (
    DEFAULT_TIMEZONE,
    OPEN_METEO_AQ_MAP,
    WEATHER_ML_VARS,
    WEATHER_VARS,
)

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HIST_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"


def default_archive_end_date(lag_days: int = 6) -> str:
    return (date.today() - timedelta(days=lag_days)).isoformat()


def _hourly_payload_to_frame(payload: Dict[str, Any], rename_map: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    hourly = payload.get("hourly")
    if not hourly or "time" not in hourly:
        return pd.DataFrame()
    df = pd.DataFrame(hourly)
    if rename_map:
        df = df.rename(columns=rename_map)
    return df


def fetch_historical_weather(
    lat: float,
    lng: float,
    start: str = "2022-01-01",
    end: Optional[str] = None,
    *,
    city: str = "",
    station_id: Optional[str] = None,
    timezone: str = DEFAULT_TIMEZONE,
    variables: Optional[Sequence[str]] = None,
    include_visibility_via_hist_forecast: bool = False,
    session: Optional[requests.Session] = None,
    timeout: int = 90,
) -> pd.DataFrame:
    """Fetch hourly historical weather from Open-Meteo Archive API.

    When `include_visibility_via_hist_forecast=True`, merges `visibility` (m)
    from Open-Meteo's Historical Forecast API onto the archive frame.
    """
    end_date = end or default_archive_end_date()
    # Never request `visibility` from /v1/archive (unsupported on ERA5 reanalysis).
    req_vars = [v for v in (variables or WEATHER_ML_VARS) if v != "visibility"]
    client = session or requests.Session()
    own = session is None
    try:
        resp = client.get(
            ARCHIVE_URL,
            params={
                "latitude": lat,
                "longitude": lng,
                "start_date": start,
                "end_date": end_date,
                "hourly": ",".join(req_vars),
                "timezone": timezone,
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        raw = _hourly_payload_to_frame(resp.json())
        weather = normalize_dataframe(
            raw,
            city=city,
            station_id=station_id,
            source="open_meteo_archive",
            provenance="estimate",
            assume_tz=timezone,
            target_tz=timezone,
            lat=lat,
            lng=lng,
        )
        if include_visibility_via_hist_forecast:
            vis = fetch_historical_forecast_visibility(
                lat=lat,
                lng=lng,
                start=start,
                end=end_date,
                city=city,
                station_id=station_id,
                timezone=timezone,
                session=client,
                timeout=timeout,
            )
            weather = merge_weather_and_aq(weather, vis, prefer_weather_met=True)
        return weather
    finally:
        if own:
            client.close()


def fetch_historical_forecast_visibility(
    lat: float,
    lng: float,
    start: str,
    end: str,
    *,
    city: str = "",
    station_id: Optional[str] = None,
    timezone: str = DEFAULT_TIMEZONE,
    session: Optional[requests.Session] = None,
    timeout: int = 90,
) -> pd.DataFrame:
    """Fetch hourly model `visibility` (m) from Open-Meteo Historical Forecast API."""
    client = session or requests.Session()
    own = session is None
    try:
        resp = client.get(
            HIST_FORECAST_URL,
            params={
                "latitude": lat,
                "longitude": lng,
                "start_date": start,
                "end_date": end,
                "hourly": "visibility",
                "timezone": timezone,
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        raw = _hourly_payload_to_frame(resp.json())
        return normalize_dataframe(
            raw,
            city=city,
            station_id=station_id,
            source="open_meteo_hist_forecast",
            provenance="estimate",
            assume_tz=timezone,
            target_tz=timezone,
            lat=lat,
            lng=lng,
        )
    finally:
        if own:
            client.close()


def fetch_forecast_weather(
    lat: float,
    lng: float,
    *,
    city: str = "",
    station_id: Optional[str] = None,
    past_days: int = 2,
    forecast_days: int = 3,
    timezone: str = DEFAULT_TIMEZONE,
    variables: Optional[Sequence[str]] = None,
    session: Optional[requests.Session] = None,
    timeout: int = 30,
) -> pd.DataFrame:
    """Fetch recent + forecast hourly weather including `visibility` (m)."""
    req_vars = list(variables or WEATHER_VARS)
    client = session or requests.Session()
    own = session is None
    try:
        resp = client.get(
            FORECAST_URL,
            params={
                "latitude": lat,
                "longitude": lng,
                "hourly": ",".join(req_vars),
                "past_days": int(past_days),
                "forecast_days": int(forecast_days),
                "timezone": timezone,
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        raw = _hourly_payload_to_frame(resp.json())
        return normalize_dataframe(
            raw,
            city=city,
            station_id=station_id,
            source="open_meteo_forecast",
            provenance="live",
            assume_tz=timezone,
            target_tz=timezone,
            lat=lat,
            lng=lng,
        )
    finally:
        if own:
            client.close()


def fetch_air_quality(
    lat: float,
    lng: float,
    start: Optional[str] = None,
    end: Optional[str] = None,
    *,
    city: str = "",
    station_id: Optional[str] = None,
    timezone: str = DEFAULT_TIMEZONE,
    past_days: int = 2,
    forecast_days: int = 3,
    session: Optional[requests.Session] = None,
    timeout: int = 30,
) -> pd.DataFrame:
    """Fetch hourly modelled air-quality data (PM2.5, PM10, NO2, O3, SO2, CO)."""
    params: Dict[str, Any] = {
        "latitude": lat,
        "longitude": lng,
        "hourly": ",".join(OPEN_METEO_AQ_MAP.keys()),
        "timezone": timezone,
    }
    if start and end:
        params["start_date"] = start
        params["end_date"] = end
    else:
        params["past_days"] = int(past_days)
        params["forecast_days"] = int(forecast_days)
    client = session or requests.Session()
    own = session is None
    try:
        resp = client.get(AIR_QUALITY_URL, params=params, timeout=timeout)
        resp.raise_for_status()
        raw = _hourly_payload_to_frame(resp.json(), rename_map=OPEN_METEO_AQ_MAP)
        return normalize_dataframe(
            raw,
            city=city,
            station_id=station_id,
            source="open_meteo_air_quality",
            provenance="estimate",
            assume_tz=timezone,
            target_tz=timezone,
            lat=lat,
            lng=lng,
        )
    finally:
        if own:
            client.close()


def fetch_current_station_obs(
    stations: Sequence[Dict[str, Any]],
    *,
    session: Optional[requests.Session] = None,
    timeout: int = 12,
    ts: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Fetch current `{station_id, ts, vis_m, rh, pm25}` rows matching FogPace's `station_obs` table."""
    import time

    now_ts = ts if ts is not None else time.time()
    client = session or requests.Session()
    own = session is None
    rows: List[Dict[str, Any]] = []
    try:
        for st in stations:
            try:
                w = client.get(
                    FORECAST_URL,
                    params={
                        "latitude": st["lat"],
                        "longitude": st["lng"],
                        "current": "visibility,relative_humidity_2m",
                    },
                    timeout=timeout,
                )
                w.raise_for_status()
                cur_w = w.json().get("current", {})

                a = client.get(
                    AIR_QUALITY_URL,
                    params={
                        "latitude": st["lat"],
                        "longitude": st["lng"],
                        "current": "pm2_5",
                    },
                    timeout=timeout,
                )
                a.raise_for_status()
                cur_a = a.json().get("current", {})

                vis_m = cur_w.get("visibility")
                if vis_m is None:
                    continue
                rows.append(
                    {
                        "station_id": st["station_id"],
                        "ts": round(now_ts, 3),
                        "vis_m": vis_m,
                        "rh": cur_w.get("relative_humidity_2m"),
                        "pm25": cur_a.get("pm2_5"),
                    }
                )
            except Exception:
                # One station down must not stop the rest (matches station_fetcher.py).
                continue
        return rows
    finally:
        if own:
            client.close()
