"""OpenAQ API v3 client (https://api.openaq.org/v3).

Note: `openeq.ai` has no verified weather or air-quality API. This client targets
OpenAQ v3 (`openaq.org`), the standard open air-quality platform covering PM2.5,
PM10, NO2, O3, SO2, CO and, on select stations, temperature / relative humidity.

API v3 rules followed here:
- All requests authenticate with the `X-API-Key` header (`OPENAQ_API_KEY`).
- Point queries use `coordinates=latitude,longitude` (4 decimal places) with
  `radius` in meters (capped at 25,000 m by OpenAQ v3).
- Hourly readings come from `/v3/sensors/{sensors_id}/hours` (exclusive
  time-ending UTC timestamps, e.g., `03:00` covers `02:00-02:59`).
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
import requests

from .normalize import normalize_dataframe
from .schema import DEFAULT_TIMEZONE, OPENAQ_PARAMETER_IDS, resolve_column_name

OPENAQ_BASE_URL = "https://api.openaq.org/v3"
MAX_RADIUS_M = 25_000


class OpenAQConfigError(RuntimeError):
    """Raised when `OPENAQ_API_KEY` is missing."""


class OpenAQClient:
    """Thin REST client around OpenAQ API v3 with session injection for testing."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = OPENAQ_BASE_URL,
        timeout: int = 30,
        session: Optional[requests.Session] = None,
    ) -> None:
        key = api_key if api_key is not None else os.getenv("OPENAQ_API_KEY", "")
        if not key:
            raise OpenAQConfigError(
                "OPENAQ_API_KEY is not set. Register for a free key at "
                "https://explore.openaq.org/register and export OPENAQ_API_KEY."
            )
        self.api_key = key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = session or requests.Session()
        self._own_session = session is None

    def close(self) -> None:
        if self._own_session:
            self.session.close()

    def __enter__(self) -> "OpenAQClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _get(self, path: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        url = f"{self.base_url}/{path.lstrip('/')}"
        resp = self.session.get(
            url,
            headers={"X-API-Key": self.api_key, "Accept": "application/json"},
            params=params or {},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def find_locations(
        self,
        lat: float,
        lng: float,
        radius_m: int = 15_000,
        parameters: Optional[Sequence[str]] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Find OpenAQ v3 monitoring locations near `(lat, lng)`."""
        radius = max(1, min(int(radius_m), MAX_RADIUS_M))
        params: Dict[str, Any] = {
            # OpenAQ v3 `coordinates` query parameter is latitude,longitude (4 decimals max).
            "coordinates": f"{round(float(lat), 4)},{round(float(lng), 4)}",
            "radius": radius,
            "limit": int(limit),
        }
        if parameters:
            ids = [str(OPENAQ_PARAMETER_IDS[p]) for p in parameters if p in OPENAQ_PARAMETER_IDS]
            if ids:
                params["parameters_id"] = ",".join(ids)
        return self._get("locations", params=params).get("results", [])

    def get_location_sensors(self, location_id: int) -> List[Dict[str, Any]]:
        return self._get(f"locations/{int(location_id)}/sensors").get("results", [])

    def get_location_latest(self, location_id: int) -> List[Dict[str, Any]]:
        return self._get(f"locations/{int(location_id)}/latest").get("results", [])

    def get_sensor_hours(
        self,
        sensor_id: int,
        datetime_from: str,
        datetime_to: str,
        limit: int = 1000,
        max_pages: int = 20,
    ) -> List[Dict[str, Any]]:
        """Fetch paginated hourly sensor aggregations between ISO-8601 UTC bounds."""
        rows: List[Dict[str, Any]] = []
        for page in range(1, max_pages + 1):
            payload = self._get(
                f"sensors/{int(sensor_id)}/hours",
                params={
                    "datetime_from": _to_utc_iso(datetime_from),
                    "datetime_to": _to_utc_iso(datetime_to),
                    "limit": int(limit),
                    "page": page,
                },
            )
            results = payload.get("results", [])
            if not results:
                break
            rows.extend(results)
            if len(results) < limit:
                break
        return rows

    def fetch_hourly_for_coords(
        self,
        lat: float,
        lng: float,
        start: str,
        end: str,
        *,
        city: str = "",
        station_id: Optional[str] = None,
        radius_m: int = 15_000,
        parameters: Optional[Sequence[str]] = None,
        max_locations: int = 3,
        target_tz: str = DEFAULT_TIMEZONE,
    ) -> pd.DataFrame:
        """Fetch and normalize hourly OpenAQ v3 observations near `(lat, lng)`."""
        wanted = set(parameters or OPENAQ_PARAMETER_IDS.keys())
        locations = self.find_locations(
            lat=lat,
            lng=lng,
            radius_m=radius_m,
            parameters=sorted(wanted),
            limit=max_locations,
        )
        records: List[Dict[str, Any]] = []
        chosen_station = station_id
        for loc in locations:
            loc_id = loc.get("id")
            if loc_id is None:
                continue
            if chosen_station is None:
                chosen_station = f"openaq_{loc_id}"
            sensors = self.get_location_sensors(int(loc_id))
            for sensor in sensors:
                param_obj = sensor.get("parameter") or {}
                raw_name = param_obj.get("name") or sensor.get("name") or ""
                canon = resolve_column_name(str(raw_name))
                if canon not in wanted:
                    continue
                sensor_id = sensor.get("id")
                if sensor_id is None:
                    continue
                hourly = self.get_sensor_hours(int(sensor_id), start, end)
                for item in hourly:
                    period = item.get("period") or {}
                    dt_utc = (period.get("datetimeTo") or {}).get("utc") or (
                        period.get("datetimeFrom") or {}
                    ).get("utc")
                    if not dt_utc or item.get("value") is None:
                        continue
                    records.append(
                        {
                            "datetime_utc": dt_utc,
                            "parameter": canon,
                            "value": item["value"],
                            "station_id": f"openaq_{loc_id}",
                        }
                    )
        if not records:
            return normalize_dataframe(
                pd.DataFrame(),
                city=city,
                station_id=chosen_station,
                source="openaq_v3",
                provenance="live",
                target_tz=target_tz,
                lat=lat,
                lng=lng,
            )
        return normalize_dataframe(
            pd.DataFrame(records),
            city=city,
            station_id=chosen_station,
            source="openaq_v3",
            provenance="live",
            assume_tz="UTC",
            target_tz=target_tz,
            lat=lat,
            lng=lng,
        )


def _to_utc_iso(value: str) -> str:
    """Convert YYYY-MM-DD or ISO string into an explicit UTC ISO-8601 timestamp."""
    s = value.strip()
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        return f"{s}T00:00:00Z"
    if s.endswith("Z") or "+" in s[10:] or "-" in s[10:]:
        return s
    return f"{s}Z"
