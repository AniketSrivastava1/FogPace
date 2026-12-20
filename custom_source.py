"""Generic adapter for a custom / private `openeq.ai` REST API endpoint.

If you have access to a custom dataset API under `openeq.ai` (or any other REST
service), configure it via environment variables (`OPENEQ_API_BASE_URL`,
`OPENEQ_API_KEY`, `OPENEQ_AUTH_HEADER`, `OPENEQ_RECORDS_PATH`) or pass flags
to `python -m data_intake ingest-custom`.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

from .normalize import normalize_dataframe
from .schema import DEFAULT_TIMEZONE


def extract_json_path(payload: Any, path: Optional[str]) -> Any:
    """Walk a dotted JSON path such as `data.hourly` or `results`."""
    if not path:
        return payload
    cur = payload
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            raise KeyError(f"JSON path {path!r} not found (missing segment {part!r})")
    return cur


def _payload_to_frame(payload: Any, records_path: Optional[str]) -> pd.DataFrame:
    node = extract_json_path(payload, records_path) if records_path else payload
    if isinstance(node, list):
        return pd.DataFrame(node)
    if isinstance(node, dict):
        # Support columnar dicts like Open-Meteo's {"time": [...], "temp": [...]}
        if node and all(isinstance(v, list) for v in node.values()):
            return pd.DataFrame(node)
        return pd.DataFrame([node])
    raise ValueError(f"Unsupported JSON payload type at path {records_path!r}: {type(node).__name__}")


def fetch_custom_api(
    url: Optional[str] = None,
    *,
    params: Optional[Dict[str, Any]] = None,
    api_key: Optional[str] = None,
    auth_header: Optional[str] = None,
    auth_scheme: str = "",
    records_path: Optional[str] = None,
    field_map: Optional[Dict[str, str]] = None,
    city: str = "",
    station_id: Optional[str] = None,
    lat: Optional[float] = None,
    lng: Optional[float] = None,
    source: str = "openeq_custom_api",
    provenance: str = "live",
    assume_tz: str = "UTC",
    target_tz: str = DEFAULT_TIMEZONE,
    session: Optional[requests.Session] = None,
    timeout: int = 30,
) -> pd.DataFrame:
    """Fetch records from a configurable REST API and normalize to the canonical schema."""
    target_url = url or os.getenv("OPENEQ_API_BASE_URL", "")
    if not target_url:
        raise ValueError(
            "No custom API URL provided. Pass --url or set OPENEQ_API_BASE_URL."
        )
    key = api_key if api_key is not None else os.getenv("OPENEQ_API_KEY", "")
    header_name = auth_header or os.getenv("OPENEQ_AUTH_HEADER", "X-API-Key")
    path = records_path if records_path is not None else os.getenv("OPENEQ_RECORDS_PATH", "")

    headers: Dict[str, str] = {"Accept": "application/json"}
    if key:
        headers[header_name] = f"{auth_scheme} {key}".strip()

    client = session or requests.Session()
    own = session is None
    try:
        resp = client.get(target_url, headers=headers, params=params or {}, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
    finally:
        if own:
            client.close()

    # Auto-detect common list envelope keys when no explicit records_path is given
    if not path and isinstance(payload, dict):
        for candidate in ("results", "data", "records", "measurements", "hourly"):
            if candidate in payload:
                path = candidate
                break

    raw_df = _payload_to_frame(payload, path or None)
    return normalize_dataframe(
        raw_df,
        city=city,
        station_id=station_id,
        source=source,
        provenance=provenance,
        assume_tz=assume_tz,
        target_tz=target_tz,
        field_map=field_map,
        lat=lat,
        lng=lng,
    )
