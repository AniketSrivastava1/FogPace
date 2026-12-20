"""Dataset & dashboard file intake (CSV, JSON, JSONL, Parquet)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Union

import pandas as pd

from .custom_source import extract_json_path
from .normalize import normalize_dataframe
from .schema import DEFAULT_TIMEZONE


def _read_raw_file(path: Path, records_path: Optional[str] = None) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in (".csv", ".tsv"):
        sep = "\t" if suffix == ".tsv" else ","
        return pd.read_csv(path, sep=sep)
    if suffix in (".jsonl", ".ndjson"):
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return pd.DataFrame(rows)
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if records_path:
            payload = extract_json_path(payload, records_path)
        elif isinstance(payload, dict):
            for candidate in ("results", "data", "records", "measurements", "hourly"):
                if candidate in payload:
                    payload = payload[candidate]
                    break
        if isinstance(payload, list):
            return pd.DataFrame(payload)
        if isinstance(payload, dict) and payload and all(isinstance(v, list) for v in payload.values()):
            return pd.DataFrame(payload)
        if isinstance(payload, dict):
            return pd.DataFrame([payload])
        raise ValueError(f"Unsupported JSON content in {path}")
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file extension {suffix!r}. Use CSV, TSV, JSON, JSONL, or Parquet.")


def ingest_file(
    input_path: Union[str, Path],
    *,
    city: str = "",
    station_id: Optional[str] = None,
    source: str = "dashboard_export",
    provenance: str = "live",
    assume_tz: str = "UTC",
    target_tz: str = DEFAULT_TIMEZONE,
    resample_hourly: bool = True,
    records_path: Optional[str] = None,
    field_map: Optional[Dict[str, str]] = None,
    lat: Optional[float] = None,
    lng: Optional[float] = None,
) -> pd.DataFrame:
    """Read a downloaded dashboard/dataset export and normalize to canonical hourly format.

    Handles both:
    - Long format (e.g., OpenAQ Explorer CSV & S3 archive): `datetime`, `parameter`, `value`.
    - Wide format (e.g., custom dashboard exports / Open-Meteo CSVs): one column per variable.
    """
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    raw = _read_raw_file(path, records_path=records_path)
    return normalize_dataframe(
        raw,
        city=city,
        station_id=station_id,
        source=source,
        provenance=provenance,
        assume_tz=assume_tz,
        target_tz=target_tz,
        resample_hourly=resample_hourly,
        field_map=field_map,
        lat=lat,
        lng=lng,
    )
