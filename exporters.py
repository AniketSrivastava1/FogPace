"""Exporters bridging normalized intake data to FogPace and the weather ML pipeline."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .schema import (
    ALL_CANONICAL_VARS,
    AQ_VARS,
    DEFAULT_TIMEZONE,
    WEATHER_ML_VARS,
)

# IMD fog threshold (matches core/fogpace_core/constants.py BAND_UPPER_M shallow=1000 m)
IMD_FOG_VISIBILITY_M = 1000.0
IMD_FOG_RH_MIN = 75.0


def export_weather_ml_csv(
    df: pd.DataFrame,
    output_dir: Union[str, Path],
    city: str,
    *,
    include_extra_vars: bool = True,
) -> Path:
    """Write `<city>_hourly.csv` compatible with `india_weather_ml_pipeline/weather_pipeline.py`.

    `weather_pipeline.py` reads `df[["time"] + VARS]`, so adding extra columns
    (`visibility`, `pm25`, `pm10`, `no2`, `o3`, `so2`, `co`, `provenance`, `data_sources`)
    is fully backward-compatible while exposing AQ and fog features for richer models.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{city.lower()}_hourly.csv"

    work = df.copy().sort_values("time").reset_index(drop=True)
    work["city"] = city

    cols = ["time", *WEATHER_ML_VARS, "city"]
    if include_extra_vars:
        for extra in ("visibility", *AQ_VARS, "provenance", "data_sources"):
            if extra in work.columns and extra not in cols:
                cols.append(extra)
    work[cols].to_csv(out_path, index=False)
    return out_path


def export_station_obs_json(
    df: pd.DataFrame,
    output_path: Union[str, Path],
    *,
    station_id: Optional[str] = None,
    timezone: str = DEFAULT_TIMEZONE,
    latest_only: bool = False,
) -> Path:
    """Write rows matching FogPace's `station_obs` contract: `{station_id, ts, vis_m, rh, pm25}`."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if df.empty:
        out_path.write_text("[]", encoding="utf-8")
        return out_path

    work = df.copy().sort_values("time").reset_index(drop=True)
    if latest_only:
        work = work.tail(1)

    tz = ZoneInfo(timezone)
    rows: List[Dict[str, Any]] = []
    for _, r in work.iterrows():
        t = pd.Timestamp(r["time"])
        if t.tzinfo is None:
            t_utc = t.tz_localize(tz, ambiguous="NaT", nonexistent="shift_forward").tz_convert("UTC")
        else:
            t_utc = t.tz_convert("UTC")
        if pd.isna(t_utc):
            continue
        sid = station_id or (str(r.get("station_id") or "").strip() or "S1")
        rows.append(
            {
                "station_id": sid,
                "ts": round(float(t_utc.timestamp()), 3),
                "vis_m": _none_if_nan(r.get("visibility")),
                "rh": _none_if_nan(r.get("relative_humidity_2m")),
                "pm25": _none_if_nan(r.get("pm25")),
            }
        )
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return out_path


def build_hour_profile(
    df: pd.DataFrame,
    *,
    vis_threshold_m: float = IMD_FOG_VISIBILITY_M,
    rh_min: float = IMD_FOG_RH_MIN,
    require_rh: bool = True,
    provenance: str = "estimate",
    floor: float = 0.05,
) -> Dict[str, Any]:
    """Compute a 24-hour fog frequency profile matching `core/fogpace_core/sim/hour_profile.json`."""
    if df.empty or "visibility" not in df.columns:
        raise ValueError("DataFrame must be non-empty and include a `visibility` column.")

    work = df.copy()
    work["time"] = pd.to_datetime(work["time"], errors="coerce")
    work["visibility"] = pd.to_numeric(work["visibility"], errors="coerce")
    work = work.dropna(subset=["time", "visibility"])
    if work.empty:
        raise ValueError("No valid rows with both `time` and `visibility` to build hour profile.")

    is_fog = work["visibility"] <= vis_threshold_m
    if require_rh and "relative_humidity_2m" in work.columns:
        rh = pd.to_numeric(work["relative_humidity_2m"], errors="coerce")
        is_fog = is_fog & (rh.isna() | (rh >= rh_min))

    work["hour"] = work["time"].dt.hour
    work["is_fog"] = is_fog.astype(float)

    raw_rates = work.groupby("hour")["is_fog"].mean()
    profile: List[float] = []
    for h in range(24):
        val = float(raw_rates.get(h, 0.0))
        profile.append(round(max(floor, val), 4))

    peak = max(profile)
    if peak > 0:
        profile = [round(max(floor, v / peak), 4) for v in profile]

    return {
        "provenance": provenance,
        "note": (
            f"Derived from {len(work)} hourly observations using "
            f"visibility <= {vis_threshold_m} m"
            + (f" and RH >= {rh_min}% (IMD fog definition)." if require_rh else ".")
        ),
        "profile": profile,
    }


def export_hour_profile_json(
    df: pd.DataFrame,
    output_path: Union[str, Path],
    **kwargs: Any,
) -> Path:
    """Write a 24-hour fog profile JSON compatible with `fogpace_core.hazard`."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_hour_profile(df, **kwargs)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def export_forecast_manifest(
    df: pd.DataFrame,
    output_path: Union[str, Path],
    *,
    city: str = "",
    notes: Optional[str] = None,
) -> Path:
    """Write a coverage, missingness, and provenance manifest JSON for downstream ML."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = len(df)
    coverage: Dict[str, Dict[str, Any]] = {}
    for col in ALL_CANONICAL_VARS:
        if col in df.columns and n > 0:
            non_null = int(df[col].notna().sum())
            coverage[col] = {
                "non_null": non_null,
                "coverage_pct": round(100.0 * non_null / n, 2),
            }
        else:
            coverage[col] = {"non_null": 0, "coverage_pct": 0.0}

    sources = sorted(
        {
            s.strip()
            for raw in df.get("data_sources", pd.Series(dtype=str)).dropna().astype(str)
            for s in raw.split(",")
            if s.strip()
        }
    )
    ml_ready = n >= 168 and all(
        coverage.get(v, {}).get("non_null", 0) >= 168 for v in WEATHER_ML_VARS
    )

    manifest = {
        "city": city,
        "rows": n,
        "time_min": str(df["time"].min()) if n > 0 else None,
        "time_max": str(df["time"].max()) if n > 0 else None,
        "sources": sources,
        "ml_pipeline_ready": ml_ready,
        "coverage": coverage,
        "notes": notes or "",
    }
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_path


def _none_if_nan(val: Any) -> Optional[float]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if pd.isna(val):
        return None
    return round(float(val), 3)
