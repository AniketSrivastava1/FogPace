"""Normalization, long-to-wide pivoting, validation, and hourly merging."""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from .schema import (
    ALL_CANONICAL_VARS,
    AQ_VARS,
    DEFAULT_TIMEZONE,
    LONG_PARAM_ALIASES,
    LONG_VALUE_ALIASES,
    PHYSICAL_BOUNDS,
    VALID_PROVENANCE,
    WEATHER_VARS,
    _slug,
    resolve_column_name,
)


def _flatten_nested_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten common nested dict fields from OpenAQ/custom JSON exports."""
    out = df.copy()
    # Handle OpenAQ-style period.datetimeTo / period.datetimeFrom / datetime.utc / coordinates
    if "datetime" in out.columns and out["datetime"].apply(lambda v: isinstance(v, dict)).any():
        out["datetime_utc"] = out["datetime"].apply(
            lambda v: v.get("utc") if isinstance(v, dict) else v
        )
        out = out.drop(columns=["datetime"])
    if "period" in out.columns and out["period"].apply(lambda v: isinstance(v, dict)).any():
        out["datetime_utc"] = out["period"].apply(
            lambda v: (v.get("datetimeTo") or {}).get("utc")
            if isinstance(v, dict) and isinstance(v.get("datetimeTo"), dict)
            else (v.get("datetimeFrom") or {}).get("utc")
            if isinstance(v, dict) and isinstance(v.get("datetimeFrom"), dict)
            else None
        )
        out = out.drop(columns=["period"])
    if "parameter" in out.columns and out["parameter"].apply(lambda v: isinstance(v, dict)).any():
        out["parameter"] = out["parameter"].apply(
            lambda v: v.get("name") if isinstance(v, dict) else v
        )
    if "coordinates" in out.columns and out["coordinates"].apply(lambda v: isinstance(v, dict)).any():
        out["lat"] = out["coordinates"].apply(
            lambda v: v.get("latitude") if isinstance(v, dict) else None
        )
        out["lng"] = out["coordinates"].apply(
            lambda v: v.get("longitude") if isinstance(v, dict) else None
        )
        out = out.drop(columns=["coordinates"])
    return out


def _detect_long_format(df: pd.DataFrame) -> tuple[Optional[str], Optional[str]]:
    param_col = next((c for c in df.columns if _slug(c) in LONG_PARAM_ALIASES), None)
    value_col = next((c for c in df.columns if _slug(c) in LONG_VALUE_ALIASES), None)
    return param_col, value_col


def _parse_time_column(
    series: pd.Series,
    assume_tz: str,
    target_tz: str,
) -> pd.Series:
    """Parse timestamps into tz-naive datetimes aligned to `target_tz` (default Asia/Kolkata)."""
    parsed = pd.to_datetime(series, errors="coerce", utc=False)
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        return parsed.dt.tz_convert(target_tz).dt.tz_localize(None)
    # Handle mixed offset strings by parsing via UTC when object dtype remains
    if parsed.dtype == object:
        parsed_utc = pd.to_datetime(series, errors="coerce", utc=True)
        return parsed_utc.dt.tz_convert(target_tz).dt.tz_localize(None)
    # Naive datetime column: localize with assume_tz then convert to target_tz
    return parsed.dt.tz_localize(
        assume_tz, ambiguous="NaT", nonexistent="shift_forward"
    ).dt.tz_convert(target_tz).dt.tz_localize(None)


def _apply_physical_bounds(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col, (lo, hi) in PHYSICAL_BOUNDS.items():
        if col not in out.columns:
            continue
        vals = pd.to_numeric(out[col], errors="coerce")
        if lo is not None:
            vals = vals.where(vals >= lo, np.nan)
        if hi is not None:
            vals = vals.where(vals <= hi, np.nan)
        out[col] = vals
    return out


def _merge_sources_text(values: Iterable[str]) -> str:
    seen: List[str] = []
    for raw in values:
        if not isinstance(raw, str):
            continue
        for token in raw.split(","):
            t = token.strip()
            if t and t not in seen:
                seen.append(t)
    return ",".join(seen)


def normalize_dataframe(
    df: pd.DataFrame,
    *,
    city: Optional[str] = None,
    station_id: Optional[str] = None,
    source: str = "unknown",
    provenance: str = "live",
    assume_tz: str = "UTC",
    target_tz: str = DEFAULT_TIMEZONE,
    resample_hourly: bool = True,
    field_map: Optional[Dict[str, str]] = None,
    lat: Optional[float] = None,
    lng: Optional[float] = None,
) -> pd.DataFrame:
    """Normalize a wide or long-format weather/AQ DataFrame into the canonical hourly schema.

    Timestamps in the returned DataFrame are tz-naive in `target_tz` (default
    `Asia/Kolkata`) to match `india_weather_ml_pipeline/weather_pipeline.py`.
    """
    if provenance not in VALID_PROVENANCE:
        raise ValueError(f"provenance must be one of {VALID_PROVENANCE}, got {provenance!r}")
    if df is None or df.empty:
        return pd.DataFrame(columns=["time", *ALL_CANONICAL_VARS, "city", "station_id", "lat", "lng", "provenance", "data_sources"])

    work = _flatten_nested_columns(df)
    param_col, value_col = _detect_long_format(work)

    # Identify time column before pivoting/renaming
    time_col = next((c for c in work.columns if resolve_column_name(c, field_map) == "time"), None)
    if time_col is None:
        raise ValueError(f"No timestamp column found in columns: {list(work.columns)}")

    # Extract optional metadata before pivoting
    meta_lat = lat
    meta_lng = lng
    meta_city = city
    meta_station = station_id
    for c in list(work.columns):
        canon = resolve_column_name(c, field_map)
        if canon == "lat" and meta_lat is None:
            nums = pd.to_numeric(work[c], errors="coerce").dropna()
            if not nums.empty:
                meta_lat = float(nums.iloc[0])
        elif canon == "lng" and meta_lng is None:
            nums = pd.to_numeric(work[c], errors="coerce").dropna()
            if not nums.empty:
                meta_lng = float(nums.iloc[0])
        elif canon == "city" and meta_city is None:
            vals = work[c].dropna().astype(str)
            if not vals.empty:
                meta_city = vals.iloc[0]
        elif canon == "station_id" and meta_station is None:
            vals = work[c].dropna().astype(str)
            if not vals.empty:
                meta_station = vals.iloc[0]

    parsed_time = _parse_time_column(work[time_col], assume_tz=assume_tz, target_tz=target_tz)

    if param_col and value_col:
        # Long format (OpenAQ dashboard / S3 / measurements API)
        long_df = pd.DataFrame({
            "time": parsed_time,
            "param": work[param_col].astype(str).map(lambda p: resolve_column_name(p, field_map)),
            "value": pd.to_numeric(work[value_col], errors="coerce"),
        })
        long_df = long_df.dropna(subset=["time", "param", "value"])
        long_df = long_df[long_df["param"].isin(ALL_CANONICAL_VARS)]
        if long_df.empty:
            return pd.DataFrame(columns=["time", *ALL_CANONICAL_VARS, "city", "station_id", "lat", "lng", "provenance", "data_sources"])
        if resample_hourly:
            long_df["time"] = long_df["time"].dt.floor("h")
        wide = long_df.pivot_table(index="time", columns="param", values="value", aggfunc="mean").reset_index()
        wide.columns.name = None
    else:
        # Wide format (Open-Meteo, weather CSVs, custom table exports)
        rename_map: Dict[str, str] = {}
        used_targets = set()
        for c in work.columns:
            if c == time_col:
                continue
            canon = resolve_column_name(c, field_map)
            if canon in ALL_CANONICAL_VARS and canon not in used_targets:
                rename_map[c] = canon
                used_targets.add(canon)
        wide = work[list(rename_map.keys())].rename(columns=rename_map).copy()
        wide.insert(0, "time", parsed_time)
        wide = wide.dropna(subset=["time"])
        if wide.empty:
            return pd.DataFrame(columns=["time", *ALL_CANONICAL_VARS, "city", "station_id", "lat", "lng", "provenance", "data_sources"])
        for col in ALL_CANONICAL_VARS:
            if col in wide.columns:
                wide[col] = pd.to_numeric(wide[col], errors="coerce")
        if resample_hourly:
            wide["time"] = wide["time"].dt.floor("h")
            agg = {}
            for col in wide.columns:
                if col == "time":
                    continue
                agg[col] = "sum" if col == "precipitation" else "mean"
            wide = wide.groupby("time", as_index=False).agg(agg)
        else:
            wide = wide.groupby("time", as_index=False).mean(numeric_only=True)

    wide = _apply_physical_bounds(wide)

    # Ensure every canonical variable column exists (NaN where not supplied by this source)
    for col in ALL_CANONICAL_VARS:
        if col not in wide.columns:
            wide[col] = np.nan

    wide = wide.sort_values("time").reset_index(drop=True)
    wide["city"] = meta_city or ""
    wide["station_id"] = meta_station or ""
    wide["lat"] = meta_lat if meta_lat is not None else np.nan
    wide["lng"] = meta_lng if meta_lng is not None else np.nan
    wide["provenance"] = provenance
    wide["data_sources"] = source

    ordered = ["time", *ALL_CANONICAL_VARS, "city", "station_id", "lat", "lng", "provenance", "data_sources"]
    return wide[ordered]


def merge_weather_and_aq(
    weather_df: pd.DataFrame,
    aq_df: Optional[pd.DataFrame],
    *,
    prefer_weather_met: bool = True,
) -> pd.DataFrame:
    """Merge canonical hourly weather and air-quality frames on `time`.

    When both frames contain `temperature_2m` or `relative_humidity_2m`
    (common with OpenAQ stations), `prefer_weather_met=True` keeps the
    weather source's value and fills gaps from the AQ frame.
    """
    if aq_df is None or aq_df.empty:
        return weather_df.copy().sort_values("time").reset_index(drop=True)
    if weather_df is None or weather_df.empty:
        return aq_df.copy().sort_values("time").reset_index(drop=True)

    left = weather_df.copy()
    right = aq_df.copy()
    left["time"] = pd.to_datetime(left["time"]).dt.floor("h")
    right["time"] = pd.to_datetime(right["time"]).dt.floor("h")

    merged = pd.merge(left, right, on="time", how="outer", suffixes=("_w", "_aq"))
    merged = merged.sort_values("time").reset_index(drop=True)

    for col in ALL_CANONICAL_VARS:
        cw, ca = f"{col}_w", f"{col}_aq"
        if cw not in merged.columns and ca not in merged.columns:
            merged[col] = np.nan
            continue
        if col in AQ_VARS:
            # Prefer AQ station readings for pollutants; fill gaps from weather/AQ-model source
            merged[col] = merged[ca].combine_first(merged[cw]) if ca in merged else merged[cw]
        elif col in WEATHER_VARS and not prefer_weather_met:
            merged[col] = merged[ca].combine_first(merged[cw])
        else:
            merged[col] = merged[cw].combine_first(merged[ca])
        merged = merged.drop(columns=[c for c in (cw, ca) if c in merged.columns])

    for meta in ("city", "station_id", "lat", "lng"):
        cw, ca = f"{meta}_w", f"{meta}_aq"
        if cw in merged.columns and ca in merged.columns:
            left_m = merged[cw].replace("", np.nan)
            right_m = merged[ca].replace("", np.nan)
            merged[meta] = left_m.combine_first(right_m)
            if meta in ("city", "station_id"):
                merged[meta] = merged[meta].fillna("")
            merged = merged.drop(columns=[cw, ca])

    # Provenance: live if weather is live, else conservative estimate/simulated
    if "provenance_w" in merged.columns and "provenance_aq" in merged.columns:
        merged["provenance"] = merged["provenance_w"].fillna(merged["provenance_aq"])
        merged = merged.drop(columns=["provenance_w", "provenance_aq"])

    if "data_sources_w" in merged.columns and "data_sources_aq" in merged.columns:
        merged["data_sources"] = [
            _merge_sources_text([a, b])
            for a, b in zip(merged["data_sources_w"], merged["data_sources_aq"])
        ]
        merged = merged.drop(columns=["data_sources_w", "data_sources_aq"])

    ordered = ["time", *ALL_CANONICAL_VARS, "city", "station_id", "lat", "lng", "provenance", "data_sources"]
    return merged[ordered]
