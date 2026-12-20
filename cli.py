"""CLI for FogPace weather & air-quality data intake.

Examples:
    python -m data_intake fetch --city Bengaluru --start 2024-01-01 --end 2024-12-31
    python -m data_intake fetch --city Delhi --sources open_meteo,open_meteo_aq,openaq --with-visibility
    python -m data_intake ingest-file --input sample_data/openaq_sample_long.csv --city Bengaluru --source openaq_dashboard
    python -m data_intake ingest-custom --url https://example.com/api/weather --city Bengaluru
    python -m data_intake fetch-stations --stations ../backend/app/stations.json
    python -m data_intake build-hour-profile --input data/processed/bengaluru_hourly.csv
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from .custom_source import fetch_custom_api
from .exporters import (
    export_forecast_manifest,
    export_hour_profile_json,
    export_station_obs_json,
    export_weather_ml_csv,
)
from .file_intake import ingest_file
from .normalize import merge_weather_and_aq
from .open_meteo_client import (
    default_archive_end_date,
    fetch_air_quality,
    fetch_current_station_obs,
    fetch_forecast_weather,
    fetch_historical_weather,
)
from .openaq_client import OpenAQClient, OpenAQConfigError
from .schema import DEFAULT_TIMEZONE

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "data" / "processed"
DEFAULT_CITIES = ROOT / "cities.json"


def load_cities(path: Path = DEFAULT_CITIES) -> Dict[str, Dict[str, float]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_cities(city_arg: str, cities: Dict[str, Dict[str, float]]) -> List[str]:
    if city_arg.lower() == "all":
        return list(cities.keys())
    if city_arg not in cities:
        raise ValueError(f"Unknown city {city_arg!r}. Available: {sorted(cities)}")
    return [city_arg]


def _write_outputs(
    df: pd.DataFrame,
    out_dir: Path,
    city: str,
    *,
    write_station_obs: bool = False,
    station_id: Optional[str] = None,
) -> Dict[str, str]:
    written: Dict[str, str] = {}
    csv_path = export_weather_ml_csv(df, out_dir, city)
    written["ml_csv"] = str(csv_path)
    manifest_path = export_forecast_manifest(df, out_dir / f"{city.lower()}_manifest.json", city=city)
    written["manifest"] = str(manifest_path)
    if write_station_obs:
        obs_path = export_station_obs_json(
            df,
            out_dir / f"{city.lower()}_station_obs.json",
            station_id=station_id,
        )
        written["station_obs"] = str(obs_path)
    return written


def _cmd_fetch(args: argparse.Namespace) -> int:
    cities = load_cities(Path(args.cities))
    selected = _resolve_cities(args.city, cities)
    sources = {s.strip().lower() for s in args.sources.split(",") if s.strip()}
    out_dir = Path(args.output_dir)
    end_date = args.end or default_archive_end_date()
    summary = {}

    for city in selected:
        coords = cities[city]
        lat, lng = float(coords["latitude"]), float(coords["longitude"])

        if args.mode == "forecast":
            weather = fetch_forecast_weather(
                lat, lng, city=city, past_days=args.past_days, forecast_days=args.forecast_days,
                timezone=args.timezone,
            )
            aq_start, aq_end = None, None
        else:
            weather = fetch_historical_weather(
                lat, lng, start=args.start, end=end_date, city=city, timezone=args.timezone,
                include_visibility_via_hist_forecast=args.with_visibility,
            )
            aq_start, aq_end = args.start, end_date

        merged = weather
        if "open_meteo_aq" in sources:
            aq_model = fetch_air_quality(
                lat, lng, start=aq_start, end=aq_end, city=city, timezone=args.timezone,
                past_days=args.past_days, forecast_days=args.forecast_days,
            )
            merged = merge_weather_and_aq(merged, aq_model)

        if "openaq" in sources:
            try:
                with OpenAQClient(api_key=args.openaq_api_key) as client:
                    oaq = client.fetch_hourly_for_coords(
                        lat, lng, start=aq_start or args.start, end=aq_end or end_date,
                        city=city, radius_m=args.radius_m, target_tz=args.timezone,
                    )
                merged = merge_weather_and_aq(merged, oaq)
            except OpenAQConfigError as exc:
                print(f"[warn] {city}: skipping OpenAQ v3 ({exc})")

        summary[city] = _write_outputs(
            merged, out_dir, city, write_station_obs=args.export_station_obs
        )

    print(json.dumps(summary, indent=2))
    return 0


def _cmd_ingest_file(args: argparse.Namespace) -> int:
    field_map = json.loads(args.field_map) if args.field_map else None
    df = ingest_file(
        args.input,
        city=args.city,
        station_id=args.station_id,
        source=args.source,
        provenance=args.provenance,
        assume_tz=args.assume_tz,
        target_tz=args.timezone,
        records_path=args.records_path,
        field_map=field_map,
    )
    if args.merge_weather:
        cities = load_cities(Path(args.cities))
        if args.city not in cities:
            raise ValueError(f"--merge-weather requires {args.city!r} in {args.cities}")
        if df.empty:
            raise ValueError("Cannot determine date range for --merge-weather from empty input.")
        coords = cities[args.city]
        start = pd.Timestamp(df["time"].min()).date().isoformat()
        end = pd.Timestamp(df["time"].max()).date().isoformat()
        weather = fetch_historical_weather(
            coords["latitude"], coords["longitude"], start=start, end=end,
            city=args.city, timezone=args.timezone,
            include_visibility_via_hist_forecast=args.with_visibility,
        )
        df = merge_weather_and_aq(weather, df)

    written = _write_outputs(
        df, Path(args.output_dir), args.city,
        write_station_obs=args.export_station_obs, station_id=args.station_id,
    )
    print(json.dumps({"city": args.city, "rows": len(df), **written}, indent=2))
    return 0


def _cmd_ingest_custom(args: argparse.Namespace) -> int:
    field_map = json.loads(args.field_map) if args.field_map else None
    df = fetch_custom_api(
        url=args.url,
        api_key=args.api_key,
        auth_header=args.auth_header,
        auth_scheme=args.auth_scheme,
        records_path=args.records_path,
        field_map=field_map,
        city=args.city,
        station_id=args.station_id,
        source=args.source,
        provenance=args.provenance,
        assume_tz=args.assume_tz,
        target_tz=args.timezone,
    )
    if args.merge_weather and not df.empty:
        cities = load_cities(Path(args.cities))
        coords = cities[args.city]
        start = pd.Timestamp(df["time"].min()).date().isoformat()
        end = pd.Timestamp(df["time"].max()).date().isoformat()
        weather = fetch_historical_weather(
            coords["latitude"], coords["longitude"], start=start, end=end,
            city=args.city, timezone=args.timezone,
            include_visibility_via_hist_forecast=args.with_visibility,
        )
        df = merge_weather_and_aq(weather, df)

    written = _write_outputs(
        df, Path(args.output_dir), args.city,
        write_station_obs=args.export_station_obs, station_id=args.station_id,
    )
    print(json.dumps({"city": args.city, "rows": len(df), **written}, indent=2))
    return 0


def _cmd_fetch_stations(args: argparse.Namespace) -> int:
    stations = json.loads(Path(args.stations).read_text(encoding="utf-8"))
    rows = fetch_current_station_obs(stations)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps({"stations": len(stations), "written": len(rows), "output": str(out_path)}, indent=2))
    return 0


def _cmd_build_hour_profile(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.input, parse_dates=["time"])
    out_path = export_hour_profile_json(
        df,
        args.output,
        vis_threshold_m=args.vis_threshold_m,
        rh_min=args.rh_min,
        require_rh=not args.ignore_rh,
        provenance=args.provenance,
    )
    print(json.dumps({"output": str(out_path)}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="data_intake",
        description="Ingest OpenAQ / Open-Meteo / dashboard exports / custom openeq.ai data for FogPace weather forecasting.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    f = sub.add_parser("fetch", help="Fetch weather & AQ data from Open-Meteo and/or OpenAQ v3.")
    f.add_argument("--city", default="Bengaluru", help="City name from cities.json, or 'all'.")
    f.add_argument("--cities", default=str(DEFAULT_CITIES))
    f.add_argument("--mode", choices=("archive", "forecast"), default="archive")
    f.add_argument("--start", default="2024-01-01")
    f.add_argument("--end", default=None)
    f.add_argument("--past-days", type=int, default=2)
    f.add_argument("--forecast-days", type=int, default=3)
    f.add_argument(
        "--sources",
        default="open_meteo,open_meteo_aq",
        help="Comma-separated: open_meteo, open_meteo_aq, openaq",
    )
    f.add_argument("--with-visibility", action="store_true", help="Merge historical forecast visibility (m).")
    f.add_argument("--openaq-api-key", default=os.getenv("OPENAQ_API_KEY"))
    f.add_argument("--radius-m", type=int, default=15_000)
    f.add_argument("--timezone", default=DEFAULT_TIMEZONE)
    f.add_argument("--output-dir", default=str(DEFAULT_OUT))
    f.add_argument("--export-station-obs", action="store_true")
    f.set_defaults(func=_cmd_fetch)

    fi = sub.add_parser("ingest-file", help="Ingest a CSV/TSV/JSON/JSONL/Parquet dashboard or dataset export.")
    fi.add_argument("--input", required=True)
    fi.add_argument("--city", required=True)
    fi.add_argument("--cities", default=str(DEFAULT_CITIES))
    fi.add_argument("--station-id", default=None)
    fi.add_argument("--source", default="openaq_dashboard")
    fi.add_argument("--provenance", choices=("live", "estimate", "simulated"), default="live")
    fi.add_argument("--assume-tz", default="UTC")
    fi.add_argument("--timezone", default=DEFAULT_TIMEZONE)
    fi.add_argument("--records-path", default=None)
    fi.add_argument("--field-map", default=None, help="JSON object mapping raw column/param names to canonical names.")
    fi.add_argument("--merge-weather", action="store_true")
    fi.add_argument("--with-visibility", action="store_true")
    fi.add_argument("--output-dir", default=str(DEFAULT_OUT))
    fi.add_argument("--export-station-obs", action="store_true")
    fi.set_defaults(func=_cmd_ingest_file)

    cu = sub.add_parser("ingest-custom", help="Ingest from a custom / private openeq.ai REST API endpoint.")
    cu.add_argument("--url", default=None, help="Endpoint URL (defaults to OPENEQ_API_BASE_URL).")
    cu.add_argument("--city", required=True)
    cu.add_argument("--cities", default=str(DEFAULT_CITIES))
    cu.add_argument("--station-id", default=None)
    cu.add_argument("--api-key", default=None)
    cu.add_argument("--auth-header", default=None)
    cu.add_argument("--auth-scheme", default="")
    cu.add_argument("--records-path", default=None)
    cu.add_argument("--field-map", default=None)
    cu.add_argument("--source", default="openeq_custom_api")
    cu.add_argument("--provenance", choices=("live", "estimate", "simulated"), default="live")
    cu.add_argument("--assume-tz", default="UTC")
    cu.add_argument("--timezone", default=DEFAULT_TIMEZONE)
    cu.add_argument("--merge-weather", action="store_true")
    cu.add_argument("--with-visibility", action="store_true")
    cu.add_argument("--output-dir", default=str(DEFAULT_OUT))
    cu.add_argument("--export-station-obs", action="store_true")
    cu.set_defaults(func=_cmd_ingest_custom)

    st = sub.add_parser("fetch-stations", help="Fetch current station_obs rows for FogPace stations.json.")
    st.add_argument("--stations", default=str(ROOT.parent / "backend" / "app" / "stations.json"))
    st.add_argument("--output", default=str(DEFAULT_OUT / "station_obs_latest.json"))
    st.set_defaults(func=_cmd_fetch_stations)

    hp = sub.add_parser("build-hour-profile", help="Derive a 24-hour fog profile JSON from processed hourly CSV.")
    hp.add_argument("--input", required=True)
    hp.add_argument("--output", default=str(DEFAULT_OUT / "hour_profile.json"))
    hp.add_argument("--vis-threshold-m", type=float, default=1000.0)
    hp.add_argument("--rh-min", type=float, default=75.0)
    hp.add_argument("--ignore-rh", action="store_true")
    hp.add_argument("--provenance", choices=("live", "estimate", "simulated"), default="estimate")
    hp.set_defaults(func=_cmd_build_hour_profile)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
