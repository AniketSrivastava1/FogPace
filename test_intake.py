"""Offline unit tests for FogPace `data_intake` package (no network, no API keys)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_intake import cli
from data_intake.custom_source import fetch_custom_api
from data_intake.exporters import (
    build_hour_profile,
    export_forecast_manifest,
    export_hour_profile_json,
    export_station_obs_json,
    export_weather_ml_csv,
)
from data_intake.file_intake import ingest_file
from data_intake.normalize import merge_weather_and_aq, normalize_dataframe
from data_intake.open_meteo_client import (
    ARCHIVE_URL,
    fetch_air_quality,
    fetch_current_station_obs,
    fetch_historical_weather,
)
from data_intake.openaq_client import OpenAQClient, OpenAQConfigError
from data_intake.schema import WEATHER_ML_VARS


class _FakeResponse:
    def __init__(self, payload: dict, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict:
        return self._payload


class _FakeSession:
    def __init__(self, handler):
        self._handler = handler
        self.calls = []

    def get(self, url, headers=None, params=None, timeout=None):
        self.calls.append({"url": url, "headers": headers or {}, "params": params or {}})
        return self._handler(url, headers or {}, params or {})

    def close(self) -> None:
        pass


class TestNormalizationAndFileIntake(unittest.TestCase):
    def test_ingest_openaq_sample_long_csv(self):
        sample = REPO_ROOT / "data_intake" / "sample_data" / "openaq_sample_long.csv"
        df = ingest_file(sample, city="Bengaluru", source="openaq_dashboard")
        self.assertEqual(len(df), 3)
        # 2026-01-15T00:00Z -> 05:30 IST (floor 05:00)
        # 2026-01-15T01:00Z -> 06:30 IST (floor 06:00)
        # 2026-01-15T01:30Z -> 07:00 IST (pm25=90.0) & 02:00Z -> 07:30 IST (pm25=69.5) => floor 07:00 avg 79.75
        self.assertEqual(str(df["time"].iloc[0]), "2026-01-15 05:00:00")
        self.assertEqual(str(df["time"].iloc[1]), "2026-01-15 06:00:00")
        self.assertEqual(str(df["time"].iloc[2]), "2026-01-15 07:00:00")
        self.assertAlmostEqual(float(df["pm25"].iloc[0]), 78.5)
        self.assertAlmostEqual(float(df["pm25"].iloc[1]), 84.0)
        self.assertAlmostEqual(float(df["pm25"].iloc[2]), 79.75)
        self.assertAlmostEqual(float(df["relative_humidity_2m"].iloc[0]), 91.0)
        self.assertEqual(df["city"].iloc[0], "Bengaluru")
        self.assertEqual(df["station_id"].iloc[0], "101")
        self.assertEqual(df["provenance"].iloc[0], "live")

    def test_wide_format_and_physical_bounds(self):
        raw = pd.DataFrame(
            [
                {
                    "timestamp": "2026-01-15T00:00:00Z",
                    "temp": 18.0,
                    "rh": 125.0,  # invalid > 100 -> NaN
                    "rain": -2.0,  # invalid < 0 -> NaN
                    "wind_speed": 10.0,
                    "pressure": 1012.0,
                    "cloud_cover": 50.0,
                    "vis_m": 180.0,
                    "PM2.5": -5.0,  # invalid < 0 -> NaN
                }
            ]
        )
        df = normalize_dataframe(raw, city="Delhi", source="custom_csv")
        self.assertAlmostEqual(float(df["temperature_2m"].iloc[0]), 18.0)
        self.assertTrue(np.isnan(df["relative_humidity_2m"].iloc[0]))
        self.assertTrue(np.isnan(df["precipitation"].iloc[0]))
        self.assertTrue(np.isnan(df["pm25"].iloc[0]))
        self.assertAlmostEqual(float(df["visibility"].iloc[0]), 180.0)

    def test_json_envelope_and_nested_period_dict(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "export.json"
            p.write_text(
                json.dumps(
                    {
                        "results": [
                            {
                                "period": {"datetimeTo": {"utc": "2026-01-15T03:00:00Z"}},
                                "parameter": {"name": "pm25"},
                                "value": 92.5,
                                "coordinates": {"latitude": 28.6139, "longitude": 77.209},
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            df = ingest_file(p, city="Delhi", source="openaq_json")
            self.assertEqual(len(df), 1)
            self.assertAlmostEqual(float(df["pm25"].iloc[0]), 92.5)
            self.assertAlmostEqual(float(df["lat"].iloc[0]), 28.6139)


class TestAPIClients(unittest.TestCase):
    def test_openaq_requires_api_key(self):
        with mock.patch.dict("os.environ", {"OPENAQ_API_KEY": ""}, clear=False):
            with self.assertRaises(OpenAQConfigError):
                OpenAQClient()

    def test_openaq_uses_lat_lon_coordinates_and_x_api_key(self):
        def handler(url, headers, params):
            self.assertEqual(headers.get("X-API-Key"), "test-key")
            if url.endswith("/locations"):
                # OpenAQ v3 requires `latitude,longitude` order
                self.assertEqual(params["coordinates"], "12.9716,77.5946")
                self.assertLessEqual(params["radius"], 25_000)
                return _FakeResponse({"results": [{"id": 42}]})
            if url.endswith("/locations/42/sensors"):
                return _FakeResponse({"results": [{"id": 99, "parameter": {"name": "pm25"}}]})
            if url.endswith("/sensors/99/hours"):
                return _FakeResponse(
                    {
                        "results": [
                            {
                                "value": 64.2,
                                "period": {"datetimeTo": {"utc": "2026-01-15T01:00:00Z"}},
                            }
                        ]
                    }
                )
            raise AssertionError(f"Unexpected URL: {url}")

        sess = _FakeSession(handler)
        client = OpenAQClient(api_key="test-key", session=sess)
        df = client.fetch_hourly_for_coords(
            12.9716, 77.5946, "2026-01-15", "2026-01-16", city="Bengaluru", radius_m=50_000
        )
        self.assertEqual(len(df), 1)
        self.assertAlmostEqual(float(df["pm25"].iloc[0]), 64.2)
        self.assertEqual(df["station_id"].iloc[0], "openaq_42")
        self.assertEqual(df["data_sources"].iloc[0], "openaq_v3")

    def test_open_meteo_archive_excludes_visibility(self):
        def handler(url, headers, params):
            self.assertEqual(url, ARCHIVE_URL)
            self.assertNotIn("visibility", params["hourly"])
            return _FakeResponse(
                {
                    "hourly": {
                        "time": ["2026-01-15T05:00", "2026-01-15T06:00"],
                        "temperature_2m": [17.0, 16.5],
                        "relative_humidity_2m": [92.0, 95.0],
                        "precipitation": [0.0, 0.2],
                        "wind_speed_10m": [5.0, 4.0],
                        "pressure_msl": [1014.0, 1014.5],
                        "cloud_cover": [30.0, 40.0],
                    }
                }
            )

        sess = _FakeSession(handler)
        df = fetch_historical_weather(12.9716, 77.5946, "2026-01-15", "2026-01-15", city="Bengaluru", session=sess)
        self.assertEqual(len(df), 2)
        self.assertEqual(df["provenance"].iloc[0], "estimate")
        for var in WEATHER_ML_VARS:
            self.assertTrue(df[var].notna().all(), f"Missing {var}")

    def test_open_meteo_aq_and_station_obs(self):
        def handler(url, headers, params):
            if "air-quality" in url and "hourly" in params:
                return _FakeResponse(
                    {
                        "hourly": {
                            "time": ["2026-01-15T05:00"],
                            "pm2_5": [55.0],
                            "pm10": [90.0],
                            "nitrogen_dioxide": [20.0],
                            "ozone": [35.0],
                            "sulphur_dioxide": [6.0],
                            "carbon_monoxide": [400.0],
                        }
                    }
                )
            if "forecast" in url:
                return _FakeResponse({"current": {"visibility": 190.0, "relative_humidity_2m": 93.0}})
            return _FakeResponse({"current": {"pm2_5": 110.0}})

        sess = _FakeSession(handler)
        aq = fetch_air_quality(12.9716, 77.5946, "2026-01-15", "2026-01-15", city="Bengaluru", session=sess)
        self.assertAlmostEqual(float(aq["pm25"].iloc[0]), 55.0)
        obs = fetch_current_station_obs([{"station_id": "S1", "lat": 12.95, "lng": 77.668}], session=sess, ts=1000.0)
        self.assertEqual(
            obs,
            [{"station_id": "S1", "ts": 1000.0, "vis_m": 190.0, "rh": 93.0, "pm25": 110.0}],
        )

    def test_custom_openeq_api_with_field_map(self):
        def handler(url, headers, params):
            self.assertEqual(headers.get("Authorization"), "Bearer secret")
            return _FakeResponse(
                {
                    "data": {
                        "rows": [
                            {"ts": "2026-01-15T00:00:00Z", "t_c": 19.5, "hum_pct": 88.0, "vis": 350.0, "pm": 105.0}
                        ]
                    }
                }
            )

        sess = _FakeSession(handler)
        df = fetch_custom_api(
            "https://custom.openeq.example/v1/obs",
            api_key="secret",
            auth_header="Authorization",
            auth_scheme="Bearer",
            records_path="data.rows",
            field_map={"t_c": "temperature_2m", "hum_pct": "relative_humidity_2m", "vis": "visibility", "pm": "pm25"},
            city="Bengaluru",
            session=sess,
        )
        self.assertEqual(len(df), 1)
        self.assertAlmostEqual(float(df["temperature_2m"].iloc[0]), 19.5)
        self.assertAlmostEqual(float(df["visibility"].iloc[0]), 350.0)
        self.assertAlmostEqual(float(df["pm25"].iloc[0]), 105.0)


class TestMergeExportersAndCLI(unittest.TestCase):
    def test_merge_and_exporters_match_contracts(self):
        w = normalize_dataframe(
            pd.DataFrame(
                [
                    {
                        "time": "2026-01-15T06:00:00",
                        "temperature_2m": 16.0,
                        "relative_humidity_2m": 94.0,
                        "precipitation": 0.0,
                        "wind_speed_10m": 4.0,
                        "pressure_msl": 1015.0,
                        "cloud_cover": 25.0,
                        "visibility": 150.0,
                    },
                    {
                        "time": "2026-01-15T14:00:00",
                        "temperature_2m": 27.0,
                        "relative_humidity_2m": 45.0,
                        "precipitation": 0.0,
                        "wind_speed_10m": 12.0,
                        "pressure_msl": 1011.0,
                        "cloud_cover": 10.0,
                        "visibility": 10000.0,
                    },
                ]
            ),
            city="Bengaluru",
            station_id="S1",
            source="open_meteo_forecast",
            assume_tz="Asia/Kolkata",
        )
        aq = normalize_dataframe(
            pd.DataFrame(
                [
                    {"datetimeUtc": "2026-01-15T00:30:00Z", "parameter": "pm25", "value": 120.0},
                    {"datetimeUtc": "2026-01-15T00:30:00Z", "parameter": "relativehumidity", "value": 80.0},
                ]
            ),
            city="Bengaluru",
            source="openaq_v3",
        )
        merged = merge_weather_and_aq(w, aq, prefer_weather_met=True)
        # Weather RH (94.0) wins when prefer_weather_met=True; AQ PM2.5 (120.0) fills pollutant
        self.assertAlmostEqual(float(merged["relative_humidity_2m"].iloc[0]), 94.0)
        self.assertAlmostEqual(float(merged["pm25"].iloc[0]), 120.0)
        self.assertEqual(merged["data_sources"].iloc[0], "open_meteo_forecast,openaq_v3")

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = export_weather_ml_csv(merged, tmp, "Bengaluru")
            reloaded = pd.read_csv(csv_path, parse_dates=["time"])
            for col in ["time", *WEATHER_ML_VARS, "city", "visibility", "pm25"]:
                self.assertIn(col, reloaded.columns)

            obs_path = export_station_obs_json(merged, Path(tmp) / "obs.json")
            obs = json.loads(obs_path.read_text(encoding="utf-8"))
            self.assertEqual(set(obs[0].keys()), {"station_id", "ts", "vis_m", "rh", "pm25"})
            self.assertEqual(obs[0]["vis_m"], 150.0)
            self.assertEqual(obs[0]["pm25"], 120.0)

            prof_path = export_hour_profile_json(merged, Path(tmp) / "hour_profile.json")
            prof = json.loads(prof_path.read_text(encoding="utf-8"))
            self.assertEqual(len(prof["profile"]), 24)
            self.assertEqual(prof["profile"][6], 1.0)
            self.assertTrue(all(v > 0 for v in prof["profile"]))

            man_path = export_forecast_manifest(merged, Path(tmp) / "manifest.json", city="Bengaluru")
            man = json.loads(man_path.read_text(encoding="utf-8"))
            self.assertEqual(man["rows"], 2)
            self.assertFalse(man["ml_pipeline_ready"])  # < 168 hours

    def test_cli_ingest_file_end_to_end(self):
        sample = REPO_ROOT / "data_intake" / "sample_data" / "openaq_sample_long.csv"
        with tempfile.TemporaryDirectory() as tmp:
            rc = cli.main(
                [
                    "ingest-file",
                    "--input",
                    str(sample),
                    "--city",
                    "Bengaluru",
                    "--output-dir",
                    tmp,
                    "--export-station-obs",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((Path(tmp) / "bengaluru_hourly.csv").exists())
            self.assertTrue((Path(tmp) / "bengaluru_manifest.json").exists())
            self.assertTrue((Path(tmp) / "bengaluru_station_obs.json").exists())


if __name__ == "__main__":
    unittest.main()
