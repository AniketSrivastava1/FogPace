# FogPace Data Intake (`data_intake/`)

Unified ingestion layer that pulls air-quality and meteorological data from APIs, dashboard exports, or bulk datasets, normalizes everything into one hourly schema, and exports ready-to-use files for both:

1. **`india_weather_ml_pipeline/weather_pipeline.py`** — hourly `<city>_hourly.csv` (in `Asia/Kolkata`) with all 6 ML weather variables plus optional `visibility` and AQ features (`pm25`, `pm10`, `no2`, `o3`, `so2`, `co`).
2. **FogPace backend & core engine** — `station_obs` JSON (`{station_id, ts, vis_m, rh, pm25}`) matching `backend/app/station_fetcher.py`, and an empirical 24-hour fog profile matching `core/fogpace_core/sim/hour_profile.json`.

> **Important clarification on `openeq.ai`:** There is no verified public weather or air-quality API at `openeq.ai` (it is unrelated to meteorology/air quality). If you meant **OpenAQ** (`openaq.org` / `explore.openaq.org` / `api.openaq.org/v3`), it is primarily an air-quality platform covering pollutants (`pm25`, `pm10`, `no2`, `o3`, `so2`, `co`) and, at some stations, `temperature` and `relative_humidity`. It does **not** supply full weather-forecast variables (rainfall, wind, pressure, cloud cover, visibility). This module therefore:
> - Connects directly to **OpenAQ API v3** for ground-station air quality (`openaq_client.py`).
> - Uses **Open-Meteo** for complete hourly weather, `visibility`, and modelled air quality (`open_meteo_client.py`) — matching both `FogPace/backend/app/station_fetcher.py` and `india_weather_ml_pipeline/weather_pipeline.py`.
> - Accepts **dashboard/S3 file exports** in CSV, TSV, JSON, JSONL, or Parquet (`file_intake.py`), handling both long-format OpenAQ exports and wide-format tables.
> - Includes a **configurable custom REST adapter** (`custom_source.py`) so if you have a private `openeq.ai` API endpoint or dashboard export, you can plug it in via env vars or flags without changing code.

## Flow

```text
OpenAQ v3 API (X-API-Key) ─────────┐
OpenAQ Explorer / S3 CSV/Parquet ──┼─► normalize.py (UTC → Asia/Kolkata, hourly, QA bounds)
Open-Meteo Archive / Forecast / AQ ┤      │
Custom openeq.ai REST / JSON ──────┘      ├─► data/processed/<city>_hourly.csv       (for weather_pipeline.py)
                                          ├─► data/processed/<city>_manifest.json    (coverage & provenance)
                                          ├─► data/processed/<city>_station_obs.json (FogPace station_obs shape)
                                          └─► data/processed/hour_profile.json       (FogPace hazard() profile)
```

## Setup

```bash
pip install -r data_intake/requirements.txt
cp data_intake/.env.example data_intake/.env
```

Set `OPENAQ_API_KEY` (free key at https://explore.openaq.org/register) to enable live OpenAQ v3 pulls. Open-Meteo requires no API key.

## Usage

Run from the repository root (`FogPace/`):

```bash
# 1. Fetch historical hourly weather + modelled air quality (no API key needed)
python -m data_intake fetch --city Bengaluru --start 2024-01-01 --end 2024-12-31

# 2. Fetch historical weather + Open-Meteo visibility + OpenAQ v3 ground readings
python -m data_intake fetch --city Delhi --start 2024-12-01 --end 2025-01-31 \
  --sources open_meteo,open_meteo_aq,openaq --with-visibility --export-station-obs

# 3. Fetch recent + next 72h forecast (includes visibility)
python -m data_intake fetch --city Bengaluru --mode forecast --past-days 2 --forecast-days 3

# 4. Ingest a downloaded dashboard/dataset CSV (long or wide format)
python -m data_intake ingest-file \
  --input data_intake/sample_data/openaq_sample_long.csv \
  --city Bengaluru --source openaq_dashboard --export-station-obs

# 5. Ingest from a custom / private openeq.ai REST endpoint
python -m data_intake ingest-custom \
  --url https://your-endpoint.example/v1/readings \
  --city Bengaluru --records-path data.records \
  --field-map '{"temp_c": "temperature_2m", "hum": "relative_humidity_2m"}'

# 6. Fetch current FogPace station_obs JSON for backend/app/stations.json
python -m data_intake fetch-stations --stations backend/app/stations.json

# 7. Build a 24-hour empirical fog profile for fogpace_core.hazard
python -m data_intake build-hour-profile \
  --input data_intake/data/processed/bengaluru_hourly.csv \
  --output data_intake/data/processed/hour_profile.json
```

Add `--merge-weather` to `ingest-file` or `ingest-custom` to left/outer-join Open-Meteo hourly weather onto the ingested dataset so the resulting CSV is immediately trainable by `weather_pipeline.py`.

## Canonical schema

| Group | Columns |
|---|---|
| Timestamp | `time` (tz-naive in `Asia/Kolkata`, floored to hour) |
| ML weather (`india_weather_ml_pipeline`) | `temperature_2m` (°C), `relative_humidity_2m` (%), `precipitation` (mm), `wind_speed_10m` (km/h), `pressure_msl` (hPa), `cloud_cover` (%) |
| FogPace visibility | `visibility` (m; IMD fog threshold ≤ 1000 m, RH ≥ 75%) |
| Air quality | `pm25`, `pm10`, `no2`, `o3`, `so2`, `co` |
| Metadata | `city`, `station_id`, `lat`, `lng`, `provenance` (`live` \| `estimate` \| `simulated`), `data_sources` |

## Important API notes & limitations

- **Open-Meteo Archive vs Visibility:** `/v1/archive` (ERA5 reanalysis) does not expose hourly `visibility`. Use `--with-visibility` (which merges from `historical-forecast-api.open-meteo.com/v1/forecast`) or `--mode forecast` (`/v1/forecast`).
- **OpenAQ v3 coordinates & timestamps:** `/v3/locations` expects `coordinates=latitude,longitude` (max 4 decimals) and `radius <= 25000` m. Hourly sensor endpoints (`/v3/sensors/{id}/hours`) use exclusive time-ending UTC timestamps (`03:00` covers `02:00–02:59`).
- **Physical bounds QA:** Out-of-range sensor values (e.g., negative PM2.5 or RH > 100%) are coerced to `NaN` rather than silently kept.
- **Standalone CI:** `data_intake/` lives alongside `core/` and `backend/` without adding heavy packages to Lambda's `backend/requirements.txt`.

## Tests

```bash
python -m unittest discover -s data_intake/tests -v
```
