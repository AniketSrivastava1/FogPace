"""Explainable sensor fusion and hazard scoring."""
from __future__ import annotations

from typing import Any


def _clip(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, float(value)))


def _number(data: dict, key: str, default: float) -> float:
    try:
        value = float(data.get(key, default))
        return value if value == value else default  # NaN guard
    except (TypeError, ValueError):
        return default


def aqi_band(aqi: float) -> str:
    if aqi <= 50: return "good"
    if aqi <= 100: return "satisfactory"
    if aqi <= 200: return "moderate"
    if aqi <= 300: return "poor"
    if aqi <= 400: return "very_poor"
    return "severe"


def classify_visibility(aqi: float, pm25: float, visibility_km: float, humidity: float) -> str:
    """Distinguish likely fog/smog using transparent heuristics, not a diagnosis."""
    low_visibility = visibility_km < 2.0
    polluted = aqi > 100 or pm25 > 60
    very_humid = humidity >= 85
    if low_visibility and polluted and very_humid:
        return "mixed_fog_smog"
    if low_visibility and polluted:
        return "smog"
    if low_visibility and very_humid and aqi <= 100 and pm25 <= 60:
        return "fog"
    if low_visibility:
        return "low_visibility_unknown"
    if polluted:
        return "polluted_haze"
    return "clear"


def fuse_conditions(observation: dict[str, Any]) -> dict[str, Any]:
    """Fuse one junction observation into a normalized 0-100 hazard score.

    Expected optional keys: aqi, pm25, traffic_index, road_quality, visibility_km,
    rainfall_mm, humidity, hour, junction_id. road_quality accepts 0..1 (1=good)
    or 0..100. Missing values use conservative neutral defaults and are reported.
    """
    defaults = {
        "aqi": 80, "pm25": 35, "traffic_index": 40, "road_quality": 0.75,
        "visibility_km": 10, "rainfall_mm": 0, "humidity": 60, "hour": 12,
    }
    missing = [k for k in defaults if k not in observation]
    v = {k: _number(observation, k, d) for k, d in defaults.items()}
    aqi = _clip(v["aqi"], 0, 500)
    pm25 = _clip(v["pm25"], 0, 500)
    traffic = _clip(v["traffic_index"])
    road = _clip(v["road_quality"], 0, 100)
    if road <= 1: road *= 100
    visibility = max(0.05, v["visibility_km"])
    rain = _clip(v["rainfall_mm"], 0, 100)
    humidity = _clip(v["humidity"])
    hour = int(v["hour"] % 24)

    # Convert raw features to comparable 0..100 risk contributions.
    aqi_risk = _clip(aqi / 5)
    pm_risk = _clip(pm25 / 2.5)
    traffic_risk = traffic
    road_risk = 100 - road
    visibility_risk = _clip((5 - visibility) / 5 * 100)
    rain_risk = _clip(rain * 12)
    night_risk = 15 if hour < 6 or hour >= 20 else 0
    weights = {"aqi": .20, "pm25": .10, "traffic": .25, "road": .20,
               "visibility": .15, "rain": .07, "night": .03}
    components = {
        "aqi": aqi_risk, "pm25": pm_risk, "traffic": traffic_risk,
        "road": road_risk, "visibility": visibility_risk,
        "rain": rain_risk, "night": night_risk,
    }
    score = round(sum(components[k] * weights[k] for k in weights), 2)
    label = classify_visibility(aqi, pm25, visibility, humidity)
    band = "low" if score < 25 else "moderate" if score < 50 else "high" if score < 75 else "critical"
    return {
        "junction_id": observation.get("junction_id"),
        "hazard_score": score,
        "hazard_band": band,
        "aqi_band": aqi_band(aqi),
        "fog_smog_label": label,
        "components": {k: round(x, 2) for k, x in components.items()},
        "weights": weights,
        "missing_inputs": missing,
    }


def safe_pace_table() -> list[dict[str, Any]]:
    """Illustrative advisory table; not a substitute for statutory speed limits."""
    return [
        {"hazard_band": "low", "score_min": 0, "score_max": 24.99, "advisory_pace_kmh": 40},
        {"hazard_band": "moderate", "score_min": 25, "score_max": 49.99, "advisory_pace_kmh": 30},
        {"hazard_band": "high", "score_min": 50, "score_max": 74.99, "advisory_pace_kmh": 20},
        {"hazard_band": "critical", "score_min": 75, "score_max": 100, "advisory_pace_kmh": 10},
    ]
