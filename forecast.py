"""Hour-of-day hazard forecasting using a trainable Random Forest regressor."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import math
import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

FEATURES = ["hour_sin", "hour_cos", "aqi", "pm25", "traffic_index",
            "road_quality", "visibility_km", "rainfall_mm", "humidity"]


def _feature_row(row: dict[str, Any]) -> list[float]:
    hour = float(row.get("hour", 12)) % 24
    road = float(row.get("road_quality", .75))
    if road <= 1: road *= 100
    return [math.sin(2 * math.pi * hour / 24), math.cos(2 * math.pi * hour / 24),
            float(row.get("aqi", 80)), float(row.get("pm25", 35)),
            float(row.get("traffic_index", 40)), road,
            float(row.get("visibility_km", 10)), float(row.get("rainfall_mm", 0)),
            float(row.get("humidity", 60))]


def make_synthetic_training_data(n_samples: int = 5000, random_state: int = 42) -> list[dict[str, float]]:
    """Create reproducible demo data. Replace with historical sensor observations."""
    rng = np.random.default_rng(random_state)
    rows = []
    for _ in range(n_samples):
        hour = int(rng.integers(0, 24))
        rush = 22 if 7 <= hour <= 10 or 17 <= hour <= 20 else 0
        aqi = float(rng.uniform(20, 450))
        pm25 = float(np.clip(aqi * .22 + rng.normal(0, 15), 3, 300))
        traffic = float(np.clip(rng.normal(35 + rush, 18), 0, 100))
        road = float(rng.uniform(25, 100))
        visibility = float(np.clip(rng.normal(9 - aqi / 90, 2.5), .1, 15))
        rainfall = float(np.clip(rng.gamma(1.2, 1.5), 0, 20))
        humidity = float(rng.uniform(25, 100))
        target = (.20 * min(aqi / 5, 100) + .10 * min(pm25 / 2.5, 100)
                  + .25 * traffic + .20 * (100 - road)
                  + .15 * np.clip((5 - visibility) / 5 * 100, 0, 100)
                  + .07 * min(rainfall * 12, 100)
                  + .03 * (15 if hour < 6 or hour >= 20 else 0)
                  + rng.normal(0, 3))
        rows.append({"hour": hour, "aqi": aqi, "pm25": pm25, "traffic_index": traffic,
                     "road_quality": road, "visibility_km": visibility,
                     "rainfall_mm": rainfall, "humidity": humidity,
                     "hazard_score": float(np.clip(target, 0, 100))})
    return rows


@dataclass
class HazardForecaster:
    model: RandomForestRegressor
    metrics: dict[str, float]

    def predict(self, observations: list[dict[str, Any]]) -> list[dict[str, float]]:
        if not observations: return []
        matrix = np.asarray([_feature_row(x) for x in observations], dtype=float)
        predictions = np.clip(self.model.predict(matrix), 0, 100)
        return [{"junction_id": row.get("junction_id"),
                 "hour": int(row.get("hour", 12)) % 24,
                 "predicted_hazard_score": round(float(score), 2)}
                for row, score in zip(observations, predictions)]

    def save(self, path: str | Path) -> None:
        joblib.dump({"model": self.model, "metrics": self.metrics, "features": FEATURES}, path)

    @classmethod
    def load(cls, path: str | Path) -> "HazardForecaster":
        payload = joblib.load(path)
        if payload.get("features") != FEATURES:
            raise ValueError("Model feature schema does not match this package version")
        return cls(payload["model"], payload.get("metrics", {}))


def train_forecaster(rows: list[dict[str, Any]], random_state: int = 42) -> HazardForecaster:
    if len(rows) < 20:
        raise ValueError("At least 20 labelled observations are required for training")
    X = np.asarray([_feature_row(r) for r in rows], dtype=float)
    y = np.asarray([float(r["hazard_score"]) for r in rows], dtype=float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.2, random_state=random_state)
    model = RandomForestRegressor(n_estimators=180, max_depth=12, min_samples_leaf=2,
                                  n_jobs=-1, random_state=random_state)
    model.fit(X_train, y_train)
    pred = np.clip(model.predict(X_test), 0, 100)
    return HazardForecaster(model, {"mae": round(float(mean_absolute_error(y_test, pred)), 3),
                                    "test_rows": int(len(y_test))})
