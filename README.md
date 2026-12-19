# Traffic ML and Core Engine

Standalone Python package for the **C · ML and core engine** layer in the supplied architecture. It has no HTTP, database, frontend, or cloud dependencies. The backend can call these functions directly with ordinary Python dictionaries and serialize the returned dictionaries as JSON.

## Included

- **Sensor fusion:** combines AQI, PM2.5, traffic intensity, road quality, visibility, rainfall, humidity, and hour into an explainable 0–100 hazard score.
- **Fog/smog label:** transparent heuristic labels: `fog`, `smog`, `mixed_fog_smog`, `polluted_haze`, `low_visibility_unknown`, or `clear`.
- **Hour-of-day forecasting:** trainable Random Forest regressor; includes reproducible synthetic data for development and a save/load interface for trained models.
- **Roster optimizer:** Hungarian assignment with hard availability, fitness, skill, and shift-duration constraints. Unfillable slots are returned rather than assigned to ineligible officers.
- **Baseline and robustness:** round-robin baseline and assignment stability under ±20% hazard-score perturbations.
- **Safe pace table:** illustrative hazard-band advisory values, not statutory speed limits.

## Install

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

## Quick start

```python
from traffic_ml_engine import (
    fuse_conditions, train_forecaster, make_synthetic_training_data,
    optimize_roster, round_robin_roster, stability_test,
)

# 1. Fuse one junction's latest readings
observation = {
    "junction_id": "J-01", "aqi": 185, "pm25": 72,
    "traffic_index": 82, "road_quality": 0.55,  # 0..1; 1 means good
    "visibility_km": 1.4, "rainfall_mm": 0.5,
    "humidity": 91, "hour": 18,
}
hazard = fuse_conditions(observation)

# 2. Train once from historical, labelled hourly records
# Each row must contain hazard_score and the sensor fields used above.
model = train_forecaster(make_synthetic_training_data(5000))
model.save("hazard_model.joblib")
forecast = model.predict([observation])
# Later: HazardForecaster.load("hazard_model.joblib")

# 3. Assign officers to planned junction/shift slots
roster = optimize_roster(officers, slots, min_fitness=50)
baseline = round_robin_roster(officers, slots, min_fitness=50)
robustness = stability_test(officers, slots, perturbation=0.20)
```

See [`examples/demo.py`](examples/demo.py) for a runnable end-to-end example.

## Backend integration contract

All public functions accept/return Python primitives (`dict`, `list`, `float`, `str`). Suggested service flow:

1. Backend validates incoming sensor records and calls `fuse_conditions(record)` per junction.
2. Backend enriches current observations with the predicted future hour(s) from `HazardForecaster.predict(records)`.
3. Backend converts each staffing requirement into a slot dictionary and calls `optimize_roster(officers, slots)`.
4. Backend may compare `round_robin_roster(...)` and `stability_test(...)` for evaluation/monitoring.
5. Persist the returned JSON and model artifact outside this package; this package deliberately does not connect to DynamoDB or any API.

### Input conventions

| Field | Convention |
|---|---|
| `aqi` | AQI numeric scale, 0–500 |
| `pm25` | PM2.5 concentration, µg/m³ |
| `traffic_index` | 0–100, higher means heavier traffic |
| `road_quality` | 0–1 or 0–100, higher means better road condition |
| `visibility_km` | Visibility in kilometres |
| `rainfall_mm` | Rainfall amount in mm for the observation interval |
| `humidity` | Relative humidity, 0–100 |
| `hour` | Local hour, 0–23 |
| `hazard_score` | Label/slot risk score, 0–100 |

Officer dictionaries support `officer_id`, `available`, `available_slots`, `fitness` (0–100), `skills`, `max_shift_hours`, `distance_km`, and `recent_assignments`. Slot dictionaries support `slot_id`, `junction_id`, `hazard_score`, `required_skills`, and `duration_hours`.

## Model and safety notes

- The included synthetic dataset is for smoke tests and demos only. It is **not real Bengaluru/city traffic or pollution data** and must not be used to claim operational model accuracy.
- Train and validate with time-separated historical observations before deployment; monitor drift and missing sensor inputs.
- Fog/smog separation is a heuristic based on visibility, humidity, AQI, and PM2.5. It is not a meteorological or health determination.
- The safe-pace table is an example policy output only. Replace it with values approved by the relevant traffic authority and always obey posted speed limits and emergency protocols.
- Fitness thresholds, skills, working-hour limits, rest periods, and jurisdiction rules should be configured to the applicable department policy. Current optimizer enforces the constraints documented above; it does not infer legal rules.
- Human review should remain in the approval loop before a roster or field action is issued.

## Tests

```bash
pytest -q
```
