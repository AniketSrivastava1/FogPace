"""Traffic ML/core engine. Inputs and outputs are plain Python dictionaries."""
from .fusion import fuse_conditions, safe_pace_table
from .forecast import HazardForecaster, train_forecaster, make_synthetic_training_data
from .roster import optimize_roster, round_robin_roster, stability_test

__all__ = [
    "fuse_conditions", "safe_pace_table", "HazardForecaster",
    "train_forecaster", "make_synthetic_training_data", "optimize_roster",
    "round_robin_roster", "stability_test",
]
