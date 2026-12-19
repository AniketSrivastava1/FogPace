"""Hard-constraint roster assignment with Hungarian optimization and baseline."""
from __future__ import annotations
from copy import deepcopy
from typing import Any
import numpy as np
from scipy.optimize import linear_sum_assignment


_INFEASIBLE = 1e6


def _eligible(officer: dict, slot: dict, min_fitness: float) -> bool:
    if not officer.get("available", True): return False
    if float(officer.get("fitness", 100)) < min_fitness: return False
    if officer.get("available_slots") is not None and slot.get("slot_id") not in officer["available_slots"]:
        return False
    required = set(slot.get("required_skills", []))
    skills = set(officer.get("skills", []))
    if not required.issubset(skills): return False
    if float(slot.get("duration_hours", 4)) > float(officer.get("max_shift_hours", 12)):
        return False
    return True


def _cost(officer: dict, slot: dict) -> float:
    fitness = float(officer.get("fitness", 75))
    distance = float(officer.get("distance_km", 0))
    previous = float(officer.get("recent_assignments", 0))
    hazard = float(slot.get("hazard_score", 0))
    # Prefer fit, nearby officers; modestly distribute repeated assignments.
    return (100 - fitness) * 1.2 + distance * 1.5 + previous * 4 - hazard * .03


def optimize_roster(officers: list[dict[str, Any]], slots: list[dict[str, Any]],
                    min_fitness: float = 50, unfilled_penalty: float = 500) -> dict[str, Any]:
    """Assign each slot to at most one officer and each officer to at most one slot.

    Hard constraints: availability, fitness threshold, skills, and max shift length.
    A slot remains unfilled rather than violating a hard constraint.
    """
    if not slots: return {"assignments": [], "unfilled_slots": [], "objective_cost": 0.0}
    if not officers:
        return {"assignments": [], "unfilled_slots": [s.get("slot_id") for s in slots],
                "objective_cost": 0.0}
    # One dummy column per slot guarantees a feasible assignment even when understaffed.
    matrix = np.full((len(slots), len(officers) + len(slots)), _INFEASIBLE, dtype=float)
    for i, slot in enumerate(slots):
        for j, officer in enumerate(officers):
            if _eligible(officer, slot, min_fitness): matrix[i, j] = _cost(officer, slot)
        matrix[i, len(officers) + i] = float(unfilled_penalty)
    row_idx, col_idx = linear_sum_assignment(matrix)
    assignments, unfilled = [], []
    total = 0.0
    for i, j in zip(row_idx, col_idx):
        slot = slots[i]
        if j >= len(officers) or matrix[i, j] >= _INFEASIBLE:
            unfilled.append(slot.get("slot_id"))
            continue
        officer = officers[j]
        assignments.append({"slot_id": slot.get("slot_id"), "junction_id": slot.get("junction_id"),
                            "officer_id": officer.get("officer_id"),
                            "hazard_score": slot.get("hazard_score", 0),
                            "assignment_cost": round(float(matrix[i, j]), 3)})
        total += float(matrix[i, j])
    return {"assignments": assignments, "unfilled_slots": unfilled,
            "objective_cost": round(total, 3), "algorithm": "hungarian"}


def round_robin_roster(officers: list[dict[str, Any]], slots: list[dict[str, Any]],
                       min_fitness: float = 50) -> dict[str, Any]:
    """Simple deterministic baseline using input order and the same hard constraints."""
    assignments, unfilled, used = [], [], set()
    for slot in slots:
        chosen = next((o for o in officers if o.get("officer_id") not in used
                       and _eligible(o, slot, min_fitness)), None)
        if chosen is None:
            unfilled.append(slot.get("slot_id")); continue
        used.add(chosen.get("officer_id"))
        assignments.append({"slot_id": slot.get("slot_id"), "junction_id": slot.get("junction_id"),
                            "officer_id": chosen.get("officer_id"),
                            "hazard_score": slot.get("hazard_score", 0)})
    return {"assignments": assignments, "unfilled_slots": unfilled, "algorithm": "round_robin"}


def stability_test(officers: list[dict[str, Any]], slots: list[dict[str, Any]],
                   perturbation: float = .20, min_fitness: float = 50) -> dict[str, Any]:
    """Measure assignment overlap after +/- perturbing slot hazard scores."""
    if not 0 <= perturbation <= 1: raise ValueError("perturbation must be between 0 and 1")
    base = optimize_roster(officers, slots, min_fitness)
    base_map = {a["slot_id"]: a["officer_id"] for a in base["assignments"]}
    results = []
    for factor in (1 - perturbation, 1 + perturbation):
        changed = deepcopy(slots)
        for slot in changed:
            slot["hazard_score"] = max(0, min(100, float(slot.get("hazard_score", 0)) * factor))
        run = optimize_roster(officers, changed, min_fitness)
        changed_map = {a["slot_id"]: a["officer_id"] for a in run["assignments"]}
        common = set(base_map) | set(changed_map)
        overlap = sum(base_map.get(k) == changed_map.get(k) for k in common) / max(1, len(common))
        results.append({"factor": factor, "assignment_stability": round(overlap, 4),
                        "assignments": run["assignments"], "unfilled_slots": run["unfilled_slots"]})
    return {"perturbation": perturbation, "baseline_assignments": base["assignments"],
            "scenarios": results,
            "mean_assignment_stability": round(sum(x["assignment_stability"] for x in results) / 2, 4)}
