"""Robot-side decision validation and no-motion IK preflight."""

import json

import numpy as np

from ml_pipeline.contracts import DecisionResult, GraspCandidate, SCHEMA_VERSION


def read_decision(path):
    with open(path, encoding="utf-8") as stream:
        payload = json.load(stream)
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported decision schema")
    candidate = payload.pop("best", None)
    if candidate is not None:
        for key in ("position_base", "approach_base"):
            candidate[key] = np.asarray(candidate[key], dtype=float)
            if candidate[key].shape != (3,):
                raise ValueError(f"Invalid {key}")
        candidate = GraspCandidate(**candidate)
    decision = DecisionResult(best=candidate, **payload)
    if type(decision.accepted) is not bool:
        raise ValueError("Expected boolean accepted field")
    if decision.accepted:
        if candidate is None or not decision.n_candidates_raw >= decision.n_candidates_feasible > 0:
            raise ValueError("Accepted decision has no feasible candidate")
        values = np.r_[candidate.position_base, candidate.approach_base, candidate.width_m,
                       candidate.roll_rad, candidate.score, decision.confidence, decision.threshold]
        if (not np.isfinite(values).all()
                or not np.isclose(np.linalg.norm(candidate.approach_base), 1)
                or not candidate.platform_filter()[0] or candidate.reachable is not True
                or not 0 <= decision.threshold <= decision.confidence <= 1
                or not np.isclose(decision.confidence, candidate.score)):
            raise ValueError("Accepted decision has invalid geometry or score")
    return decision


def preflight(decision_path, solve_ik):
    """Call a robot-workspace IK solver for an accepted decision and return its result."""
    decision = read_decision(decision_path)
    if not decision.accepted:
        return None
    grasp = decision.best
    return solve_ik(grasp.position_base, grasp.approach_base, grasp.roll_rad, grasp.width_m)
