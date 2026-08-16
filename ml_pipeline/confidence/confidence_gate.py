from ml_pipeline.interfaces import GraspCandidate, DecisionResult
from typing import List

def evaluate_confidence(grasps: List[GraspCandidate], threshold: float = 0.7) -> DecisionResult:
    if not grasps:
        return DecisionResult(accepted=False, confidence=0.0, reason="No grasps provided.")
    
    sorted_grasps = sorted(grasps, key=lambda g: g.score, reverse=True)
    best_grasp = sorted_grasps[0]
    
    if best_grasp.score >= threshold:
        return DecisionResult(accepted=True, confidence=best_grasp.score, reason="Confidence exceeds threshold.", grasp=best_grasp)
    else:
        return DecisionResult(accepted=False, confidence=best_grasp.score, reason="Confidence below threshold.", grasp=best_grasp)
