import numpy as np
from typing import List, Optional
from ml_pipeline.interfaces import GraspCandidate, DecisionResult

def evaluate_confidence(
    grasps: List[GraspCandidate],
    detection_confidence: float = 0.9,
    depth_image: Optional[np.ndarray] = None,
    mask: Optional[np.ndarray] = None,
    threshold: float = 0.6,
    w1: float = 0.25,  # Detection weight
    w2: float = 0.25,  # Depth validity weight
    w3: float = 0.25,  # Grasp consistency weight
    w4: float = 0.25   # Grasp score weight
) -> DecisionResult:
    """
    Computes overall pipeline confidence using the multi-signal formulation:
    Confidence = w1 * C_detection + w2 * C_depth + w3 * C_grasp_consistency + w4 * Score.
    Thresholds the resulting confidence to accept or reject the execution.
    """
    if not grasps:
        return DecisionResult(
            accepted=False,
            confidence=0.0,
            reason="No grasp candidates were generated."
        )

    # 1. Detection Confidence (C_detection)
    c_det = float(np.clip(detection_confidence, 0.0, 1.0))

    # 2. Depth Quality (C_depth)
    if depth_image is not None and mask is not None and np.sum(mask > 0) > 0:
        mask_pixels = depth_image[mask > 0]
        valid_depth_pixels = (mask_pixels > 0.05) & (mask_pixels < 3.0) & ~np.isnan(mask_pixels)
        c_depth = float(np.sum(valid_depth_pixels) / len(mask_pixels))
    else:
        c_depth = 0.85  # Default baseline if depth map is not explicitly evaluated

    # 3. Grasp Consistency (C_grasp_consistency)
    top_k = grasps[:min(5, len(grasps))]
    if len(top_k) >= 2:
        positions = np.array([g.grasp_pose[:3, 3] for g in top_k])
        pos_variance = float(np.mean(np.var(positions, axis=0)))
        # Normalize variance: variance < 0.01 m^2 yields high consistency
        c_consistency = float(np.clip(1.0 - (pos_variance / 0.02), 0.0, 1.0))
    else:
        c_consistency = 0.8

    # 4. Top Grasp Score (Score)
    sorted_grasps = sorted(grasps, key=lambda g: g.score, reverse=True)
    best_grasp = sorted_grasps[0]
    top_score = float(best_grasp.score)

    # Combined Weighted Confidence
    weights_sum = w1 + w2 + w3 + w4
    if weights_sum <= 0:
        weights_sum = 1.0
    total_confidence = float(np.clip((w1 * c_det + w2 * c_depth + w3 * c_consistency + w4 * top_score) / weights_sum, 0.0, 1.0))

    # Decision Logic
    if total_confidence >= threshold:
        return DecisionResult(
            accepted=True,
            confidence=total_confidence,
            reason=f"High confidence ({total_confidence:.2f} >= {threshold:.2f}). Ready for execution.",
            grasp=best_grasp
        )
    else:
        # Determine lowest contributing component for failure attribution
        component_scores = {
            "low detection confidence": c_det,
            "poor depth sensor quality/occlusion": c_depth,
            "inconsistent grasp distribution": c_consistency,
            "low grasp semantic/geometric score": top_score
        }
        lowest_factor = min(component_scores, key=component_scores.get)
        
        return DecisionResult(
            accepted=False,
            confidence=total_confidence,
            reason=f"Confidence below threshold ({total_confidence:.2f} < {threshold:.2f}) due to {lowest_factor}.",
            grasp=best_grasp
        )

