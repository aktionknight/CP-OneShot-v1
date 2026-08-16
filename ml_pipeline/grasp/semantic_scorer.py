import numpy as np
from typing import List
from ml_pipeline.interfaces import GraspCandidate

def score_grasps(grasps: List[GraspCandidate], image: np.ndarray, text_query: str) -> List[GraspCandidate]:
    """Stub for CLIP image cropping and semantic scoring."""
    print(f"Scoring grasps semantically with query: '{text_query}'...")
    for idx, grasp in enumerate(grasps):
        grasp.g_semantic = max(0.0, 0.8 - (idx * 0.1))
        grasp.score = (grasp.g_geometric + grasp.g_semantic) / 2.0
    return grasps
