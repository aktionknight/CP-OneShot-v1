import numpy as np
from typing import List
from ml_pipeline.interfaces import GraspCandidate

def generate_grasps(pc: np.ndarray) -> List[GraspCandidate]:
    """Stub for AnyGrasp grasp generation."""
    print("Generating grasps using AnyGrasp stub...")
    return [
        GraspCandidate(grasp_pose=np.eye(4), gripper_width=0.05, g_geometric=0.9),
        GraspCandidate(grasp_pose=np.eye(4), gripper_width=0.08, g_geometric=0.75)
    ]
