from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np

@dataclass
class ParsedTask:
    target_object_description: str
    action: str
    constraints: List[str] = field(default_factory=list)
    priority: int = 1
    target_part: Optional[str] = None
    avoid_part: Optional[str] = None

@dataclass
class GraspCandidate:
    grasp_pose: np.ndarray  # 4x4 homogenous matrix representing pose
    gripper_width: float
    g_geometric: float
    g_semantic: float = 0.0
    score: float = 0.0

@dataclass
class DecisionResult:
    accepted: bool
    confidence: float
    reason: str
    grasp: Optional[GraspCandidate] = None
