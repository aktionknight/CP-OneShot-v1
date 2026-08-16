import numpy as np
from typing import List, Optional, Union
from ml_pipeline.interfaces import GraspCandidate
from ml_pipeline.perception.vision_language_models import CLIPModel

def score_grasps(
    grasps: List[GraspCandidate],
    image: np.ndarray,
    text_query: Union[str, np.ndarray],
    intrinsic_matrix: Optional[np.ndarray] = None,
    alpha: float = 0.5,
    beta: float = 0.5,
    clip_model: Optional[CLIPModel] = None
) -> List[GraspCandidate]:
    """
    Scores grasp candidates semantically using local CLIP image crops and fused scoring:
    Score = alpha * G_geometric + beta * G_semantic.
    """
    if not grasps:
        return []

    if clip_model is None:
        clip_model = CLIPModel()

    # Obtain text embedding (either directly passed or encoded from query string)
    if isinstance(text_query, str):
        text_emb = clip_model.encode_text(text_query)
    else:
        text_emb = text_query

    height, width = image.shape[:2]
    
    # Default camera intrinsics if not passed
    if intrinsic_matrix is None:
        fx = fy = max(height, width) * 1.0
        cx, cy = width / 2.0, height / 2.0
    else:
        fx, fy = intrinsic_matrix[0, 0], intrinsic_matrix[1, 1]
        cx, cy = intrinsic_matrix[0, 2], intrinsic_matrix[1, 2]

    for idx, grasp in enumerate(grasps):
        # Extract 3D contact position from grasp pose translation
        pos = grasp.grasp_pose[:3, 3]
        x, y, z = pos[0], pos[1], pos[2]

        if z > 0.05:
            u = int(fx * x / z + cx)
            v = int(fy * y / z + cy)
        else:
            # Fallback to image center if z is invalid
            u, v = int(cx), int(cy)

        # Compute crop size scaled by gripper width and distance
        crop_radius = int(max(16, min(width, height) * 0.1))
        x_min = max(0, u - crop_radius)
        y_min = max(0, v - crop_radius)
        x_max = min(width, u + crop_radius)
        y_max = min(height, v + crop_radius)

        if x_max > x_min and y_max > y_min:
            crop = image[y_min:y_max, x_min:x_max]
            crop_emb = clip_model.encode_image(crop)
            g_semantic = clip_model.compute_similarity(crop_emb, text_emb)
        else:
            g_semantic = 0.5

        grasp.g_semantic = float(g_semantic)
        grasp.score = float(np.clip(alpha * grasp.g_geometric + beta * grasp.g_semantic, 0.0, 1.0))

    # Sort in descending order of combined score
    grasps.sort(key=lambda g: g.score, reverse=True)
    return grasps

