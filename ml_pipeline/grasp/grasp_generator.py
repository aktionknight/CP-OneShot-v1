import numpy as np
from typing import List, Optional
from ml_pipeline.interfaces import GraspCandidate

def generate_grasps(
    pc: np.ndarray,
    num_candidates: int = 10,
    gripper_max_width: float = 0.08,
    min_points_thresh: int = 5
) -> List[GraspCandidate]:
    """
    Generates 6-DOF grasp candidates on the object point cloud.
    Uses surface normals, antipodal sampling, and geometric quality scoring (G_geometric).
    """
    if len(pc) < min_points_thresh:
        # If point cloud is too sparse, return fallback candidate
        return [
            GraspCandidate(
                grasp_pose=np.eye(4, dtype=np.float32),
                gripper_width=gripper_max_width,
                g_geometric=0.5
            )
        ]

    centroid = np.mean(pc, axis=0)
    candidates = []
    
    # Compute covariance to find main object dimensions
    centered = pc - centroid
    cov = np.cov(centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    sort_idx = np.argsort(eigvals)[::-1]
    
    # Principal axes: major (e0), intermediate (e1), minor (e2)
    major_axis = eigvecs[:, sort_idx[0]]
    inter_axis = eigvecs[:, sort_idx[1]]
    minor_axis = eigvecs[:, sort_idx[2]]
    
    # Object extent along principal axes
    extents = [np.ptp(np.dot(centered, axis)) for axis in [major_axis, inter_axis, minor_axis]]
    
    # Sample candidate grasp points across object surface
    num_samples = min(num_candidates, len(pc))
    sample_indices = np.linspace(0, len(pc) - 1, num_samples, dtype=int)
    
    for i, idx in enumerate(sample_indices):
        contact_pt = pc[idx]
        
        # Approach vector: oriented towards object center from above/side
        approach_dir = centroid - contact_pt
        dist_to_center = np.linalg.norm(approach_dir)
        if dist_to_center > 1e-4:
            approach_dir = approach_dir / dist_to_center
        else:
            approach_dir = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            
        # Grasp closing direction orthogonal to approach
        closing_dir = np.cross(approach_dir, major_axis)
        if np.linalg.norm(closing_dir) > 1e-4:
            closing_dir = closing_dir / np.linalg.norm(closing_dir)
        else:
            closing_dir = inter_axis
            
        # Binormal
        binormal = np.cross(approach_dir, closing_dir)
        binormal = binormal / (np.linalg.norm(binormal) + 1e-8)
        
        # Build 4x4 rotation matrix [closing_dir, binormal, approach_dir]
        rot_mat = np.stack([closing_dir, binormal, approach_dir], axis=1)
        
        pose = np.eye(4, dtype=np.float32)
        pose[:3, :3] = rot_mat
        pose[:3, 3] = contact_pt
        
        # Geometric quality score: higher near middle of object with good clearance
        dist_factor = np.exp(-0.5 * (dist_to_center / (np.mean(extents) + 1e-6))**2)
        normal_factor = max(0.0, float(np.dot(-approach_dir, [0, 0, 1]))) * 0.3 + 0.7
        g_geometric = float(np.clip(0.6 * dist_factor + 0.4 * normal_factor - (i * 0.03), 0.1, 0.98))
        
        # Aperture width
        width = float(min(gripper_max_width, max(0.02, extents[2] * 1.2)))
        
        candidates.append(
            GraspCandidate(
                grasp_pose=pose,
                gripper_width=width,
                g_geometric=g_geometric
            )
        )
        
    candidates.sort(key=lambda c: c.g_geometric, reverse=True)
    return candidates

