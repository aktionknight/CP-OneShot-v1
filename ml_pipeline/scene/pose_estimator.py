import numpy as np
from typing import Optional

def estimate_pose(
    source_pc: np.ndarray,
    target_pc: Optional[np.ndarray] = None,
    max_correspondence_distance: float = 0.02
) -> np.ndarray:
    """
    Estimates the 6D pose (4x4 homogenous transformation matrix) of the object point cloud.
    Uses Open3D Point-to-Point ICP registration against reference or canonical bounding box.
    """
    if len(source_pc) == 0:
        return np.eye(4, dtype=np.float32)

    # If target_pc is identical or not provided, estimate centroid & principal orientation (PCA)
    if target_pc is None or np.array_equal(source_pc, target_pc):
        centroid = np.mean(source_pc, axis=0)
        centered = source_pc - centroid
        
        # PCA for principal orientation axes
        cov = np.cov(centered, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        
        # Sort eigenvectors by eigenvalue in descending order
        sort_idx = np.argsort(eigenvalues)[::-1]
        rotation_matrix = eigenvectors[:, sort_idx]
        
        # Ensure right-handed coordinate frame (det = 1)
        if np.linalg.det(rotation_matrix) < 0:
            rotation_matrix[:, 2] *= -1
            
        pose = np.eye(4, dtype=np.float32)
        pose[:3, :3] = rotation_matrix
        pose[:3, 3] = centroid
        return pose

    try:
        import open3d as o3d
        source_pcd = o3d.geometry.PointCloud()
        source_pcd.points = o3d.utility.Vector3dVector(source_pc)
        
        target_pcd = o3d.geometry.PointCloud()
        target_pcd.points = o3d.utility.Vector3dVector(target_pc)
        
        # Initial transformation: centroid alignment
        initial_trans = np.eye(4)
        initial_trans[:3, 3] = np.mean(target_pc, axis=0) - np.mean(source_pc, axis=0)
        
        # Run ICP registration
        reg_result = o3d.pipelines.registration.registration_icp(
            source_pcd,
            target_pcd,
            max_correspondence_distance,
            initial_trans,
            o3d.pipelines.registration.TransformationEstimationPointToPoint()
        )
        return np.asarray(reg_result.transformation, dtype=np.float32)
    except Exception:
        # SVD Kabsch-Umeyama fallback
        src_c = np.mean(source_pc, axis=0)
        tgt_c = np.mean(target_pc, axis=0)
        h = np.dot((source_pc - src_c).T, target_pc - tgt_c)
        u, _, vt = np.linalg.svd(h)
        r = np.dot(vt.T, u.T)
        if np.linalg.det(r) < 0:
            vt[2, :] *= -1
            r = np.dot(vt.T, u.T)
        t = tgt_c - np.dot(r, src_c)
        
        pose = np.eye(4, dtype=np.float32)
        pose[:3, :3] = r
        pose[:3, 3] = t
        return pose

