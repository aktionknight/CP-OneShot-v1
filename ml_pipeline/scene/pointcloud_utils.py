import numpy as np
from typing import Optional, Tuple

def rgbd_to_pointcloud(
    rgb: np.ndarray,
    depth: np.ndarray,
    intrinsic_matrix: np.ndarray,
    mask: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Converts an RGB-D frame and camera intrinsics K into a 3D point cloud and corresponding colors.
    If a binary mask is provided, only pixels inside the mask are backprojected.
    
    Args:
        rgb: (H, W, 3) uint8 or float RGB image.
        depth: (H, W) float32 depth map in meters.
        intrinsic_matrix: (3, 3) camera intrinsic matrix [fx, 0, cx; 0, fy, cy; 0, 0, 1].
        mask: Optional (H, W) binary mask.
        
    Returns:
        points: (N, 3) float32 array of XYZ coordinates.
        colors: (N, 3) float32 array of normalized RGB colors in [0, 1].
    """
    height, width = depth.shape[:2]
    fx, fy = intrinsic_matrix[0, 0], intrinsic_matrix[1, 1]
    cx, cy = intrinsic_matrix[0, 2], intrinsic_matrix[1, 2]

    # Valid depth selection
    valid = (depth > 0.05) & (depth < 3.0) & ~np.isnan(depth)
    if mask is not None:
        valid = valid & (mask > 0)

    v_coords, u_coords = np.nonzero(valid)
    if len(v_coords) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

    z = depth[v_coords, u_coords].astype(np.float32)
    x = (u_coords.astype(np.float32) - cx) * z / fx
    y = (v_coords.astype(np.float32) - cy) * z / fy

    points = np.stack([x, y, z], axis=-1)
    
    if rgb.dtype == np.uint8:
        rgb_normalized = rgb.astype(np.float32) / 255.0
    else:
        rgb_normalized = rgb.astype(np.float32)
    colors = rgb_normalized[v_coords, u_coords]

    return points, colors

def preprocess_pointcloud(
    pc: np.ndarray,
    voxel_size: float = 0.005,
    nb_neighbors: int = 20,
    std_ratio: float = 2.0
) -> np.ndarray:
    """
    Preprocesses point cloud with voxel downsampling and statistical outlier removal using Open3D.
    """
    if len(pc) == 0:
        return pc

    try:
        import open3d as o3d
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pc)
        
        # Voxel downsampling
        if voxel_size > 0:
            pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
            
        # Statistical outlier removal
        if len(pcd.points) > nb_neighbors:
            pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
            
        return np.asarray(pcd.points, dtype=np.float32)
    except Exception:
        # Numpy fallback: simple grid downsampling
        if voxel_size > 0 and len(pc) > 0:
            coords = np.round(pc / voxel_size)
            _, unique_indices = np.unique(coords, axis=0, return_index=True)
            return pc[unique_indices]
        return pc

