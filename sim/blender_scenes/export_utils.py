"""Shared export utilities for BlenderProc scene scripts.

All scene scripts use this module to export rendered data in a consistent format
into sim/outputs/<scene_name>/ so the runner scripts don't need per-scene special-casing.
"""
import os
import json
import numpy as np


def get_output_dir(scene_name: str) -> str:
    """Returns and creates the output directory for a given scene."""
    base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", scene_name)
    os.makedirs(base, exist_ok=True)
    return base


def save_rgb(output_dir: str, rgb_array: np.ndarray):
    """Save RGB image as PNG."""
    from PIL import Image
    img = Image.fromarray(rgb_array.astype(np.uint8))
    img.save(os.path.join(output_dir, "rgb.png"))


def save_depth(output_dir: str, depth_array: np.ndarray):
    """Save depth map as .npy (float32 meters)."""
    np.save(os.path.join(output_dir, "depth.npy"), depth_array.astype(np.float32))


def save_segmap(output_dir: str, segmap_array: np.ndarray):
    """Save instance segmentation map as .npy (int32, 0=background, 1=target, 2+=distractors)."""
    np.save(os.path.join(output_dir, "segmap.npy"), segmap_array.astype(np.int32))


def save_camera_intrinsics(output_dir: str, K: np.ndarray):
    """Save 3x3 camera intrinsic matrix as JSON."""
    data = {
        "fx": float(K[0, 0]),
        "fy": float(K[1, 1]),
        "cx": float(K[0, 2]),
        "cy": float(K[1, 2]),
        "K": K.tolist()
    }
    with open(os.path.join(output_dir, "camera_intrinsics.json"), "w") as f:
        json.dump(data, f, indent=2)


def save_gt_pose(output_dir: str, pose_4x4: np.ndarray, object_name: str = "target"):
    """Save ground-truth 6D pose as JSON."""
    data = {
        "object_name": object_name,
        "pose_4x4": pose_4x4.tolist(),
        "position": pose_4x4[:3, 3].tolist(),
        "rotation_3x3": pose_4x4[:3, :3].tolist()
    }
    with open(os.path.join(output_dir, "gt_pose.json"), "w") as f:
        json.dump(data, f, indent=2)


def save_gt_bbox(output_dir: str, bbox: list, object_name: str = "target"):
    """Save ground-truth 2D bounding box [x_min, y_min, x_max, y_max] as JSON."""
    data = {
        "object_name": object_name,
        "bbox": [float(v) for v in bbox]
    }
    with open(os.path.join(output_dir, "gt_bbox.json"), "w") as f:
        json.dump(data, f, indent=2)


def save_scene_manifest(output_dir: str, manifest: dict):
    """Save scene metadata manifest."""
    with open(os.path.join(output_dir, "scene_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)


def save_gt_grasp_region(output_dir: str, regions: dict):
    """Save ground-truth grasp region mapping (e.g., handle vs blade pixel regions)."""
    with open(os.path.join(output_dir, "gt_grasp_region.json"), "w") as f:
        json.dump(regions, f, indent=2)


def export_full_scene(output_dir: str, rgb: np.ndarray, depth: np.ndarray,
                       segmap: np.ndarray, K: np.ndarray, gt_pose: np.ndarray,
                       gt_bbox: list, manifest: dict, object_name: str = "target",
                       gt_grasp_region: dict = None):
    """One-call export of all standard scene outputs."""
    save_rgb(output_dir, rgb)
    save_depth(output_dir, depth)
    save_segmap(output_dir, segmap)
    save_camera_intrinsics(output_dir, K)
    save_gt_pose(output_dir, gt_pose, object_name)
    save_gt_bbox(output_dir, gt_bbox, object_name)
    save_scene_manifest(output_dir, manifest)
    if gt_grasp_region:
        save_gt_grasp_region(output_dir, gt_grasp_region)
    print(f"Exported scene to {output_dir}")
