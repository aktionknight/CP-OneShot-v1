import os
import glob
import json
import argparse
import datetime
import numpy as np
from PIL import Image

from ml_pipeline.scene.pointcloud_utils import rgbd_to_pointcloud, preprocess_pointcloud
from ml_pipeline.scene.pose_estimator import estimate_pose

def rotation_error_deg(R_est, R_gt):
    R_diff = R_est @ R_gt.T
    trace = np.clip(np.trace(R_diff), -1.0, 3.0)
    angle = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
    return np.degrees(angle)

def run_test_on_scene(scene_dir, log_dir):
    scene_name = os.path.basename(scene_dir)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"test_run_scene_test_{scene_name}_{timestamp}.log")
    
    with open(log_file, "w") as log:
        def log_print(msg):
            print(msg)
            log.write(msg + "\n")
            
        log_print(f"--- Running Scene Test on {scene_name} ---")
        
        # Load scene data
        rgb_path = os.path.join(scene_dir, "rgb.png")
        depth_path = os.path.join(scene_dir, "depth.npy")
        intrinsics_path = os.path.join(scene_dir, "camera_intrinsics.json")
        segmap_path = os.path.join(scene_dir, "segmap.npy")
        gt_pose_path = os.path.join(scene_dir, "gt_pose.json")
        
        if not all(os.path.exists(p) for p in [rgb_path, depth_path, intrinsics_path, segmap_path, gt_pose_path]):
            log_print(f"Skipping {scene_name}, missing required scene data files.")
            return
            
        rgb = np.array(Image.open(rgb_path))
        depth = np.load(depth_path)
        segmap = np.load(segmap_path)
        
        with open(intrinsics_path, "r") as f:
            K = np.array(json.load(f)["K"])
            
        with open(gt_pose_path, "r") as f:
            gt_pose = np.array(json.load(f)["pose"])
            
        # Target is instance 1 for test
        target_mask = (segmap == 1)
        
        points, colors = rgbd_to_pointcloud(rgb, depth, K, mask=target_mask)
        filtered_pc = preprocess_pointcloud(points, voxel_size=0.005)
        
        if len(filtered_pc) == 0:
            log_print("FAIL: Point cloud is empty after filtering.")
            return
            
        pose_4x4 = estimate_pose(filtered_pc)
        
        pos_est = pose_4x4[:3, 3]
        pos_gt = gt_pose[:3, 3]
        pos_error_cm = np.linalg.norm(pos_est - pos_gt) * 100
        
        R_est = pose_4x4[:3, :3]
        R_gt = gt_pose[:3, :3]
        rot_error_deg = rotation_error_deg(R_est, R_gt)
        
        log_print(f"Position Error: {pos_error_cm:.2f} cm - {'PASS' if pos_error_cm < 5 else 'FAIL'}")
        log_print(f"Rotation Error: {rot_error_deg:.2f} deg - {'PASS' if rot_error_deg < 15 else 'FAIL'}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=str, default=None, help="Scene name to test")
    args = parser.parse_args()
    
    outputs_dir = "sim/outputs"
    log_dir = "test_logs"
    os.makedirs(log_dir, exist_ok=True)
    
    if args.scene:
        scenes = [os.path.join(outputs_dir, args.scene)]
    else:
        scenes = glob.glob(os.path.join(outputs_dir, "*"))
        
    for scene in scenes:
        if os.path.isdir(scene):
            run_test_on_scene(scene, log_dir)
