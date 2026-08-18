import os
import glob
import json
import argparse
import datetime
import numpy as np
from PIL import Image

from ml_pipeline.perception.vision_language_models import CLIPModel
from ml_pipeline.scene.pointcloud_utils import rgbd_to_pointcloud, preprocess_pointcloud
from ml_pipeline.grasp.grasp_generator import generate_grasps
from ml_pipeline.grasp.semantic_scorer import score_grasps

def run_test_on_scene(scene_dir, log_dir):
    scene_name = os.path.basename(scene_dir)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"test_run_grasp_test_{scene_name}_{timestamp}.log")
    
    with open(log_file, "w") as log:
        def log_print(msg):
            print(msg)
            log.write(msg + "\n")
            
        log_print(f"--- Running Grasp Test on {scene_name} ---")
        
        # Load scene data
        rgb_path = os.path.join(scene_dir, "rgb.png")
        depth_path = os.path.join(scene_dir, "depth.npy")
        intrinsics_path = os.path.join(scene_dir, "camera_intrinsics.json")
        segmap_path = os.path.join(scene_dir, "segmap.npy")
        manifest_path = os.path.join(scene_dir, "scene_manifest.json")
        
        if not all(os.path.exists(p) for p in [rgb_path, depth_path, intrinsics_path, segmap_path]):
            log_print(f"Skipping {scene_name}, missing data.")
            return
            
        rgb = np.array(Image.open(rgb_path))
        depth = np.load(depth_path)
        segmap = np.load(segmap_path)
        target_mask = (segmap == 1)
        
        with open(intrinsics_path, "r") as f:
            K = np.array(json.load(f)["K"])
            
        instruction = ""
        if os.path.exists(manifest_path):
            with open(manifest_path, "r") as f:
                instruction = json.load(f).get("instruction", "grasp the object")
                
        clip_model = CLIPModel()
        text_emb = clip_model.encode_text(instruction)
        
        points, _ = rgbd_to_pointcloud(rgb, depth, K, mask=target_mask)
        pc = preprocess_pointcloud(points, voxel_size=0.005)
        
        candidates = generate_grasps(pc, num_candidates=10)
        valid_candidates = []
        for c in candidates:
            width_valid = 0.01 <= c.gripper_width <= 0.08
            z_valid = c.grasp_pose[2, 3] > 0
            if width_valid and z_valid:
                valid_candidates.append(c)
                
        log_print(f"Generated {len(candidates)} grasps, {len(valid_candidates)} passed basic validation.")
        
        scored = score_grasps(valid_candidates, rgb, text_emb, K, alpha=0.5, beta=0.5, clip_model=clip_model)
        
        log_print("Top 5 candidates:")
        for i, c in enumerate(scored[:5]):
            log_print(f" Rank {i+1}: Score={c.score:.3f} (Geo={c.g_geometric:.3f}, Sem={c.g_semantic:.3f})")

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
