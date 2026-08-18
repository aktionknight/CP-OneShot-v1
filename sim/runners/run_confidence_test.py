import os
import glob
import json
import argparse
import datetime
import numpy as np
from PIL import Image

from ml_pipeline.perception.instruction_parser import InstructionParser
from ml_pipeline.perception.vision_language_models import CLIPModel
from ml_pipeline.perception.detector import GroundingDINODetector
from ml_pipeline.perception.segmenter import SAM2Segmenter
from ml_pipeline.scene.pointcloud_utils import rgbd_to_pointcloud, preprocess_pointcloud
from ml_pipeline.grasp.grasp_generator import generate_grasps
from ml_pipeline.grasp.semantic_scorer import score_grasps
from ml_pipeline.confidence.confidence_gate import evaluate_confidence

def run_test_on_scene(scene_dir, log_dir):
    scene_name = os.path.basename(scene_dir)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"test_run_confidence_test_{scene_name}_{timestamp}.log")
    
    result_dict = {"scene": scene_name, "accepted": False, "confidence": 0.0, "reason": ""}
    
    with open(log_file, "w") as log:
        def log_print(msg):
            print(msg)
            log.write(msg + "\n")
            
        log_print(f"--- Running Confidence Test on {scene_name} ---")
        
        try:
            rgb_path = os.path.join(scene_dir, "rgb.png")
            depth_path = os.path.join(scene_dir, "depth.npy")
            intrinsics_path = os.path.join(scene_dir, "camera_intrinsics.json")
            manifest_path = os.path.join(scene_dir, "scene_manifest.json")
            
            rgb = np.array(Image.open(rgb_path))
            depth = np.load(depth_path)
            with open(intrinsics_path, "r") as f:
                K = np.array(json.load(f)["K"])
            with open(manifest_path, "r") as f:
                manifest = json.load(f)
                
            expected_outcome = manifest.get("expected_outcome", True)
            instruction = manifest.get("instruction", "grasp object")
            
            parser = InstructionParser()
            parsed_task = parser.parse(instruction)
            
            detector = GroundingDINODetector()
            detections = detector.detect(rgb, parsed_task)
            if not detections:
                raise Exception("No detections")
            
            best_det = sorted(detections, key=lambda x: x['confidence'], reverse=True)[0]
            
            segmenter = SAM2Segmenter()
            masks = segmenter.segment(rgb, [best_det['bbox']], depth)
            mask = masks[0] if masks else (np.zeros_like(depth, dtype=bool))
            
            points, _ = rgbd_to_pointcloud(rgb, depth, K, mask=mask)
            pc = preprocess_pointcloud(points, voxel_size=0.005)
            
            grasps = generate_grasps(pc, num_candidates=10)
            
            clip_model = CLIPModel()
            text_emb = clip_model.encode_text(instruction)
            scored = score_grasps(grasps, rgb, text_emb, K, alpha=0.5, beta=0.5, clip_model=clip_model)
            
            result = evaluate_confidence(scored, best_det['confidence'], depth, mask, threshold=0.6)
            
            log_print(f"Expected Accepted: {expected_outcome}")
            log_print(f"Actual Decision Accepted: {result.accepted}")
            log_print(f"Confidence: {result.confidence:.3f}")
            log_print(f"Reason: {result.reason}")
            
            result_dict.update({"accepted": result.accepted, "confidence": result.confidence, "reason": result.reason, "expected": expected_outcome})
            
        except Exception as e:
            log_print(f"Pipeline error: {str(e)}")
            result_dict["reason"] = str(e)
            
    return result_dict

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
        
    results = []
    for scene in scenes:
        if os.path.isdir(scene):
            res = run_test_on_scene(scene, log_dir)
            results.append(res)
            
    print("\n--- Summary Table ---")
    for r in results:
        match = (r['accepted'] == r.get('expected', True))
        print(f"Scene: {r['scene']:20s} | Exp: {r.get('expected', True)} | Act: {r['accepted']} | Match: {match} | Conf: {r['confidence']:.3f} | {r['reason']}")
