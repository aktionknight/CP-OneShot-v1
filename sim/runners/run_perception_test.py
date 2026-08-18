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

def compute_iou_bbox(box_a, box_b):
    """Compute IoU between two [x1,y1,x2,y2] boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0

def run_test_on_scene(scene_dir, log_dir):
    scene_name = os.path.basename(scene_dir)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"test_run_perception_test_{scene_name}_{timestamp}.log")
    
    with open(log_file, "w") as log:
        def log_print(msg):
            print(msg)
            log.write(msg + "\n")
        
        log_print(f"--- Running Perception Test on {scene_name} ---")
        
        # Load scene data
        rgb_path = os.path.join(scene_dir, "rgb.png")
        depth_path = os.path.join(scene_dir, "depth.npy")
        manifest_path = os.path.join(scene_dir, "scene_manifest.json")
        segmap_path = os.path.join(scene_dir, "segmap.npy")
        
        if not os.path.exists(manifest_path):
            log_print(f"Skipping {scene_name}, no scene_manifest.json found.")
            return
            
        with open(manifest_path, "r") as f:
            manifest = json.load(f)
            
        rgb = np.array(Image.open(rgb_path))
        depth = np.load(depth_path)
        gt_segmap = np.load(segmap_path) if os.path.exists(segmap_path) else None
        
        instruction = manifest.get("instruction", "")
        gt_bbox = manifest.get("gt_bbox", None)
        gt_target_object = manifest.get("target_object", "")
        
        # 1. Parse instruction
        parser = InstructionParser()
        parsed_task = parser.parse(instruction)
        
        log_print(f"Instruction: {instruction}")
        log_print(f"Parsed Target: {parsed_task.target_object_description}")
        
        target_match = gt_target_object.lower() in parsed_task.target_object_description.lower() if gt_target_object else False
        log_print(f"Target Parsed Successfully: {target_match}")
        
        # 2. Detect Object
        detector = GroundingDINODetector()
        detections = detector.detect(rgb, parsed_task)
        
        if not detections:
            log_print("FAIL: No detections found.")
            return
            
        best_det = sorted(detections, key=lambda x: x['confidence'], reverse=True)[0]
        pred_bbox = best_det['bbox']
        
        bbox_iou = compute_iou_bbox(pred_bbox, gt_bbox) if gt_bbox else 0.0
        log_print(f"Detected BBox: {pred_bbox} (conf: {best_det['confidence']})")
        log_print(f"GT BBox: {gt_bbox}")
        log_print(f"BBox IoU: {bbox_iou:.4f} - {'PASS' if bbox_iou >= 0.8 else 'FAIL'}")
        
        # 3. Segment Object
        segmenter = SAM2Segmenter()
        masks = segmenter.segment(rgb, [pred_bbox], depth)
        
        if masks and gt_segmap is not None:
            pred_mask = masks[0]
            target_mask_gt = (gt_segmap == manifest.get("target_instance_id", 1))
            intersection = np.logical_and(pred_mask, target_mask_gt).sum()
            union = np.logical_or(pred_mask, target_mask_gt).sum()
            mask_iou = intersection / union if union > 0 else 0.0
            log_print(f"Mask IoU: {mask_iou:.4f} - {'PASS' if mask_iou >= 0.8 else 'FAIL'}")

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
