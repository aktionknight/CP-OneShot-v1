import os
import json
import csv
import glob
import datetime
from PIL import Image
import numpy as np

try:
    from ml_pipeline.pipeline import run_pipeline
    from ml_pipeline.perception.instruction_parser import InstructionParser
    from ml_pipeline.perception.detector import GroundingDINODetector  
    from ml_pipeline.perception.segmenter import SAM2Segmenter
    from ml_pipeline.scene.pointcloud_utils import rgbd_to_pointcloud, preprocess_pointcloud
    from ml_pipeline.scene.pose_estimator import estimate_pose
    from ml_pipeline.grasp.grasp_generator import generate_grasps
    from ml_pipeline.grasp.semantic_scorer import score_grasps
    from ml_pipeline.confidence.confidence_gate import evaluate_confidence
except ImportError:
    # Dummy imports for testing or if ml_pipeline is not fully implemented
    pass

def load_scene_data(scene_dir):
    """Load all necessary data for a scene."""
    rgb_path = os.path.join(scene_dir, 'rgb.png')
    depth_path = os.path.join(scene_dir, 'depth.npy')
    intrinsics_path = os.path.join(scene_dir, 'camera_intrinsics.json')
    manifest_path = os.path.join(scene_dir, 'scene_manifest.json')
    
    if not all(os.path.exists(p) for p in [rgb_path, depth_path, intrinsics_path, manifest_path]):
        raise FileNotFoundError(f"Missing required files in {scene_dir}")
        
    image = Image.open(rgb_path).convert("RGB")
    depth = np.load(depth_path)
    with open(intrinsics_path, 'r') as f:
        intrinsics = json.load(f)
    with open(manifest_path, 'r') as f:
        manifest = json.load(f)
        
    return image, depth, intrinsics, manifest

def generate_report():
    outputs_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'outputs'))
    test_logs_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'test_logs'))
    os.makedirs(test_logs_dir, exist_ok=True)
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    md_path = os.path.join(test_logs_dir, f'metrics_report_{timestamp}.md')
    csv_path = os.path.join(test_logs_dir, f'metrics_report_{timestamp}.csv')
    
    results = []
    
    scene_dirs = sorted(glob.glob(os.path.join(outputs_dir, '*')))
    for scene_dir in scene_dirs:
        if not os.path.isdir(scene_dir):
            continue
            
        scene_name = os.path.basename(scene_dir)
        try:
            image, depth, intrinsics, manifest = load_scene_data(scene_dir)
            instruction = manifest.get('instruction', 'Unknown instruction')
            expected = manifest.get('expected', 'unknown')
            
            try:
                # We try to run the full pipeline
                pipeline_result = run_pipeline(image, depth, intrinsics, instruction)
                
                det_conf = pipeline_result.get('detection_confidence', 0.0)
                pc_points = pipeline_result.get('pointcloud_size', 0)
                top_score = pipeline_result.get('top_grasp_score', 0.0)
                confidence = pipeline_result.get('overall_confidence', 0.0)
                decision = "Accepted" if pipeline_result.get('accepted', False) else "Rejected"
            except Exception as e:
                # Fallback mock values or log error if pipeline fails
                print(f"Pipeline error for {scene_name}: {e}")
                det_conf, pc_points, top_score, confidence, decision = 0.0, 0, 0.0, 0.0, "Error"
                
            results.append({
                'scene': scene_name,
                'instruction': instruction,
                'det_conf': f"{det_conf:.2f}",
                'pc_points': pc_points,
                'top_score': f"{top_score:.2f}",
                'confidence': f"{confidence:.2f}",
                'decision': decision,
                'expected': expected
            })
            
        except Exception as e:
            print(f"Error processing scene {scene_name}: {e}")
            
    # Compute pass/fail
    passed = 0
    total = len(results)
    for r in results:
        if r['expected'].lower() == 'unknown' or r['decision'] == 'Error':
            continue
        if (r['decision'] == 'Accepted' and r['expected'].lower() == 'accepted') or \
           (r['decision'] == 'Rejected' and r['expected'].lower() == 'rejected'):
            passed += 1

    # Write Markdown
    with open(md_path, 'w') as f:
        f.write(f"# LangGrasp Simulation Metrics Report\n")
        f.write(f"Generated: {timestamp}\n\n")
        f.write("| Scene | Instruction | Det. Conf. | PC Points | Top Score | Confidence | Decision | Expected |\n")
        f.write("|-------|-------------|------------|-----------|-----------|------------|----------|----------|\n")
        for r in results:
            f.write(f"| {r['scene']} | {r['instruction']} | {r['det_conf']} | {r['pc_points']} | {r['top_score']} | {r['confidence']} | {r['decision']} | {r['expected']} |\n")
            
        f.write(f"\n**Summary**: {passed}/{total} scenes passed expected outcomes.\n")
        
    # Write CSV
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['scene', 'instruction', 'det_conf', 'pc_points', 'top_score', 'confidence', 'decision', 'expected'])
        writer.writeheader()
        writer.writerows(results)
        
    with open(md_path, 'r') as f:
        print(f.read())
        
    print(f"Reports saved to {test_logs_dir}")

if __name__ == "__main__":
    generate_report()
