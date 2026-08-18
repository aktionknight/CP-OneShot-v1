import os
import sys
import glob
import argparse
import datetime
import json
import numpy as np
from PIL import Image

sys.path.append(os.path.abspath("."))
from ml_pipeline.pipeline import run_pipeline


def run_test_on_scene(scene_dir, log_dir, confidence_threshold):
    scene_name = os.path.basename(scene_dir)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"test_run_full_pipeline_{scene_name}_{timestamp}.log")
    
    result_summary = {"scene": scene_name}
    
    with open(log_file, "w") as log:
        def log_print(msg):
            print(msg)
            log.write(msg + "\n")
            
        log_print(f"{'='*60}")
        log_print(f"  FULL PIPELINE TEST: {scene_name}")
        log_print(f"  Timestamp: {timestamp}")
        log_print(f"  Confidence Threshold: {confidence_threshold}")
        log_print(f"{'='*60}")
        
        rgb_path = os.path.join(scene_dir, "rgb.png")
        depth_path = os.path.join(scene_dir, "depth.npy")
        manifest_path = os.path.join(scene_dir, "scene_manifest.json")
        
        if not os.path.exists(manifest_path):
            log_print("ERROR: Missing scene manifest.")
            result_summary["status"] = "ERROR"
            return result_summary
            
        with open(manifest_path, "r") as f:
            manifest = json.load(f)
        
        instruction = manifest.get("instruction", "grasp the object")
        expected = manifest.get("expected", {})
        expected_decision = expected.get("decision", "unknown")
        expected_reason = expected.get("failure_reason", "")
        degradation = manifest.get("degradation", "none")
        
        log_print(f"\nInstruction: \"{instruction}\"")
        log_print(f"Degradation: {degradation}")
        log_print(f"Expected Decision: {expected_decision}")
        if expected_reason:
            log_print(f"Expected Failure Reason: {expected_reason}")
        log_print("")
            
        rgb = np.array(Image.open(rgb_path))
        depth = np.load(depth_path)
        
        try:
            result = run_pipeline(instruction, rgb, depth, confidence_threshold=confidence_threshold)
            
            actual_decision = "accepted" if result.accepted else "rejected"
            decision_match = actual_decision == expected_decision if expected_decision != "unknown" else None
            
            log_print(f"\n{'-'*40}")
            log_print(f"  RESULTS")
            log_print(f"{'-'*40}")
            log_print(f"Decision:   {actual_decision.upper()}")
            log_print(f"Confidence: {result.confidence:.3f}")
            log_print(f"Reason:     {result.reason}")
            if result.grasp:
                log_print(f"Top Score:  {result.grasp.score:.3f}")
                log_print(f"  G_geometric: {result.grasp.g_geometric:.3f}")
                log_print(f"  G_semantic:  {result.grasp.g_semantic:.3f}")
                log_print(f"  Width:       {result.grasp.gripper_width * 1000:.1f} mm")
            
            if decision_match is not None:
                status = "PASS" if decision_match else "FAIL"
                log_print(f"\nExpected: {expected_decision} | Got: {actual_decision} -> [{status}]")
            
            result_summary.update({
                "instruction": instruction,
                "degradation": degradation,
                "confidence": result.confidence,
                "decision": actual_decision,
                "expected": expected_decision,
                "match": "PASS" if decision_match else ("FAIL" if decision_match is not None else "N/A"),
                "reason": result.reason,
                "top_score": result.grasp.score if result.grasp else 0.0,
                "status": "OK"
            })
        except Exception as e:
            log_print(f"\nPipeline error: {str(e)}")
            result_summary["status"] = "ERROR"
            result_summary["reason"] = str(e)
    
    return result_summary


def print_summary_table(results):
    """Print a formatted summary table of all test results."""
    print(f"\n{'='*100}")
    print(f"  SUMMARY TABLE (all scenes)")
    print(f"{'='*100}")
    header = f"{'Scene':<18} {'Degradation':<15} {'Confidence':>10} {'Decision':<10} {'Expected':<10} {'Status':<6} {'Top Score':>10}"
    print(header)
    print("-" * 100)
    
    pass_count = 0
    fail_count = 0
    for r in results:
        scene = r.get("scene", "?")
        deg = r.get("degradation", "none")
        conf = r.get("confidence", 0.0)
        dec = r.get("decision", "?")
        exp = r.get("expected", "?")
        match = r.get("match", "N/A")
        score = r.get("top_score", 0.0)
        
        if match == "PASS":
            pass_count += 1
        elif match == "FAIL":
            fail_count += 1
        
        print(f"{scene:<18} {deg:<15} {conf:>10.3f} {dec:<10} {exp:<10} {match:<6} {score:>10.3f}")
    
    print("-" * 100)
    total = pass_count + fail_count
    print(f"Results: {pass_count}/{total} passed" + (f", {fail_count} failed" if fail_count else " (all passed)"))
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full LangGrasp pipeline on simulation scenes")
    parser.add_argument("--scene", type=str, default=None, help="Scene name to test")
    parser.add_argument("--all", action="store_true", help="Run all scenes (default if no --scene)")
    parser.add_argument("--threshold", type=float, default=0.75,
                        help="Confidence threshold for accept/reject (default: 0.75)")
    args = parser.parse_args()
    
    outputs_dir = "sim/outputs"
    log_dir = "test_logs"
    os.makedirs(log_dir, exist_ok=True)
    
    if args.scene and not args.all:
        scenes = [os.path.join(outputs_dir, args.scene)]
    else:
        scenes = sorted(glob.glob(os.path.join(outputs_dir, "*")))
    
    results = []
    for scene in scenes:
        if os.path.isdir(scene):
            r = run_test_on_scene(scene, log_dir, args.threshold)
            results.append(r)
    
    print_summary_table(results)
