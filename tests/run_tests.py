import os
import sys
import datetime
import numpy as np
from ml_pipeline.pipeline import run_pipeline

def run_test_case(test_id, instruction, rgb, depth):
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = f"test_logs/test_{test_id}_{timestamp}.log"
    
    # Redirect stdout to capture pipeline prints
    original_stdout = sys.stdout
    with open(log_file, "w", encoding="utf-8") as f:
        sys.stdout = f
        try:
            print(f"--- Running Test Case: {test_id} ---")
            print(f"Instruction: {instruction}")
            print(f"Timestamp: {timestamp}")
            print("-" * 50)
            
            result = run_pipeline(instruction, rgb, depth)
            
            print("\n--- Test Results ---")
            print(f"Decision Accepted: {result.accepted}")
            print(f"Confidence: {result.confidence:.2f}")
            print(f"Reason: {result.reason}")
            
            if result.accepted and result.grasp:
                print("\nSelected Best Grasp:")
                print("Pose Matrix (4x4):\n", result.grasp.grasp_pose)
                print(f"Gripper Width: {result.grasp.gripper_width * 1000:.1f} mm")
                print(f"G_geometric: {result.grasp.g_geometric:.2f}, G_semantic: {result.grasp.g_semantic:.2f}, Combined Score: {result.grasp.score:.2f}")
            else:
                print("\nNo grasp accepted.")
        except Exception as e:
            print(f"\nError during pipeline execution: {e}")
        finally:
            # Restore stdout
            sys.stdout = original_stdout
            
    print(f"Test '{test_id}' completed. Log saved to {log_file}")

def main():
    h, w = 480, 640
    
    # Test Case 1: Simple object (red apple)
    rgb1 = np.zeros((h, w, 3), dtype=np.uint8)
    rgb1[200:280, 280:360] = [220, 50, 50]  # Red object
    depth1 = np.ones((h, w), dtype=np.float32) * 1.2
    depth1[200:280, 280:360] = 0.8
    run_test_case("simple_red_apple", "Pick up the red apple carefully", rgb1, depth1)
    
    # Test Case 2: Object out of reach (too far)
    rgb2 = np.zeros((h, w, 3), dtype=np.uint8)
    rgb2[100:150, 100:150] = [50, 220, 50]  # Green object
    depth2 = np.ones((h, w), dtype=np.float32) * 2.0  # Background
    depth2[100:150, 100:150] = 1.9  # Object is far away
    run_test_case("far_green_block", "Pick up the green block", rgb2, depth2)

if __name__ == "__main__":
    if not os.path.exists("test_logs"):
        os.makedirs("test_logs")
    main()
