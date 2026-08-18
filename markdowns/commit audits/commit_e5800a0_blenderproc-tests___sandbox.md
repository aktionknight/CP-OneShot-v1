# Commit Context: e5800a0

> **Auto-generated** by post-commit hook on 2026-08-18 15:38:51 +0530

---

## Commit Metadata

| Field | Value |
|-------|-------|
| **Hash** | `e5800a07f8af583a5826dc186f94604fd3007205` |
| **Short** | `e5800a0` |
| **Message** | blenderproc-tests + sandbox |
| **Author** | aktionknight <aktionknight@gmail.com> |
| **Date** | 2026-08-18 15:38:51 +0530 |
| **Parent** | `1b8053995e70b7a029b1970dc39bd67b3bc0c7ec` |

## Commit Message

**blenderproc-tests + sandbox**



---

## Files Changed (117 files)

```
 .agents/rules/commit_audit.md                      |   6 +
 .gitignore                                         |   1 +
 markdowns/LangGrasp_Simulation_Phases.md           | 198 +++++++++++++++++++
 .../commit_1b80539_ml_implementation.md            | 154 +++++++++++++++
 ml_pipeline/__pycache__/pipeline.cpython-311.pyc   | Bin 3685 -> 7132 bytes
 .../__pycache__/confidence_gate.cpython-311.pyc    | Bin 1329 -> 4265 bytes
 .../__pycache__/grasp_generator.cpython-311.pyc    | Bin 966 -> 4924 bytes
 .../__pycache__/semantic_scorer.cpython-311.pyc    | Bin 1111 -> 3631 bytes
 .../__pycache__/detector.cpython-311.pyc           | Bin 1604 -> 6078 bytes
 .../__pycache__/instruction_parser.cpython-311.pyc | Bin 1222 -> 2700 bytes
 .../__pycache__/segmenter.cpython-311.pyc          | Bin 2290 -> 6268 bytes
 .../vision_language_models.cpython-311.pyc         | Bin 2281 -> 7250 bytes
 ml_pipeline/perception/detector.py                 |   2 +-
 .../__pycache__/pointcloud_utils.cpython-311.pyc   | Bin 531 -> 4529 bytes
 .../__pycache__/pose_estimator.cpython-311.pyc     | Bin 629 -> 4076 bytes
 output/0.hdf5                                      | Bin 0 -> 220657 bytes
 pipeline_execution.log                             | Bin 0 -> 10052 bytes
 sim/__init__.py                                    |   4 +
 sim/__pycache__/__init__.cpython-311.pyc           | Bin 0 -> 289 bytes
 sim/__pycache__/synthetic_data.cpython-311.pyc     | Bin 0 -> 13797 bytes
 sim/blender_scenes/__init__.py                     |   1 +
 .../__pycache__/__init__.cpython-311.pyc           | Bin 0 -> 171 bytes
 .../__pycache__/export_utils.cpython-311.pyc       | Bin 0 -> 8107 bytes
 sim/blender_scenes/export_utils.py                 |  96 +++++++++
 sim/blender_scenes/scene_basic_pick.py             | 117 +++++++++++
 sim/blender_scenes/scene_low_light.py              | 110 +++++++++++
 sim/blender_scenes/scene_occluded.py               | 120 ++++++++++++
 sim/blender_scenes/scene_semantic_grasp.py         | 122 ++++++++++++
 sim/metrics/__init__.py                            |   1 +
 sim/metrics/report.py                              | 125 ++++++++++++
 sim/outputs/basic_pick/camera_intrinsics.json      |  21 ++
 sim/outputs/basic_pick/depth.npy                   | Bin 0 -> 1228928 bytes
 sim/outputs/basic_pick/gt_bbox.json                |   9 +
 sim/outputs/basic_pick/gt_pose.json                |  34 ++++
 sim/outputs/basic_pick/rgb.png                     | Bin 0 -> 2004 bytes
 sim/outputs/basic_pick/scene_manifest.json         |  12 ++
 sim/outputs/basic_pick/segmap.npy                  | Bin 0 -> 307328 bytes
 sim/outputs/custom_test/0.hdf5                     | Bin 0 -> 607743 bytes
 sim/outputs/custom_test/camera_intrinsics.json     |  23 +++
 sim/outputs/custom_test/depth.npy                  | Bin 0 -> 1048704 bytes
 sim/outputs/custom_test/gt_bbox.json               |   9 +
 sim/outputs/custom_test/gt_pose.json               |  51 +++++
 sim/outputs/custom_test/rgb.png                    | Bin 0 -> 257200 bytes
 sim/outputs/custom_test/scene_manifest.json        |  11 ++
 sim/outputs/custom_test/segmap.npy                 | Bin 0 -> 1048704 bytes
 sim/outputs/depth_dropout/camera_intrinsics.json   |  21 ++
 sim/outputs/depth_dropout/depth.npy                | Bin 0 -> 1228928 bytes
 sim/outputs/depth_dropout/gt_bbox.json             |   9 +
 sim/outputs/depth_dropout/gt_pose.json             |  34 ++++
 sim/outputs/depth_dropout/rgb.png                  | Bin 0 -> 1975 bytes
 sim/outputs/depth_dropout/scene_manifest.json      |  11 ++
 sim/outputs/depth_dropout/segmap.npy               | Bin 0 -> 307328 bytes
 sim/outputs/low_light/camera_intrinsics.json       |  21 ++
 sim/outputs/low_light/depth.npy                    | Bin 0 -> 1228928 bytes
 sim/outputs/low_light/gt_bbox.json                 |   9 +
 sim/outputs/low_light/gt_pose.json                 |  34 ++++
 sim/outputs/low_light/rgb.png                      | Bin 0 -> 554150 bytes
 sim/outputs/low_light/scene_manifest.json          |  11 ++
 sim/outputs/low_light/segmap.npy                   | Bin 0 -> 307328 bytes
 sim/outputs/occluded/camera_intrinsics.json        |  21 ++
 sim/outputs/occluded/depth.npy                     | Bin 0 -> 1228928 bytes
 sim/outputs/occluded/gt_bbox.json                  |   9 +
 sim/outputs/occluded/gt_pose.json                  |  34 ++++
 sim/outputs/occluded/rgb.png                       | Bin 0 -> 1970 bytes
 sim/outputs/occluded/scene_manifest.json           |  11 ++
 sim/outputs/occluded/segmap.npy                    | Bin 0 -> 307328 bytes
 sim/outputs/semantic_grasp/camera_intrinsics.json  |  21 ++
 sim/outputs/semantic_grasp/depth.npy               | Bin 0 -> 1228928 bytes
 sim/outputs/semantic_grasp/gt_bbox.json            |   9 +
 sim/outputs/semantic_grasp/gt_grasp_region.json    |  14 ++
 sim/outputs/semantic_grasp/gt_pose.json            |  34 ++++
 sim/outputs/semantic_grasp/rgb.png                 | Bin 0 -> 1999 bytes
 sim/outputs/semantic_grasp/scene_manifest.json     |  13 ++
 sim/outputs/semantic_grasp/segmap.npy              | Bin 0 -> 307328 bytes
 sim/runners/__init__.py                            |   1 +
 sim/runners/__pycache__/__init__.cpython-311.pyc   | Bin 0 -> 164 bytes
 .../__pycache__/run_full_pipeline.cpython-311.pyc  | Bin 0 -> 9759 bytes
 sim/runners/run_confidence_test.py                 | 109 +++++++++++
 sim/runners/run_custom.py                          | 153 +++++++++++++++
 sim/runners/run_full_pipeline.py                   | 157 +++++++++++++++
 sim/runners/run_grasp_test.py                      |  88 +++++++++
 sim/runners/run_perception_test.py                 | 113 +++++++++++
 sim/runners/run_scene_test.py                      |  90 +++++++++
 sim/scene_configs/basic_pick.yaml                  |  31 +++
 sim/scene_configs/depth_dropout.yaml               |  22 +++
 sim/scene_configs/low_light.yaml                   |  22 +++
 sim/scene_configs/occluded.yaml                    |  28 +++
 sim/scene_configs/semantic_grasp.yaml              |  22 +++
 sim/synthetic_data.py                              | 215 +++++++++++++++++++++
 sim/visualize.py                                   | 102 ++++++++++
 test_logs/test_far_green_block_20260818_143817.log |  25 +++
 test_logs/test_far_green_block_20260818_143819.log |  25 +++
 ...un_full_pipeline_basic_pick_20260818_150250.log |   6 +
 ...un_full_pipeline_basic_pick_20260818_151538.log |   6 +
 ...un_full_pipeline_basic_pick_20260818_152013.log |  12 ++
 ...un_full_pipeline_basic_pick_20260818_152452.log |  23 +++
 ...n_full_pipeline_custom_test_20260818_152536.log |   6 +
 ...n_full_pipeline_custom_test_20260818_153258.log |  23 +++
 ...full_pipeline_depth_dropout_20260818_150400.log |   6 +
 ...full_pipeline_depth_dropout_20260818_151629.log |   6 +
 ...full_pipeline_depth_dropout_20260818_152104.log |  13 ++
 ...full_pipeline_depth_dropout_20260818_152536.log |  24 +++
 ...run_full_pipeline_low_light_20260818_150418.log |   6 +
 ...run_full_pipeline_low_light_20260818_151648.log |   6 +
 ...run_full_pipeline_low_light_20260818_152119.log |  13 ++
 ...run_full_pipeline_low_light_20260818_152556.log |  24 +++
 ..._run_full_pipeline_occluded_20260818_150435.log |   6 +
 ..._run_full_pipeline_occluded_20260818_151704.log |   6 +
 ..._run_full_pipeline_occluded_20260818_152134.log |  13 ++
 ..._run_full_pipeline_occluded_20260818_152614.log |  24 +++
 ...ull_pipeline_semantic_grasp_20260818_150452.log |   6 +
 ...ull_pipeline_semantic_grasp_20260818_151721.log |   6 +
 ...ull_pipeline_semantic_grasp_20260818_152151.log |  12 ++
 ...ull_pipeline_semantic_grasp_20260818_152630.log |  21 ++
 .../test_simple_red_apple_20260818_143125.log      |  25 +++
 .../test_simple_red_apple_20260818_143259.log      |  25 +++
 tests/run_tests.py                                 |  63 ++++++
 117 files changed, 3126 insertions(+), 1 deletion(-)
```

### File Status

```
M	.agents/rules/commit_audit.md
A	.gitignore
A	markdowns/LangGrasp_Simulation_Phases.md
A	markdowns/commit audits/commit_1b80539_ml_implementation.md
M	ml_pipeline/__pycache__/pipeline.cpython-311.pyc
M	ml_pipeline/confidence/__pycache__/confidence_gate.cpython-311.pyc
M	ml_pipeline/grasp/__pycache__/grasp_generator.cpython-311.pyc
M	ml_pipeline/grasp/__pycache__/semantic_scorer.cpython-311.pyc
M	ml_pipeline/perception/__pycache__/detector.cpython-311.pyc
M	ml_pipeline/perception/__pycache__/instruction_parser.cpython-311.pyc
M	ml_pipeline/perception/__pycache__/segmenter.cpython-311.pyc
M	ml_pipeline/perception/__pycache__/vision_language_models.cpython-311.pyc
M	ml_pipeline/perception/detector.py
M	ml_pipeline/scene/__pycache__/pointcloud_utils.cpython-311.pyc
M	ml_pipeline/scene/__pycache__/pose_estimator.cpython-311.pyc
A	output/0.hdf5
A	pipeline_execution.log
A	sim/__init__.py
A	sim/__pycache__/__init__.cpython-311.pyc
A	sim/__pycache__/synthetic_data.cpython-311.pyc
A	sim/blender_scenes/__init__.py
A	sim/blender_scenes/__pycache__/__init__.cpython-311.pyc
A	sim/blender_scenes/__pycache__/export_utils.cpython-311.pyc
A	sim/blender_scenes/export_utils.py
A	sim/blender_scenes/scene_basic_pick.py
A	sim/blender_scenes/scene_low_light.py
A	sim/blender_scenes/scene_occluded.py
A	sim/blender_scenes/scene_semantic_grasp.py
A	sim/metrics/__init__.py
A	sim/metrics/report.py
A	sim/outputs/basic_pick/camera_intrinsics.json
A	sim/outputs/basic_pick/depth.npy
A	sim/outputs/basic_pick/gt_bbox.json
A	sim/outputs/basic_pick/gt_pose.json
A	sim/outputs/basic_pick/rgb.png
A	sim/outputs/basic_pick/scene_manifest.json
A	sim/outputs/basic_pick/segmap.npy
A	sim/outputs/custom_test/0.hdf5
A	sim/outputs/custom_test/camera_intrinsics.json
A	sim/outputs/custom_test/depth.npy
A	sim/outputs/custom_test/gt_bbox.json
A	sim/outputs/custom_test/gt_pose.json
A	sim/outputs/custom_test/rgb.png
A	sim/outputs/custom_test/scene_manifest.json
A	sim/outputs/custom_test/segmap.npy
A	sim/outputs/depth_dropout/camera_intrinsics.json
A	sim/outputs/depth_dropout/depth.npy
A	sim/outputs/depth_dropout/gt_bbox.json
A	sim/outputs/depth_dropout/gt_pose.json
A	sim/outputs/depth_dropout/rgb.png
A	sim/outputs/depth_dropout/scene_manifest.json
A	sim/outputs/depth_dropout/segmap.npy
A	sim/outputs/low_light/camera_intrinsics.json
A	sim/outputs/low_light/depth.npy
A	sim/outputs/low_light/gt_bbox.json
A	sim/outputs/low_light/gt_pose.json
A	sim/outputs/low_light/rgb.png
A	sim/outputs/low_light/scene_manifest.json
A	sim/outputs/low_light/segmap.npy
A	sim/outputs/occluded/camera_intrinsics.json
A	sim/outputs/occluded/depth.npy
A	sim/outputs/occluded/gt_bbox.json
A	sim/outputs/occluded/gt_pose.json
A	sim/outputs/occluded/rgb.png
A	sim/outputs/occluded/scene_manifest.json
A	sim/outputs/occluded/segmap.npy
A	sim/outputs/semantic_grasp/camera_intrinsics.json
A	sim/outputs/semantic_grasp/depth.npy
A	sim/outputs/semantic_grasp/gt_bbox.json
A	sim/outputs/semantic_grasp/gt_grasp_region.json
A	sim/outputs/semantic_grasp/gt_pose.json
A	sim/outputs/semantic_grasp/rgb.png
A	sim/outputs/semantic_grasp/scene_manifest.json
A	sim/outputs/semantic_grasp/segmap.npy
A	sim/runners/__init__.py
A	sim/runners/__pycache__/__init__.cpython-311.pyc
A	sim/runners/__pycache__/run_full_pipeline.cpython-311.pyc
A	sim/runners/run_confidence_test.py
A	sim/runners/run_custom.py
A	sim/runners/run_full_pipeline.py
A	sim/runners/run_grasp_test.py
A	sim/runners/run_perception_test.py
A	sim/runners/run_scene_test.py
A	sim/scene_configs/basic_pick.yaml
A	sim/scene_configs/depth_dropout.yaml
A	sim/scene_configs/low_light.yaml
A	sim/scene_configs/occluded.yaml
A	sim/scene_configs/semantic_grasp.yaml
A	sim/synthetic_data.py
A	sim/visualize.py
A	test_logs/test_far_green_block_20260818_143817.log
A	test_logs/test_far_green_block_20260818_143819.log
A	test_logs/test_run_full_pipeline_basic_pick_20260818_150250.log
A	test_logs/test_run_full_pipeline_basic_pick_20260818_151538.log
A	test_logs/test_run_full_pipeline_basic_pick_20260818_152013.log
A	test_logs/test_run_full_pipeline_basic_pick_20260818_152452.log
A	test_logs/test_run_full_pipeline_custom_test_20260818_152536.log
A	test_logs/test_run_full_pipeline_custom_test_20260818_153258.log
A	test_logs/test_run_full_pipeline_depth_dropout_20260818_150400.log
A	test_logs/test_run_full_pipeline_depth_dropout_20260818_151629.log
A	test_logs/test_run_full_pipeline_depth_dropout_20260818_152104.log
A	test_logs/test_run_full_pipeline_depth_dropout_20260818_152536.log
A	test_logs/test_run_full_pipeline_low_light_20260818_150418.log
A	test_logs/test_run_full_pipeline_low_light_20260818_151648.log
A	test_logs/test_run_full_pipeline_low_light_20260818_152119.log
A	test_logs/test_run_full_pipeline_low_light_20260818_152556.log
A	test_logs/test_run_full_pipeline_occluded_20260818_150435.log
A	test_logs/test_run_full_pipeline_occluded_20260818_151704.log
A	test_logs/test_run_full_pipeline_occluded_20260818_152134.log
A	test_logs/test_run_full_pipeline_occluded_20260818_152614.log
A	test_logs/test_run_full_pipeline_semantic_grasp_20260818_150452.log
A	test_logs/test_run_full_pipeline_semantic_grasp_20260818_151721.log
A	test_logs/test_run_full_pipeline_semantic_grasp_20260818_152151.log
A	test_logs/test_run_full_pipeline_semantic_grasp_20260818_152630.log
A	test_logs/test_simple_red_apple_20260818_143125.log
A	test_logs/test_simple_red_apple_20260818_143259.log
A	tests/run_tests.py
```

---

## Code Diff (Python files, truncated to 500 lines)

```diff
diff --git a/ml_pipeline/perception/detector.py b/ml_pipeline/perception/detector.py
index 474cd46..c5c2f22 100644
--- a/ml_pipeline/perception/detector.py
+++ b/ml_pipeline/perception/detector.py
@@ -64,7 +64,7 @@ class GroundingDINODetector:
                 results = self._processor.post_process_grounded_object_detection(
                     outputs,
                     inputs.input_ids,
-                    box_threshold=self.box_threshold,
+                    threshold=self.box_threshold,
                     text_threshold=self.text_threshold,
                     target_sizes=[(height, width)]
                 )[0]
diff --git a/sim/__init__.py b/sim/__init__.py
new file mode 100644
index 0000000..095e089
--- /dev/null
+++ b/sim/__init__.py
@@ -0,0 +1,4 @@
+"""
+LangGrasp simulation sandbox.
+Contains synthetic scene generation and configuration for testing the pipeline.
+"""
diff --git a/sim/blender_scenes/__init__.py b/sim/blender_scenes/__init__.py
new file mode 100644
index 0000000..f39e5e8
--- /dev/null
+++ b/sim/blender_scenes/__init__.py
@@ -0,0 +1 @@
+# Init
diff --git a/sim/blender_scenes/export_utils.py b/sim/blender_scenes/export_utils.py
new file mode 100644
index 0000000..2f76709
--- /dev/null
+++ b/sim/blender_scenes/export_utils.py
@@ -0,0 +1,96 @@
+"""Shared export utilities for BlenderProc scene scripts.
+
+All scene scripts use this module to export rendered data in a consistent format
+into sim/outputs/<scene_name>/ so the runner scripts don't need per-scene special-casing.
+"""
+import os
+import json
+import numpy as np
+
+
+def get_output_dir(scene_name: str) -> str:
+    """Returns and creates the output directory for a given scene."""
+    base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", scene_name)
+    os.makedirs(base, exist_ok=True)
+    return base
+
+
+def save_rgb(output_dir: str, rgb_array: np.ndarray):
+    """Save RGB image as PNG."""
+    from PIL import Image
+    img = Image.fromarray(rgb_array.astype(np.uint8))
+    img.save(os.path.join(output_dir, "rgb.png"))
+
+
+def save_depth(output_dir: str, depth_array: np.ndarray):
+    """Save depth map as .npy (float32 meters)."""
+    np.save(os.path.join(output_dir, "depth.npy"), depth_array.astype(np.float32))
+
+
+def save_segmap(output_dir: str, segmap_array: np.ndarray):
+    """Save instance segmentation map as .npy (int32, 0=background, 1=target, 2+=distractors)."""
+    np.save(os.path.join(output_dir, "segmap.npy"), segmap_array.astype(np.int32))
+
+
+def save_camera_intrinsics(output_dir: str, K: np.ndarray):
+    """Save 3x3 camera intrinsic matrix as JSON."""
+    data = {
+        "fx": float(K[0, 0]),
+        "fy": float(K[1, 1]),
+        "cx": float(K[0, 2]),
+        "cy": float(K[1, 2]),
+        "K": K.tolist()
+    }
+    with open(os.path.join(output_dir, "camera_intrinsics.json"), "w") as f:
+        json.dump(data, f, indent=2)
+
+
+def save_gt_pose(output_dir: str, pose_4x4: np.ndarray, object_name: str = "target"):
+    """Save ground-truth 6D pose as JSON."""
+    data = {
+        "object_name": object_name,
+        "pose_4x4": pose_4x4.tolist(),
+        "position": pose_4x4[:3, 3].tolist(),
+        "rotation_3x3": pose_4x4[:3, :3].tolist()
+    }
+    with open(os.path.join(output_dir, "gt_pose.json"), "w") as f:
+        json.dump(data, f, indent=2)
+
+
+def save_gt_bbox(output_dir: str, bbox: list, object_name: str = "target"):
+    """Save ground-truth 2D bounding box [x_min, y_min, x_max, y_max] as JSON."""
+    data = {
+        "object_name": object_name,
+        "bbox": [float(v) for v in bbox]
+    }
+    with open(os.path.join(output_dir, "gt_bbox.json"), "w") as f:
+        json.dump(data, f, indent=2)
+
+
+def save_scene_manifest(output_dir: str, manifest: dict):
+    """Save scene metadata manifest."""
+    with open(os.path.join(output_dir, "scene_manifest.json"), "w") as f:
+        json.dump(manifest, f, indent=2)
+
+
+def save_gt_grasp_region(output_dir: str, regions: dict):
+    """Save ground-truth grasp region mapping (e.g., handle vs blade pixel regions)."""
+    with open(os.path.join(output_dir, "gt_grasp_region.json"), "w") as f:
+        json.dump(regions, f, indent=2)
+
+
+def export_full_scene(output_dir: str, rgb: np.ndarray, depth: np.ndarray,
+                       segmap: np.ndarray, K: np.ndarray, gt_pose: np.ndarray,
+                       gt_bbox: list, manifest: dict, object_name: str = "target",
+                       gt_grasp_region: dict = None):
+    """One-call export of all standard scene outputs."""
+    save_rgb(output_dir, rgb)
+    save_depth(output_dir, depth)
+    save_segmap(output_dir, segmap)
+    save_camera_intrinsics(output_dir, K)
+    save_gt_pose(output_dir, gt_pose, object_name)
+    save_gt_bbox(output_dir, gt_bbox, object_name)
+    save_scene_manifest(output_dir, manifest)
+    if gt_grasp_region:
+        save_gt_grasp_region(output_dir, gt_grasp_region)
+    print(f"Exported scene to {output_dir}")
diff --git a/sim/blender_scenes/scene_basic_pick.py b/sim/blender_scenes/scene_basic_pick.py
new file mode 100644
index 0000000..811237e
--- /dev/null
+++ b/sim/blender_scenes/scene_basic_pick.py
@@ -0,0 +1,117 @@
+"""BlenderProc script for Phase 1: Basic pick scene.
+
+Run with: blenderproc run sim/blender_scenes/scene_basic_pick.py
+"""
+import argparse
+import os
+import sys
+import numpy as np
+
+try:
+    import blenderproc as bproc
+except ImportError:
+    print("Error: BlenderProc not installed or not running in blenderproc environment.")
+    print("Install with: pip install blenderproc")
+    print("Run with: blenderproc run sim/blender_scenes/scene_basic_pick.py")
+    sys.exit(1)
+
+# Add parent directory to path to import export_utils
+sys.path.append(os.path.dirname(os.path.abspath(__file__)))
+import export_utils
+
+def main():
+    parser = argparse.ArgumentParser(description="Phase 1: Basic pick scene")
+    parser.add_argument('--output-dir', type=str, default="basic_pick")
+    parser.add_argument('--num-distractors', type=int, default=1)
+    parser.add_argument('--target-object', type=str, default="cube")
+    args = parser.parse_args()
+
+    bproc.init()
+
+    # Create Ground
+    ground = bproc.object.create_primitive('PLANE', scale=[2, 2, 1])
+    ground.set_location([0, 0, 0])
+    ground.enable_rigidbody(active=False, collision_shape='BOX')
+    
+    # Create Target
+    target = bproc.object.create_primitive('CUBE', scale=[0.05, 0.05, 0.05])
+    target.set_name(args.target_object)
+    target.set_cp("category_id", 1)
+    target.set_location([0, 0, 0.2])
+    target.enable_rigidbody(active=True, collision_shape='BOX')
+
+    # Create Distractors
+    distractors = []
+    for i in range(args.num_distractors):
+        distractor = bproc.object.create_primitive('CYLINDER', scale=[0.04, 0.04, 0.06])
+        distractor.set_name(f"distractor_{i}")
+        distractor.set_cp("category_id", 2 + i)
+        distractor.set_location([np.random.uniform(-0.2, 0.2), np.random.uniform(-0.2, 0.2), 0.3 + i * 0.1])
+        distractor.enable_rigidbody(active=True, collision_shape='CYLINDER')
+        distractors.append(distractor)
+
+    # Simulate physics for natural placement
+    bproc.object.simulate_physics_and_fix_final_poses(min_steps=100, max_steps=500)
+
+    # Camera setup (mimicking RealSense D435 at ~0.5m)
+    cam_location = [0, -0.4, 0.4]
+    poi = [0, 0, 0]
+    rotation_matrix = bproc.camera.rotation_from_forward_vec(np.array(poi) - np.array(cam_location), inplane_rot=0)
+    cam_pose = bproc.math.build_transformation_mat(cam_location, rotation_matrix)
+    bproc.camera.add_camera_pose(cam_pose)
+    bproc.camera.set_resolution(640, 480)
+    
+    K = np.array([
+        [600.0, 0.0, 320.0],
+        [0.0, 600.0, 240.0],
+        [0.0, 0.0, 1.0]
+    ])
+    bproc.camera.set_intrinsics_from_K_matrix(K, 640, 480)
+
+    # Add area light for neutral illumination
+    light = bproc.types.Light()
+    light.set_type('AREA')
+    light.set_location([0, 0, 1])
+    light.set_energy(200)
+
+    # Render
+    bproc.renderer.enable_depth_output(activate_antialiasing=False)
+    bproc.renderer.enable_segmentation_output(map_by=["category_id"])
+    data = bproc.renderer.render()
+
+    rgb = data["colors"][0]
+    depth = data["depth"][0]
+    seg = data["segmentation"][0]
+
+    # Calculate GT bbox
+    target_mask = (seg == 1)
+    bbox = [0, 0, 0, 0]
+    if np.any(target_mask):
+        y_indices, x_indices = np.where(target_mask)
+        bbox = [float(np.min(x_indices)), float(np.min(y_indices)), float(np.max(x_indices)), float(np.max(y_indices))]
+
+    # Get GT pose
+    target_pose = target.get_local2world_mat()
+
+    out_dir = export_utils.get_output_dir(args.output_dir)
+    manifest = {
+        "phase": 1,
+        "scene_type": "basic_pick",
+        "num_distractors": args.num_distractors,
+        "target_object": args.target_object
+    }
+
+    export_utils.export_full_scene(
+        output_dir=out_dir,
+        rgb=rgb,
+        depth=depth,
+        segmap=seg,
+        K=K,
+        gt_pose=target_pose,
+        gt_bbox=bbox,
+        manifest=manifest,
+        object_name=args.target_object
+    )
+
+if __name__ == "__main__":
+    main()
diff --git a/sim/blender_scenes/scene_low_light.py b/sim/blender_scenes/scene_low_light.py
new file mode 100644
index 0000000..4871389
--- /dev/null
+++ b/sim/blender_scenes/scene_low_light.py
@@ -0,0 +1,110 @@
+"""BlenderProc script for Phase 5: Low Light scene.
+
+Run with: blenderproc run sim/blender_scenes/scene_low_light.py
+"""
+import argparse
+import os
+import sys
+import numpy as np
+
+try:
+    import blenderproc as bproc
+except ImportError:
+    print("Error: BlenderProc not installed or not running in blenderproc environment.")
+    print("Install with: pip install blenderproc")
+    print("Run with: blenderproc run sim/blender_scenes/scene_low_light.py")
+    sys.exit(1)
+
+sys.path.append(os.path.dirname(os.path.abspath(__file__)))
+import export_utils
+
+def main():
+    parser = argparse.ArgumentParser(description="Phase 5: Low Light pick scene")
+    parser.add_argument('--output-dir', type=str, default="low_light_pick")
+    parser.add_argument('--num-distractors', type=int, default=1)
+    parser.add_argument('--target-object', type=str, default="cube")
+    parser.add_argument('--light-factor', type=float, default=0.2, help="Factor to scale light energy (0.0 to 1.0)")
+    args = parser.parse_args()
+
+    bproc.init()
+
+    # Ground
+    ground = bproc.object.create_primitive('PLANE', scale=[2, 2, 1])
+    ground.set_location([0, 0, 0])
+    ground.enable_rigidbody(active=False, collision_shape='BOX')
+    
+    # Target
+    target = bproc.object.create_primitive('CUBE', scale=[0.05, 0.05, 0.05])
+    target.set_name(args.target_object)
+    target.set_cp("category_id", 1)
+    target.set_location([0, 0, 0.2])
+    target.enable_rigidbody(active=True, collision_shape='BOX')
+
+    # Distractors
+    for i in range(args.num_distractors):
+        distractor = bproc.object.create_primitive('CYLINDER', scale=[0.04, 0.04, 0.06])
+        distractor.set_name(f"distractor_{i}")
+        distractor.set_cp("category_id", 2 + i)
+        distractor.set_location([np.random.uniform(-0.2, 0.2), np.random.uniform(-0.2, 0.2), 0.3 + i * 0.1])
+        distractor.enable_rigidbody(active=True, collision_shape='CYLINDER')
+
+    # Sim physics
+    bproc.object.simulate_physics_and_fix_final_poses(min_steps=100, max_steps=500)
+
+    # Camera
+    cam_location = [0, -0.4, 0.4]
+    poi = [0, 0, 0]
+    rotation_matrix = bproc.camera.rotation_from_forward_vec(np.array(poi) - np.array(cam_location), inplane_rot=0)
+    cam_pose = bproc.math.build_transformation_mat(cam_location, rotation_matrix)
+    bproc.camera.add_camera_pose(cam_pose)
+    bproc.camera.set_resolution(640, 480)
+    
+    K = np.array([
+        [600.0, 0.0, 320.0],
+        [0.0, 600.0, 240.0],
+        [0.0, 0.0, 1.0]
+    ])
+    bproc.camera.set_intrinsics_from_K_matrix(K, 640, 480)
+
+    # Lighting: Dim point light
+    light = bproc.types.Light()
+    light.set_type('POINT')
+    light.set_location([-1, -1, 1])
+    # Base energy is 1000, scale it by light-factor
+    light.set_energy(1000 * max(0.01, args.light_factor))
+
+    # Render
+    bproc.renderer.enable_depth_output(activate_antialiasing=False)
+    bproc.renderer.enable_segmentation_output(map_by=["category_id"])
+    data = bproc.renderer.render()
+
+    rgb = data["colors"][0]
+    depth = data["depth"][0]
+    seg = data["segmentation"][0]
+
+    # Bbox
+    target_mask = (seg == 1)
+    bbox = [0, 0, 0, 0]
+    if np.any(target_mask):
+        y_indices, x_indices = np.where(target_mask)
+        bbox = [float(np.min(x_indices)), float(np.min(y_indices)), float(np.max(x_indices)), float(np.max(y_indices))]
+
+    target_pose = target.get_local2world_mat()
+
+    out_dir = export_utils.get_output_dir(args.output_dir)
+    manifest = {
+        "phase": 5,
+        "scene_type": "low_light_pick",
+        "num_distractors": args.num_distractors,
+        "target_object": args.target_object,
+        "light_factor": args.light_factor
+    }
+
+    export_utils.export_full_scene(
+        output_dir=out_dir, rgb=rgb, depth=depth, segmap=seg,
+        K=K, gt_pose=target_pose, gt_bbox=bbox,
+        manifest=manifest, object_name=args.target_object
+    )
+
+if __name__ == "__main__":
+    main()
diff --git a/sim/blender_scenes/scene_occluded.py b/sim/blender_scenes/scene_occluded.py
new file mode 100644
index 0000000..301fbae
--- /dev/null
+++ b/sim/blender_scenes/scene_occluded.py
@@ -0,0 +1,120 @@
+"""BlenderProc script for Phase 5: Occluded scene.
+
+Run with: blenderproc run sim/blender_scenes/scene_occluded.py
+"""
+import argparse
+import os
+import sys
+import numpy as np
+
+try:
+    import blenderproc as bproc
+except ImportError:
+    print("Error: BlenderProc not installed or not running in blenderproc environment.")
+    print("Install with: pip install blenderproc")
+    print("Run with: blenderproc run sim/blender_scenes/scene_occluded.py")
+    sys.exit(1)
+
+sys.path.append(os.path.dirname(os.path.abspath(__file__)))
+import export_utils
+
+def main():
+    parser = argparse.ArgumentParser(description="Phase 5: Occluded pick scene")
+    parser.add_argument('--output-dir', type=str, default="occluded_pick")
+    parser.add_argument('--num-distractors', type=int, default=1)
+    parser.add_argument('--target-object', type=str, default="cube")
+    parser.add_argument('--occlusion-pct', type=float, default=0.5, help="Approximate target occlusion (0.0 to 1.0)")
+    args = parser.parse_args()
+
+    bproc.init()
+
+    # Ground
+    ground = bproc.object.create_primitive('PLANE', scale=[2, 2, 1])
+    ground.set_location([0, 0, 0])
+    ground.enable_rigidbody(active=False, collision_shape='BOX')
+    
+    # Target
+    target = bproc.object.create_primitive('CUBE', scale=[0.05, 0.05, 0.05])
+    target.set_name(args.target_object)
+    target.set_cp("category_id", 1)
+    target.set_location([0, 0, 0.2])
+    target.enable_rigidbody(active=True, collision_shape='BOX')
+
+    # Distractors
+    for i in range(args.num_distractors):
+        distractor = bproc.object.create_primitive('CYLINDER', scale=[0.04, 0.04, 0.06])
+        distractor.set_name(f"distractor_{i}")
+        distractor.set_cp("category_id", 2 + i)
+        distractor.set_location([np.random.uniform(-0.2, 0.2), np.random.uniform(-0.2, 0.2), 0.3 + i * 0.1])
+        distractor.enable_rigidbody(active=True, collision_shape='CYLINDER')
+
+    # Sim physics for placement
+    bproc.object.simulate_physics_and_fix_final_poses(min_steps=100, max_steps=500)
+
+    # Camera setup
+    cam_location = [0, -0.4, 0.4]
+    poi = target.get_location()
+    rotation_matrix = bproc.camera.rotation_from_forward_vec(np.array(poi) - np.array(cam_location), inplane_rot=0)
+    cam_pose = bproc.math.build_transformation_mat(cam_location, rotation_matrix)
+    bproc.camera.add_camera_pose(cam_pose)
+    bproc.camera.set_resolution(640, 480)
+    
+    K = np.array([
+        [600.0, 0.0, 320.0],
+        [0.0, 600.0, 240.0],
+        [0.0, 0.0, 1.0]
+    ])
+    bproc.camera.set_intrinsics_from_K_matrix(K, 640, 480)
+
+    # Add Occluder object between camera and target
+    occluder = bproc.object.create_primitive('CUBE', scale=[0.1, 0.02, 0.05])
+    occluder.set_name("occluder")
+    occluder.set_cp("category_id", 99)
+    # Position occluder to block the target
+    target_loc = target.get_location()
+    direction_to_cam = np.array(cam_location) - np.array(target_loc)
+    # Move along the vector toward the camera
+    occluder_loc = np.array(target_loc) + direction_to_cam * (0.3 + (1.0 - args.occlusion_pct) * 0.2)
+    occluder.set_location(occluder_loc.tolist())
+
+    # Add light
+    light = bproc.types.Light()
+    light.set_type('AREA')
+    light.set_location([0, 0, 1])
+    light.set_energy(200)
+
+    # Render
+    bproc.renderer.enable_depth_output(activate_antialiasing=False)
+    bproc.renderer.enable_segmentation_output(map_by=["category_id"])
+    data = bproc.renderer.render()
+
+    rgb = data["colors"][0]
+    depth = data["depth"][0]
+    seg = data["segmentation"][0]
+
+    # Bbox
+    target_mask = (seg == 1)
+    bbox = [0, 0, 0, 0]
+    if np.any(target_mask):
+        y_indices, x_indices = np.where(target_mask)
+        bbox = [float(np.min(x_indices)), float(np.min(y_indices)), float(np.max(x_indices)), float(np.max(y_indices))]
+
+    target_pose = target.get_local2world_mat()
+
+    out_dir = export_utils.get_output_dir(args.output_dir)
+    manifest = {
+        "phase": 5,
+        "scene_type": "occluded_pick",
+        "num_distractors": args.num_distractors,
+        "target_object": args.target_object,
+        "occlusion_pct": args.occlusion_pct
+    }
+
+    export_utils.export_full_scene(
+        output_dir=out_dir, rgb=rgb, depth=depth, segmap=seg,
+        K=K, gt_pose=target_pose, gt_bbox=bbox,
+        manifest=manifest, object_name=args.target_object
+    )
+
+if __name__ == "__main__":
+    main()
diff --git a/sim/blender_scenes/scene_semantic_grasp.py b/sim/blender_scenes/scene_semantic_grasp.py
new file mode 100644
index 0000000..aac0f04
```

---

## Recent Project Timeline

```
e5800a0 blenderproc-tests + sandbox
1b80539 ml implementation
b138ea9 stubs
dd1bc1d stubs and base ready
```

---

*This document was auto-generated by the LangGrasp post-commit hook.*
*For detailed analysis, see the full implementation roadmap in `markdowns/langgrasp-v1-implementation.md`.*
