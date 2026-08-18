"""BlenderProc script for Phase 4: Semantic Grasp scene.

Run with: blenderproc run sim/blender_scenes/scene_semantic_grasp.py
"""
import argparse
import os
import sys
import numpy as np

try:
    import blenderproc as bproc
except ImportError:
    print("Error: BlenderProc not installed or not running in blenderproc environment.")
    print("Install with: pip install blenderproc")
    print("Run with: blenderproc run sim/blender_scenes/scene_semantic_grasp.py")
    sys.exit(1)

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import export_utils

def main():
    parser = argparse.ArgumentParser(description="Phase 4: Semantic Grasp scene")
    parser.add_argument('--output-dir', type=str, default="semantic_grasp")
    parser.add_argument('--num-distractors', type=int, default=1)
    args = parser.parse_args()

    bproc.init()

    # Ground
    ground = bproc.object.create_primitive('PLANE', scale=[2, 2, 1])
    ground.set_location([0, 0, 0])
    ground.enable_rigidbody(active=False, collision_shape='BOX')
    
    # Semantic Target (A simple compound object mimicking a knife or mug)
    # We will build a 'knife' using two primitives: handle and blade
    handle = bproc.object.create_primitive('CUBE', scale=[0.02, 0.08, 0.01])
    handle.set_name("handle")
    handle.set_cp("category_id", 10)  # Handle ID
    handle.set_location([0, -0.05, 0.2])
    
    blade = bproc.object.create_primitive('CUBE', scale=[0.015, 0.1, 0.005])
    blade.set_name("blade")
    blade.set_cp("category_id", 11)   # Blade ID
    blade.set_location([0, 0.13, 0.2])

    handle.enable_rigidbody(active=True, collision_shape='BOX')
    blade.enable_rigidbody(active=True, collision_shape='BOX')

    # Distractors
    for i in range(args.num_distractors):
        distractor = bproc.object.create_primitive('CYLINDER', scale=[0.04, 0.04, 0.06])
        distractor.set_name(f"distractor_{i}")
        distractor.set_cp("category_id", 20 + i)
        distractor.set_location([np.random.uniform(-0.2, 0.2), np.random.uniform(-0.2, 0.2), 0.3 + i * 0.1])
        distractor.enable_rigidbody(active=True, collision_shape='CYLINDER')

    # Sim physics
    bproc.object.simulate_physics_and_fix_final_poses(min_steps=100, max_steps=500)

    # Camera
    cam_location = [0, -0.4, 0.4]
    poi = [0, 0, 0]
    rotation_matrix = bproc.camera.rotation_from_forward_vec(np.array(poi) - np.array(cam_location), inplane_rot=0)
    cam_pose = bproc.math.build_transformation_mat(cam_location, rotation_matrix)
    bproc.camera.add_camera_pose(cam_pose)
    bproc.camera.set_resolution(640, 480)
    
    K = np.array([
        [600.0, 0.0, 320.0],
        [0.0, 600.0, 240.0],
        [0.0, 0.0, 1.0]
    ])
    bproc.camera.set_intrinsics_from_K_matrix(K, 640, 480)

    # Lighting
    light = bproc.types.Light()
    light.set_type('AREA')
    light.set_location([0, 0, 1])
    light.set_energy(200)

    # Render
    bproc.renderer.enable_depth_output(activate_antialiasing=False)
    bproc.renderer.enable_segmentation_output(map_by=["category_id"])
    data = bproc.renderer.render()

    rgb = data["colors"][0]
    depth = data["depth"][0]
    seg = data["segmentation"][0]

    # Overall bounding box for the compound target (handle + blade)
    target_mask = (seg == 10) | (seg == 11)
    bbox = [0, 0, 0, 0]
    if np.any(target_mask):
        y_indices, x_indices = np.where(target_mask)
        bbox = [float(np.min(x_indices)), float(np.min(y_indices)), float(np.max(x_indices)), float(np.max(y_indices))]

    # Semantic region definitions
    gt_grasp_region = {
        "handle": 10,
        "blade": 11
    }

    # Use handle's pose as the primary object pose
    target_pose = handle.get_local2world_mat()

    out_dir = export_utils.get_output_dir(args.output_dir)
    manifest = {
        "phase": 4,
        "scene_type": "semantic_grasp",
        "num_distractors": args.num_distractors,
        "target_object": "knife"
    }

    export_utils.export_full_scene(
        output_dir=out_dir, rgb=rgb, depth=depth, segmap=seg,
        K=K, gt_pose=target_pose, gt_bbox=bbox,
        manifest=manifest, object_name="knife",
        gt_grasp_region=gt_grasp_region
    )

if __name__ == "__main__":
    main()
