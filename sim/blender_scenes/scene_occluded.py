"""BlenderProc script for Phase 5: Occluded scene.

Run with: blenderproc run sim/blender_scenes/scene_occluded.py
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
    print("Run with: blenderproc run sim/blender_scenes/scene_occluded.py")
    sys.exit(1)

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import export_utils

def main():
    parser = argparse.ArgumentParser(description="Phase 5: Occluded pick scene")
    parser.add_argument('--output-dir', type=str, default="occluded_pick")
    parser.add_argument('--num-distractors', type=int, default=1)
    parser.add_argument('--target-object', type=str, default="cube")
    parser.add_argument('--occlusion-pct', type=float, default=0.5, help="Approximate target occlusion (0.0 to 1.0)")
    args = parser.parse_args()

    bproc.init()

    # Ground
    ground = bproc.object.create_primitive('PLANE', scale=[2, 2, 1])
    ground.set_location([0, 0, 0])
    ground.enable_rigidbody(active=False, collision_shape='BOX')
    
    # Target
    target = bproc.object.create_primitive('CUBE', scale=[0.05, 0.05, 0.05])
    target.set_name(args.target_object)
    target.set_cp("category_id", 1)
    target.set_location([0, 0, 0.2])
    target.enable_rigidbody(active=True, collision_shape='BOX')

    # Distractors
    for i in range(args.num_distractors):
        distractor = bproc.object.create_primitive('CYLINDER', scale=[0.04, 0.04, 0.06])
        distractor.set_name(f"distractor_{i}")
        distractor.set_cp("category_id", 2 + i)
        distractor.set_location([np.random.uniform(-0.2, 0.2), np.random.uniform(-0.2, 0.2), 0.3 + i * 0.1])
        distractor.enable_rigidbody(active=True, collision_shape='CYLINDER')

    # Sim physics for placement
    bproc.object.simulate_physics_and_fix_final_poses(min_steps=100, max_steps=500)

    # Camera setup
    cam_location = [0, -0.4, 0.4]
    poi = target.get_location()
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

    # Add Occluder object between camera and target
    occluder = bproc.object.create_primitive('CUBE', scale=[0.1, 0.02, 0.05])
    occluder.set_name("occluder")
    occluder.set_cp("category_id", 99)
    # Position occluder to block the target
    target_loc = target.get_location()
    direction_to_cam = np.array(cam_location) - np.array(target_loc)
    # Move along the vector toward the camera
    occluder_loc = np.array(target_loc) + direction_to_cam * (0.3 + (1.0 - args.occlusion_pct) * 0.2)
    occluder.set_location(occluder_loc.tolist())

    # Add light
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

    # Bbox
    target_mask = (seg == 1)
    bbox = [0, 0, 0, 0]
    if np.any(target_mask):
        y_indices, x_indices = np.where(target_mask)
        bbox = [float(np.min(x_indices)), float(np.min(y_indices)), float(np.max(x_indices)), float(np.max(y_indices))]

    target_pose = target.get_local2world_mat()

    out_dir = export_utils.get_output_dir(args.output_dir)
    manifest = {
        "phase": 5,
        "scene_type": "occluded_pick",
        "num_distractors": args.num_distractors,
        "target_object": args.target_object,
        "occlusion_pct": args.occlusion_pct
    }

    export_utils.export_full_scene(
        output_dir=out_dir, rgb=rgb, depth=depth, segmap=seg,
        K=K, gt_pose=target_pose, gt_bbox=bbox,
        manifest=manifest, object_name=args.target_object
    )

if __name__ == "__main__":
    main()
