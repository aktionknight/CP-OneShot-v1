import blenderproc as bproc
import bpy
import numpy as np

# Initialize BlenderProc
bproc.init()

# 1. Load your entire custom .blend file including camera and lights
objs = bproc.loader.load_blend(
    r"D:\downloads\capstone-langgrasp\test-scenes\scene-1-mug.blend",
    obj_types=["mesh", "empty", "camera", "light"]
)

# Force Blender to update scene hierarchy matrices
bpy.context.view_layer.update()

from mathutils import Matrix

# Find the active camera from the .blend file
cam_obj = bpy.context.scene.camera
if cam_obj is None:
    for o in bpy.data.objects:
        if o.type == 'CAMERA':
            cam_obj = o
            bpy.context.scene.camera = o
            break

if cam_obj is not None:
    # Evaluate matrix_world
    mat = cam_obj.matrix_world
    if mat == Matrix.Identity(4):
        mat = Matrix.LocRotScale(cam_obj.location, cam_obj.rotation_euler, None)
    print(f"Using blend camera: {cam_obj.name}, location: {cam_obj.location}, matrix:\n{mat}")
    bproc.camera.add_camera_pose(mat)
    # Match resolution
    res_x = bpy.context.scene.render.resolution_x
    res_y = bpy.context.scene.render.resolution_y
    bproc.camera.set_resolution(res_x, res_y)
    print(f"Set resolution to {res_x}x{res_y}")
else:
    cam_location = [0.0, -0.6, 0.4]
    poi = [0.0, 0.0, 0.2]
    rot = bproc.camera.rotation_from_forward_vec(np.array(poi) - np.array(cam_location), inplane_rot=0)
    bproc.camera.add_camera_pose(bproc.math.build_transformation_mat(cam_location, rot))

# Ensure scene has lighting if none was imported
lights_in_scene = [o for o in bpy.data.objects if o.type == 'LIGHT']
if not lights_in_scene:
    light = bproc.types.Light()
    light.set_type('POINT')
    light.set_location([0.5, -0.5, 1.2])
    light.set_energy(500)
    print("Added default illumination light.")
else:
    print(f"Using {len(lights_in_scene)} imported light(s) from .blend file.")

# Set category ID on target object (and its child meshes) for segmentation
for obj in objs:
    b_obj = obj.blender_obj
    name_lower = b_obj.name.lower()
    if b_obj.type == 'MESH':
        if "plane" in name_lower or "floor" in name_lower or "ground" in name_lower:
            obj.set_cp("category_id", 0)
        else:
            obj.set_cp("category_id", 1)

# 2. Enable depth and segmentation passes
bproc.renderer.enable_depth_output(activate_antialiasing=False)
bproc.renderer.enable_segmentation_output(map_by=["category_id", "name", "instance"], default_values={"category_id": 0})

# 3. Render the scene (renders RGB, Depth, and Segmap automatically)
# It will use the active camera and lighting setup you created in the GUI.
data = bproc.renderer.render()

import os
import sys

# Ensure sim modules are discoverable
sys.path.append(os.path.abspath("."))
from sim.blender_scenes import export_utils

# 4. Extract rendered outputs and export standard files
rgb = data["colors"][0]
depth = data["depth"][0]
if "category_id_segmaps" in data:
    seg = data["category_id_segmaps"][0]
elif "instance_segmaps" in data:
    seg = data["instance_segmaps"][0]
else:
    seg = np.zeros((rgb.shape[0], rgb.shape[1]), dtype=np.int32)

# Camera intrinsics K matrix
try:
    K = bproc.camera.get_intrinsics_as_K_matrix()
except Exception:
    K = np.array([
        [600.0, 0.0, rgb.shape[1] / 2.0],
        [0.0, 600.0, rgb.shape[0] / 2.0],
        [0.0, 0.0, 1.0]
    ])

# Ground truth object pose & bbox
target_obj = None
for obj in objs:
    name_lower = obj.get_name().lower()
    if "mug" in name_lower or "target" in name_lower:
        target_obj = obj
        break
if target_obj is None and len(objs) > 0:
    target_obj = objs[0]

if target_obj is not None:
    gt_pose = target_obj.get_local2world_mat()
    target_name = target_obj.get_name()
else:
    gt_pose = np.eye(4)
    target_name = "target"

# Compute bounding box from mask
mask = (seg > 0)
bbox = [0.0, 0.0, 0.0, 0.0]
if np.any(mask):
    y_idx, x_idx = np.where(mask)
    bbox = [float(np.min(x_idx)), float(np.min(y_idx)), float(np.max(x_idx)), float(np.max(y_idx))]

out_dir = export_utils.get_output_dir("custom_test")
manifest = {
    "scene_name": "custom_test",
    "description": "Custom scene test: white mug on wooden table",
    "instruction": "Pick up the white mug by the handle",
    "blend_file": "scene-1-mug.blend",
    "target_object": target_name,
    "degradation": "none",
    "expected": {
        "decision": "accepted"
    }
}

# Export all individual files expected by the pipeline
export_utils.export_full_scene(
    output_dir=out_dir,
    rgb=rgb,
    depth=depth,
    segmap=seg,
    K=K,
    gt_pose=gt_pose,
    gt_bbox=bbox,
    manifest=manifest,
    object_name=target_name
)

# Also write the .hdf5 archive for BlenderProc compatibility
bproc.writer.write_hdf5(out_dir, data)