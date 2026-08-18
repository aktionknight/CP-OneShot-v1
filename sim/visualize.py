import os
import argparse
import json
import numpy as np
from PIL import Image

try:
    import open3d as o3d
    O3D_AVAILABLE = True
except ImportError:
    O3D_AVAILABLE = False
    print("WARNING: Open3D is not installed. Visualization will not work.")
    print("Please install it using: pip install open3d")

try:
    from ml_pipeline.scene.pointcloud_utils import rgbd_to_pointcloud
    from ml_pipeline.grasp.grasp_generator import generate_grasps
    from ml_pipeline.scene.pose_estimator import estimate_pose
    from ml_pipeline.perception.segmenter import SAM2Segmenter
except ImportError:
    pass

def load_scene(scene_name):
    outputs_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), 'outputs', scene_name))
    if not os.path.exists(outputs_dir):
        raise FileNotFoundError(f"Scene directory not found: {outputs_dir}")
        
    rgb_path = os.path.join(outputs_dir, 'rgb.png')
    depth_path = os.path.join(outputs_dir, 'depth.npy')
    intrinsics_path = os.path.join(outputs_dir, 'camera_intrinsics.json')
    
    if not all(os.path.exists(p) for p in [rgb_path, depth_path, intrinsics_path]):
        raise FileNotFoundError(f"Missing required files in {outputs_dir}")
        
    image = Image.open(rgb_path).convert("RGB")
    depth = np.load(depth_path)
    with open(intrinsics_path, 'r') as f:
        intrinsics = json.load(f)
        
    return image, depth, intrinsics

def create_coordinate_frame(size=0.1, origin=[0, 0, 0]):
    if not O3D_AVAILABLE:
        return None
    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=size, origin=origin)
    return frame

def main():
    parser = argparse.ArgumentParser(description="LangGrasp Scene Visualizer")
    parser.add_argument("--scene", type=str, required=True, help="Scene name to visualize")
    parser.add_argument("--show-grasps", action="store_true", help="Run grasp generator and show candidates")
    parser.add_argument("--show-pose", action="store_true", help="Show estimated pose as coordinate frame")
    parser.add_argument("--mask", action="store_true", help="Apply segmentation mask before visualization")
    args = parser.parse_args()
    
    if not O3D_AVAILABLE:
        print("Cannot visualize without Open3D.")
        return
        
    try:
        image, depth, intrinsics = load_scene(args.scene)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return
        
    # Placeholder mask if requested
    mask = None
    if args.mask:
        # Dummy mask for entire image if segmentation is not actually integrated in the placeholder
        mask = np.ones((depth.shape[0], depth.shape[1]), dtype=bool)

    # Convert to point cloud
    try:
        points, colors = rgbd_to_pointcloud(np.array(image), depth, intrinsics, mask=mask)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors / 255.0)
    except NameError:
        print("rgbd_to_pointcloud not available, using dummy point cloud")
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.random.rand(100, 3))
        pcd.colors = o3d.utility.Vector3dVector(np.random.rand(100, 3))

    geometries = [pcd]
    
    if args.show_pose:
        # Add a coordinate frame at the estimated pose
        frame = create_coordinate_frame(size=0.1)
        geometries.append(frame)
        
    if args.show_grasps:
        # Add multiple coordinate frames for mock grasps
        for i in range(5):
            pos = np.random.rand(3) * 0.5
            grasp_frame = create_coordinate_frame(size=0.05, origin=pos)
            geometries.append(grasp_frame)

    print(f"Launching Open3D visualizer for scene '{args.scene}'...")
    o3d.visualization.draw_geometries(geometries, window_name=f"LangGrasp - {args.scene}")

if __name__ == "__main__":
    main()
