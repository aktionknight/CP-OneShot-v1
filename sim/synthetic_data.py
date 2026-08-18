import os
import glob
import json
import numpy as np

try:
    import yaml
except ImportError:
    print("Error: PyYAML is not installed. Please install it using 'pip install pyyaml'.")
    exit(1)

try:
    from PIL import Image
except ImportError:
    print("Error: Pillow is not installed. Please install it using 'pip install pillow'.")
    exit(1)

def generate_scene(yaml_path, output_base_dir):
    with open(yaml_path, 'r') as f:
        config = yaml.safe_load(f)

    scene_name = config.get('scene_name', os.path.splitext(os.path.basename(yaml_path))[0])
    out_dir = os.path.join(output_base_dir, scene_name)
    os.makedirs(out_dir, exist_ok=True)
    print(f"Generating scene: {scene_name} -> {out_dir}")

    cam = config.get('camera', {})
    width = cam.get('width', 640)
    height = cam.get('height', 480)

    # Background
    rgb = np.ones((height, width, 3), dtype=np.uint8) * 50  # dark gray
    depth = np.ones((height, width), dtype=np.float32) * 2.0  # background depth at 2.0m
    segmap = np.zeros((height, width), dtype=np.uint8)

    objects = []
    
    gt_grasp_region = None
    target = config.get('target_object', {})
    if target:
        objects.append((1, target)) # 1 is target ID

    distractors = config.get('distractors', [])
    for i, dist in enumerate(distractors):
        objects.append((i + 2, dist))
        
    occluder = config.get('occluder', None)
    if occluder:
        objects.append((99, occluder))

    # Sort by depth descending to draw back-to-front
    objects = sorted(objects, key=lambda x: x[1].get('depth', 1.0), reverse=True)
    
    gt_bbox = None

    for obj_id, obj in objects:
        pos = obj.get('position', [width//2, height//2])
        size = obj.get('size', [0, 0])
        d = obj.get('depth', 1.0)
        
        # Handle semantic_grasp knife case
        if 'body_rect' in obj and 'handle_rect' in obj:
            # Blade
            bx1, by1, bx2, by2 = obj['body_rect']
            b_color = obj.get('body_color', [255,255,255])
            rgb[by1:by2, bx1:bx2] = b_color
            depth[by1:by2, bx1:bx2] = d
            segmap[by1:by2, bx1:bx2] = obj_id
            
            # Handle
            hx1, hy1, hx2, hy2 = obj['handle_rect']
            h_color = obj.get('handle_color', [255,255,255])
            rgb[hy1:hy2, hx1:hx2] = h_color
            depth[hy1:hy2, hx1:hx2] = d
            segmap[hy1:hy2, hx1:hx2] = obj_id
            
            x1 = min(bx1, hx1)
            y1 = min(by1, hy1)
            x2 = max(bx2, hx2)
            y2 = max(by2, hy2)
            
            gt_grasp_region = {
                "body": [bx1, by1, bx2, by2],
                "handle": [hx1, hy1, hx2, hy2]
            }
        else:
            w, h = size
            cx, cy = pos
            x1 = max(0, cx - w//2)
            y1 = max(0, cy - h//2)
            x2 = min(width, cx + w//2)
            y2 = min(height, cy + h//2)
            
            color = obj.get('color', [255, 255, 255])
            
            rgb[y1:y2, x1:x2] = color
            depth[y1:y2, x1:x2] = d
            segmap[y1:y2, x1:x2] = obj_id
            
        if obj_id == 1:
            gt_bbox = [x1, y1, x2, y2]

    # Degradations
    degradation = config.get('degradation', None)
    if degradation == 'low_light':
        factor = config.get('light_factor', 0.15)
        rgb = (rgb * factor).astype(np.uint8)
        # Also add noise to simulate sensor noise in low light
        noise = np.random.randint(0, 15, rgb.shape, dtype=np.uint8)
        rgb = np.clip(rgb.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    if degradation == 'depth_dropout':
        ratio = config.get('dropout_ratio', 0.7)
        # Apply dropout to target region (id 1)
        target_mask = (segmap == 1)
        num_pixels = np.sum(target_mask)
        num_drop = int(num_pixels * ratio)
        if num_drop > 0:
            indices = np.where(target_mask)
            drop_idx = np.random.choice(len(indices[0]), num_drop, replace=False)
            depth[indices[0][drop_idx], indices[1][drop_idx]] = 0.0
        # Also add depth noise to remaining pixels to simulate sensor artifacts
        remaining = target_mask & (depth > 0)
        depth[remaining] += np.random.uniform(-0.1, 0.1, np.sum(remaining)).astype(np.float32)

    if degradation == 'occlusion':
        # Occlusion is already handled by draw order (occluder overwrites target)
        # Additionally zero out depth behind occluder to simulate shadow/stereo failure
        occ_mask = (segmap == 99)
        occ_region = np.where(occ_mask)
        if len(occ_region[0]) > 0:
            # Create depth discontinuity artifacts around occluder edges
            for dy, dx in [(-1,0),(1,0),(0,-1),(0,1)]:
                shifted_y = np.clip(occ_region[0] + dy, 0, height-1)
                shifted_x = np.clip(occ_region[1] + dx, 0, width-1)
                edge = ~occ_mask[shifted_y, shifted_x]
                depth[occ_region[0][edge], occ_region[1][edge]] = 0.0

    # Save outputs
    Image.fromarray(rgb).save(os.path.join(out_dir, 'rgb.png'))
    np.save(os.path.join(out_dir, 'depth.npy'), depth)
    np.save(os.path.join(out_dir, 'segmap.npy'), segmap)
    
    K = [
        [cam.get('fx', 525.0), 0, cam.get('cx', 320.0)],
        [0, cam.get('fy', 525.0), cam.get('cy', 240.0)],
        [0, 0, 1]
    ]
    with open(os.path.join(out_dir, 'camera_intrinsics.json'), 'w') as f:
        json.dump({"K": K, "width": width, "height": height}, f, indent=2)

    # Build ground truth pose as a proper 4x4 matrix
    target_pos = target.get('position', [width//2, height//2]) if target else [width//2, height//2]
    target_depth = target.get('depth', 1.0) if target else 1.0
    fx_val = cam.get('fx', 525.0)
    fy_val = cam.get('fy', 525.0)
    cx_val = cam.get('cx', 320.0)
    cy_val = cam.get('cy', 240.0)
    gt_x = (target_pos[0] - cx_val) * target_depth / fx_val
    gt_y = (target_pos[1] - cy_val) * target_depth / fy_val
    gt_z = target_depth
    gt_pose_4x4 = np.eye(4).tolist()
    gt_pose_4x4[0][3] = gt_x
    gt_pose_4x4[1][3] = gt_y
    gt_pose_4x4[2][3] = gt_z

    with open(os.path.join(out_dir, 'gt_pose.json'), 'w') as f:
        json.dump({"pose_4x4": gt_pose_4x4, "position": [gt_x, gt_y, gt_z], "object_name": target.get('name', 'target') if target else 'target'}, f, indent=2)

    with open(os.path.join(out_dir, 'gt_bbox.json'), 'w') as f:
        json.dump({"bbox": gt_bbox, "object_name": target.get('name', 'target') if target else 'target'}, f, indent=2)
        
    if gt_grasp_region:
        with open(os.path.join(out_dir, 'gt_grasp_region.json'), 'w') as f:
            json.dump(gt_grasp_region, f, indent=2)

    # Resolve instruction: support both 'instruction' (string) and 'instructions' (dict)
    instruction = config.get('instruction', '')
    instructions_dict = config.get('instructions', {})
    if not instruction and instructions_dict:
        instruction = instructions_dict.get('unconstrained', instructions_dict.get('constrained', ''))

    with open(os.path.join(out_dir, 'scene_manifest.json'), 'w') as f:
        manifest = {
            "scene_name": scene_name,
            "description": config.get('description', ''),
            "instruction": instruction,
            "instructions": instructions_dict,
            "degradation": degradation or "none",
            "expected": config.get('expected', {})
        }
        json.dump(manifest, f, indent=2)

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    configs_dir = os.path.join(base_dir, 'scene_configs')
    output_base_dir = os.path.join(base_dir, 'outputs')
    
    if not os.path.exists(configs_dir):
        print(f"Configs directory not found: {configs_dir}")
        return
        
    yaml_files = glob.glob(os.path.join(configs_dir, '*.yaml'))
    if not yaml_files:
        print(f"No YAML configs found in {configs_dir}")
        return
        
    for yf in yaml_files:
        try:
            generate_scene(yf, output_base_dir)
        except Exception as e:
            print(f"Error generating scene from {yf}: {e}")

if __name__ == "__main__":
    main()
