import numpy as np
from typing import Optional
from ml_pipeline.perception.instruction_parser import InstructionParser
from ml_pipeline.perception.vision_language_models import CLIPModel
from ml_pipeline.perception.detector import GroundingDINODetector
from ml_pipeline.perception.segmenter import SAM2Segmenter
from ml_pipeline.scene.pointcloud_utils import rgbd_to_pointcloud, preprocess_pointcloud
from ml_pipeline.scene.pose_estimator import estimate_pose
from ml_pipeline.grasp.grasp_generator import generate_grasps
from ml_pipeline.grasp.semantic_scorer import score_grasps
from ml_pipeline.confidence.confidence_gate import evaluate_confidence
from ml_pipeline.interfaces import DecisionResult

def run_pipeline(
    instruction: str,
    rgb_image: np.ndarray,
    depth_image: np.ndarray,
    intrinsic_matrix: Optional[np.ndarray] = None,
    alpha: float = 0.5,
    beta: float = 0.5,
    confidence_threshold: float = 0.6
) -> DecisionResult:
    """
    Runs the full LangGrasp ML pipeline for Objectives 1-4:
    1. Zero-Shot Perception: Instruction parsing (Gemini API) + CLIP text encoding + Grounding DINO + SAM 2.
    2. 3D Scene Representation: RGB-D point cloud projection + mask cropping + Open3D filtering + ICP pose estimation.
    3. Semantic Grasp Scoring: 6-DOF antipodal grasp generation + contact reprojection + local CLIP crop scoring.
    4. Confidence Gate: Multi-signal evaluation (C_det, C_depth, C_consistency, Score) + thresholding.
    """
    print(f"--- Starting LangGrasp Pipeline for Instruction: '{instruction}' ---")
    
    height, width = rgb_image.shape[:2]
    if intrinsic_matrix is None:
        # Default camera intrinsic matrix (fx=fy=525, cx=w/2, cy=h/2 typical RealSense D435)
        fx = fy = 525.0
        cx, cy = width / 2.0, height / 2.0
        intrinsic_matrix = np.array([
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0]
        ], dtype=np.float32)

    # 1. Perception
    parser = InstructionParser()
    parsed_task = parser.parse(instruction)
    print(f"[Module 1] Parsed Task: target='{parsed_task.target_object_description}', action='{parsed_task.action}', constraints={parsed_task.constraints}")
    
    clip_model = CLIPModel()
    text_emb = clip_model.encode_text(parsed_task.target_object_description)
    
    detector = GroundingDINODetector()
    detections = detector.detect(rgb_image, parsed_task)
    top_detection = detections[0] if detections else {"bbox": [0, 0, width, height], "confidence": 0.5}
    det_confidence = top_detection.get("confidence", 0.8)
    print(f"[Module 1] Detection box: {top_detection['bbox']} (confidence: {det_confidence:.2f})")
    
    segmenter = SAM2Segmenter()
    bboxes = [det["bbox"] for det in detections]
    masks = segmenter.segment(rgb_image, bboxes, depth_image)
    top_mask = masks[0] if masks else None
    
    # 2. Scene Representation
    # Convert masked RGB-D to object point cloud
    obj_pc, obj_colors = rgbd_to_pointcloud(rgb_image, depth_image, intrinsic_matrix, mask=top_mask)
    if len(obj_pc) == 0:
        # Fallback to full scene cloud if mask produces empty points
        obj_pc, _ = rgbd_to_pointcloud(rgb_image, depth_image, intrinsic_matrix, mask=None)
        
    filtered_pc = preprocess_pointcloud(obj_pc, voxel_size=0.005)
    object_pose = estimate_pose(filtered_pc)
    print(f"[Module 2] Processed Object Point Cloud: {len(filtered_pc)} points, Estimated 6D Centroid: {object_pose[:3, 3]}")
    
    # 3. Grasp Scoring
    grasps = generate_grasps(filtered_pc, num_candidates=10)
    scored_grasps = score_grasps(
        grasps=grasps,
        image=rgb_image,
        text_query=text_emb,  # Shared CLIP text embedding passed by reference
        intrinsic_matrix=intrinsic_matrix,
        alpha=alpha,
        beta=beta,
        clip_model=clip_model
    )
    top_score = scored_grasps[0].score if scored_grasps else 0.0
    print(f"[Module 3] Generated {len(scored_grasps)} candidates (Top fused score: {top_score:.2f})")
    
    # 4. Confidence Gate
    decision = evaluate_confidence(
        grasps=scored_grasps,
        detection_confidence=det_confidence,
        depth_image=depth_image,
        mask=top_mask,
        threshold=confidence_threshold
    )
    
    status = "Accepted" if decision.accepted else "Rejected"
    print(f"--- Pipeline Finished. Decision: {status}, Confidence: {decision.confidence:.2f} ---")
    print(f"--- Reason: {decision.reason} ---")
    return decision

if __name__ == "__main__":
    # Synthetic RGB-D inputs for testing
    h, w = 480, 640
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    # Draw a simulated object in the center
    rgb[200:280, 280:360] = [220, 50, 50]  # Red object
    
    depth = np.ones((h, w), dtype=np.float32) * 1.2  # 1.2m background
    depth[200:280, 280:360] = 0.8                   # 0.8m object
    
    instruction = "Pick up the red apple carefully"
    
    result = run_pipeline(instruction, rgb, depth)
    if result.accepted and result.grasp:
        print("\nSelected Best Grasp:")
        print("Pose Matrix (4x4):\n", result.grasp.grasp_pose)
        print(f"Gripper Width: {result.grasp.gripper_width * 1000:.1f} mm")
        print(f"G_geometric: {result.grasp.g_geometric:.2f}, G_semantic: {result.grasp.g_semantic:.2f}, Combined Score: {result.grasp.score:.2f}")

