import numpy as np
from ml_pipeline.perception.instruction_parser import InstructionParser
from ml_pipeline.perception.vision_language_models import CLIPModel
from ml_pipeline.perception.detector import GroundingDINODetector
from ml_pipeline.perception.segmenter import SAM2Segmenter
from ml_pipeline.scene.pointcloud_utils import preprocess_pointcloud
from ml_pipeline.scene.pose_estimator import estimate_pose
from ml_pipeline.grasp.grasp_generator import generate_grasps
from ml_pipeline.grasp.semantic_scorer import score_grasps
from ml_pipeline.confidence.confidence_gate import evaluate_confidence
from ml_pipeline.interfaces import DecisionResult

def run_pipeline(instruction: str, rgb_image: np.ndarray, depth_image: np.ndarray) -> DecisionResult:
    print(f"--- Starting LangGrasp Pipeline for Instruction: '{instruction}' ---")
    
    # 1. Perception
    parser = InstructionParser()
    parsed_task = parser.parse(instruction)
    
    clip_model = CLIPModel()
    text_emb = clip_model.encode_text(parsed_task.target_object_description)
    
    detector = GroundingDINODetector()
    detections = detector.detect(rgb_image, parsed_task)
    
    segmenter = SAM2Segmenter()
    bboxes = [det["bbox"] for det in detections]
    masks = segmenter.segment(rgb_image, bboxes, depth_image)
    
    # 2. Scene Representation
    # Stubbing pointcloud generation from RGB-D
    raw_pc = np.random.rand(100, 3) 
    processed_pc = preprocess_pointcloud(raw_pc)
    object_pose = estimate_pose(processed_pc, processed_pc)
    
    # 3. Grasp Scoring
    grasps = generate_grasps(processed_pc)
    scored_grasps = score_grasps(grasps, rgb_image, parsed_task.target_object_description)
    
    # 4. Confidence Gate
    decision = evaluate_confidence(scored_grasps, threshold=0.6)
    
    print(f"--- Pipeline Finished. Decision: {'Accepted' if decision.accepted else 'Rejected'}, Confidence: {decision.confidence:.2f} ---")
    return decision

if __name__ == "__main__":
    # Dummy inputs
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    depth = np.zeros((480, 640), dtype=np.float32)
    instruction = "Pick up the red apple carefully"
    
    result = run_pipeline(instruction, rgb, depth)
    if result.accepted and result.grasp:
        print("Generated Grasp Pose Matrix:")
        print(result.grasp.grasp_pose)
