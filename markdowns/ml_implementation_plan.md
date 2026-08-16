# LangGrasp ML/Agent Implementation Plan

This plan focuses exclusively on the Machine Learning and Agent pipeline for Objectives 1–4, ignoring the ROS2 wrapper boilerplate for now. However, it strictly maintains the intended data structures (ROS2 message equivalents) to ensure seamless translation to robot movements when ROS is integrated.

## 1. Core Data Structures (ROS Message Equivalents)
We will define Python `dataclasses` that mirror the ROS2 interfaces defined in the roadmap. This ensures the ML pipeline outputs what MoveIt2 and the robot need.

- `ParsedTask`: Target object, action, constraints.
- `GraspCandidate`: 6D Pose (position + quaternion), gripper width, geometric score, semantic score, combined score.
- `DecisionResult`: Accepted (bool), confidence score, reason, selected `GraspCandidate`.

## 2. Module Breakdown

### Module 1: Perception (`ml_pipeline/perception/`)
- **Instruction Parser**: Uses a local LLM or rule-based fallback to parse natural language into a `ParsedTask`.
- **Text Embedding**: Uses CLIP to generate the shared instruction embedding.
- **Detector**: Uses Grounding DINO to detect the `target_object_description` in the RGB image. Outputs bounding boxes and detection confidence.
- **Segmenter**: Uses SAM 2 to generate a segmentation mask for the bounding box.

### Module 2: Scene Representation (`ml_pipeline/scene/`)
- **PointCloud Builder**: Uses Open3D to convert RGB-D frames + camera intrinsics into a point cloud.
- **Object Extraction**: Crops the point cloud using the segmentation mask.
- **Pose Estimator**: Uses Open3D ICP to estimate the 6D pose of the object relative to the camera.

### Module 3: Grasp Scoring (`ml_pipeline/grasp/`)
- **Grasp Generator**: Interfaces with AnyGrasp (or a stub/fallback like Contact-GraspNet) to generate 6-DOF grasp candidates on the object point cloud. Outputs `G_geometric`.
- **Semantic Scorer**: Projects the grasp point back to the image, crops a region, generates a CLIP image embedding, and calculates cosine similarity against the instruction embedding. Outputs `G_semantic` and combined `Score`.

### Module 4: Confidence Gate (`ml_pipeline/confidence/`)
- **Evaluator**: Computes `Confidence = w1*C_detection + w2*C_depth + w3*C_grasp_consistency + w4*Score`.
- **Decision Logic**: Thresholds the confidence to return a `DecisionResult`.

## 3. Subagent Work Division
To accelerate development, we will divide the implementation among two subagents:

**Subagent A (Perception Agent):**
- Responsible for the `ml_pipeline/perception/` and `ml_pipeline/interfaces.py` (data structures).
- Will implement the Grounding DINO + SAM 2 pipeline and CLIP text encoding.

**Subagent B (Scene & Grasp Agent):**
- Responsible for `ml_pipeline/scene/`, `ml_pipeline/grasp/`, and `ml_pipeline/confidence/`.
- Will implement Open3D point cloud generation, ICP pose estimation, and the semantic grasp scoring logic + confidence evaluation.

Both agents will create stubbed interfaces where heavy deep learning models are required, allowing the pipeline to be tested end-to-end structurally before full model weights are loaded.
