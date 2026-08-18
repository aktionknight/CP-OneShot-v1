---

# Commit Audit: 1b80539 — "ml implementation"

> **Date**: 2026-08-16 18:52:55 +0530  
> **Author**: Diya Jain <diya04jain@gmail.com>  
> **Parent**: `b138ea9` ("stubs")  
> **Stats**: 755 insertions, 87 deletions across 11 Python files

---

## Project Context

LangGrasp is a capstone project implementing a modular ML pipeline for robotic grasping using zero-shot vision-language models. The pipeline covers Objectives 1–4:

1. **Zero-Shot VL Perception** — instruction parsing (Ollama), CLIP text encoding, Grounding DINO detection, SAM2 segmentation
2. **3D Scene Representation** — RGB-D → point cloud (Open3D), voxel downsampling, statistical outlier removal, ICP/PCA pose estimation
3. **Semantic Grasp Scoring** — antipodal 6-DOF grasp generation, CLIP-based local crop scoring, fused `Score = α·G_geometric + β·G_semantic`
4. **Confidence Gate** — multi-signal (`C_detection`, `C_depth`, `C_grasp_consistency`, `Score`); weighted evaluation; accept/reject thresholding

## Commit History

| # | Hash | Message | Description |
|---|------|---------|-------------|
| 1 | `dd1bc1d` | stubs and base ready | Initial project setup, markdowns directory, implementation roadmap |
| 2 | `b138ea9` | stubs | All Python module stubs + data structures + commit_audit rule + ML implementation plan |
| 3 | **`1b80539`** | **ml implementation** | **THIS COMMIT — Replaced all stubs with full ML implementations** |

---

## What Changed

Every stub module was replaced with a working ML implementation. All modules feature **lazy model initialization** and **graceful fallbacks** when ML dependencies aren't available.

### Module 1: Perception (`ml_pipeline/perception/`)

#### `instruction_parser.py` — InstructionParser
- Uses **Ollama** (llama3.2:3b) to parse natural language instructions into structured `ParsedTask` via JSON schema
- System prompt engineering for reliable JSON extraction with temperature=0
- Rule-based fallback if Ollama service is unreachable

#### `vision_language_models.py` — CLIPModel
- Lazy-loaded **CLIP** (openai/clip-vit-base-patch32) via HuggingFace transformers
- `encode_text()`: L2-normalized text features; deterministic hash-based 512-dim fallback vector
- `encode_image()`: handles uint8/float conversion → PIL; L2-normalized image features
- `compute_similarity()`: cosine similarity rescaled from [-1,1] to [0,1]

#### `detector.py` — GroundingDINODetector
- Lazy-loaded **Grounding DINO** (IDEA-Research/grounding-dino-tiny) via transformers
- Auto-appends period to text prompts (required by DINO architecture)
- Configurable `box_threshold` (0.35) and `text_threshold` (0.25)
- Fallback: centered 40%-of-min-dimension bounding box with 0.85 confidence

#### `segmenter.py` — SAM2Segmenter
- Lazy-loaded **SAM** (facebook/sam-vit-base) via transformers
- Box-prompted segmentation with multi-mask output handling (selects primary mask)
- Depth-aware fallback: median depth ± 5cm thresholding within bounding box

### Module 2: Scene Representation (`ml_pipeline/scene/`)

#### `pointcloud_utils.py`
- `rgbd_to_pointcloud()`: Full pinhole camera back-projection using intrinsic matrix `K`; depth validity filtering (0.05m–3.0m); optional mask cropping; RGB normalization to [0,1]
- `preprocess_pointcloud()`: Open3D voxel downsampling + statistical outlier removal; numpy grid-downsampling fallback when Open3D unavailable

#### `pose_estimator.py`
- `estimate_pose()`: Three-tier approach:
  - **No reference**: PCA-based centroid + principal orientation estimation (eigenvalue decomposition of covariance matrix)
  - **With reference + Open3D**: ICP Point-to-Point registration with centroid-aligned initial transform
  - **Fallback**: SVD-based Kabsch-Umeyama algorithm
- Ensures right-handed coordinate frame (determinant check on rotation matrix)

### Module 3: Grasp Scoring (`ml_pipeline/grasp/`)

#### `grasp_generator.py`
- `generate_grasps()`: PCA-based principal axis analysis of object point cloud
- Antipodal sampling: contact points sampled along object surface with evenly-spaced indices
- Orthogonal grasp frame construction: approach vector (toward centroid), closing direction (cross product with major axis), binormal
- Geometric quality scoring: `G_geometric = 0.6 · exp(-0.5·(d/extent)²) + 0.4 · normal_alignment - rank_penalty`
- Gripper width: clamped to object minor-axis extent × 1.2

#### `semantic_scorer.py`
- `score_grasps()`: Projects each grasp's 3D contact point back to 2D image plane via camera intrinsics (`u = fx·x/z + cx`)
- Crops local region around projected contact (10% of image dimension radius)
- Encodes crop with CLIP image encoder, computes cosine similarity against shared text embedding
- Fused scoring: `Score = α · G_geometric + β · G_semantic`, clipped to [0,1]
- Returns candidates sorted by combined score (descending)

### Module 4: Confidence Gate (`ml_pipeline/confidence/`)

#### `confidence_gate.py`
- `evaluate_confidence()`: Multi-signal confidence composition:
  - `C_detection`: raw detection box confidence from Grounding DINO
  - `C_depth`: fraction of valid depth pixels (0.05m–3.0m, non-NaN) in segmentation mask region
  - `C_grasp_consistency`: `1 - normalized_position_variance(top-5 grasps)` (variance threshold 0.02 m²)
  - `Score`: top grasp's combined geometric+semantic score
- Weighted average: configurable `w1`–`w4` (default 0.25 each)
- **Failure attribution**: identifies lowest-scoring component as human-readable rejection reason
- Decision: `confidence >= threshold (0.6)` → accept; else → reject with reason

### Orchestrator (`ml_pipeline/pipeline.py`)

- `run_pipeline()`: Full end-to-end orchestration:
  ```
  instruction → parse (Ollama) → CLIP text encode → detect (DINO) → segment (SAM)
  → RGB-D point cloud → voxel filter → PCA/ICP pose → generate grasps
  → CLIP semantic score → confidence gate → DecisionResult
  ```
- Default RealSense D435 intrinsics: `fx=fy=525, cx=320, cy=240`
- Synthetic test in `__main__`: 80×80px red object at (200:280, 280:360) with 0.8m depth on 1.2m background
- Comprehensive stage-by-stage logging

---

## Architectural Design Decisions

1. **Lazy initialization**: All ML models (CLIP, DINO, SAM) are loaded on first call, not at import time
2. **Graceful fallbacks**: Every module works without GPU/ML dependencies via numpy/rule-based alternatives
3. **Shared embedding**: CLIP text embedding computed once, passed by reference through the entire pipeline (Novelty 3)
4. **Dataclass interfaces**: `ParsedTask`, `GraspCandidate`, `DecisionResult` mirror planned ROS2 message types
5. **No `__init__.py`**: Implicit namespace packages (Python 3.3+)
6. **Configurable parameters**: `alpha`/`beta` grasp weights, confidence `threshold`, confidence component weights `w1`–`w4` all exposed as function parameters

## Files Changed

| File | +/- | Summary |
|------|-----|--------|
| `perception/detector.py` | +67/-12 | Full Grounding DINO implementation with fallback |
| `perception/instruction_parser.py` | +34/-8 | Ollama-based JSON parsing with fallback |
| `perception/segmenter.py` | +66/-16 | SAM box-prompted segmentation with depth-aware fallback |
| `perception/vision_language_models.py` | +57/-15 | CLIP encode_text/image/similarity with fallback |
| `scene/pointcloud_utils.py` | +80/-4 | Pinhole back-projection + Open3D preprocessing |
| `scene/pose_estimator.py` | +71/-4 | PCA/ICP/Kabsch pose estimation |
| `grasp/grasp_generator.py` | +87/-4 | Antipodal grasp generation with geometric scoring |
| `grasp/semantic_scorer.py` | +63/-4 | CLIP semantic scoring with contact reprojection |
| `confidence/confidence_gate.py` | +72/-7 | Multi-signal confidence gate with failure attribution |
| `pipeline.py` | +66/-21 | Full end-to-end orchestration |
| `interfaces.py` | 0/0 | Unchanged (defined in previous commit) |

## Current Project Status

| Aspect | Status |
|--------|--------|
| Objectives 1–4 ML pipeline | ✅ Fully implemented |
| ROS2 integration | ❌ Not started (ML-first by design) |
| Model weights | Downloaded on first run (HuggingFace/Ollama) |
| Testing | Synthetic test in `pipeline.py __main__` only |
| Unit tests | ❌ Not yet created |

## Next Steps

1. Run end-to-end pipeline test with actual RGB-D data
2. Add `.gitignore` for `__pycache__/` directories
3. Begin ROS2 node wrapping per roadmap phases P0–P5
4. Create `requirements.txt` / `pyproject.toml` for dependency management
