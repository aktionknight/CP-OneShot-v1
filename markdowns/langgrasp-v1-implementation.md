# LangGrasp — Implementation Roadmap for Objectives 1–4
### Zero-Shot Vision-Language Perception → 3D Scene Representation → Semantic Grasp Scoring → Confidence-Based Decision Making
**Scope note:** This roadmap deliberately stops *before* Objective 5 (NBV / active perception). It covers only the perception → 3D representation → semantic grasping → confidence pipeline, ending at the point where a grasp is either accepted (handed to execution) or flagged low-confidence (would trigger NBV in a later phase, not built here). Everything is designed to be **ROS2-native from day one** so NBV and execution can be bolted on later without a rewrite.

---

## 1. Grounding This Roadmap in the Two Source Documents

| Source | What it contributes |
|---|---|
| `capstone-main.pdf` (LangGrasp proposal) | The five-agent conceptual architecture, the novelty claims (fused geometric+semantic grasp score, shared instruction embedding, confidence gating), the literature baseline (Lan-Grasp, GraspGPT, CROG, LGGD) |
| `Capstone-current.pdf` (7 objectives) | The concrete, gradable objective list. This document implements **Objectives 1–4 only**. |
| Reference architecture screenshot (Eagle-2 VLM + DiT block diffusion policy — this is the **NVIDIA GR00T N1 / Isaac GR00T** pattern) | The monolithic VLA baseline we are explicitly *not* copying, but must critically improve on (Section 3) |
| LeRobot arm diagram (6-DOF: J1 base yaw, J2 shoulder pitch, J3 elbow pitch, J4 wrist roll, J5 wrist pitch, J6 gripper rotation, with torque vectors τ) | The physical embodiment our output layer must target — a **6-DOF serial manipulator**, not a mobile or dual-arm humanoid |

---

## 2. Critical Analysis: Why NOT the GR00T-style Monolithic VLA (the screenshot)

The screenshot shows the standard **frozen-VLM + diffusion-transformer action head** pattern (Eagle-2 VLM → cross-attention DiT blocks → action decoder → motor action, with State/Action encoders as the only "embodiment-specific" modules). This is architecturally elegant but has three properties that work *against* a capstone project and against the LangGrasp thesis:

1. **It is end-to-end and opaque.** Vision, language grounding, geometric grasp quality, and action generation are fused inside one diffusion transformer. If the robot grasps the wrong object, or grasps the right object incorrectly, there is no way to tell whether perception, language grounding, or the action head failed — you can only look at the final motor trajectory. LangGrasp's entire thesis (Novelty 4, "monolithic architectural fragility") is a direct rebuttal of this.
2. **It requires training data the project does not have.** DiT action heads of this kind are trained on tens-of-thousands of teleoperated demonstration episodes per embodiment (this is precisely why the diagram marks the Vision Encoder and Eagle-2 VLM as *frozen* and *pre-trained* — only the action encoder/decoder are trained per-robot). A 13-week capstone with a single 6-DOF arm cannot collect that data. Objectives 1–4 are explicitly **zero-shot / training-free**, which this architecture is not.
3. **Grasping is implicit, not scored.** The diffusion policy never produces an explicit, inspectable grasp candidate with a quality number — it directly regresses `a_t ... a_{t+H-1}` action chunks. There is nothing to threshold for "confidence-gated" behaviour (Objective 4) because confidence isn't a first-class output of the model.

**What LangGrasp keeps from the GR00T pattern (the parts worth borrowing):**
- **Frozen, pre-trained backbones wherever possible** — we also freeze our VLM/CLIP/detector weights; the only thing that should ever need fine-tuning later is embodiment-specific calibration (hand-eye transform, gripper geometry), exactly like the diagram's green "Embodiment-Specific Module" boxes.
- **A shared conditioning signal propagated through the stack** — the diagram feeds the same VLM embedding into every DiT block via cross-attention; LangGrasp's Novelty 3 (shared instruction embedding) is the modular equivalent of this, computed once and passed by reference through ROS2 messages instead of re-encoded per stage.
- **Explicit separation of "what changes per robot" vs "what is universal.**" We adopt this literally: Sections 6–9 below mark every module as either *universal (reusable across any 6-DOF arm)* or *embodiment-specific (this LeRobot arm only)*.

**Net improvement LangGrasp offers over the screenshot's architecture, for Objectives 1–4 specifically:**
| Property | GR00T-style monolithic VLA | LangGrasp modular pipeline (this roadmap) |
|---|---|---|
| Training data required | Large teleop dataset per embodiment | **Zero** — all models used off-the-shelf, zero-shot |
| Explicit grasp confidence | Not exposed | First-class `grasp_confidence` field, ROS2 topic, thresholded |
| Failure attribution | Impossible (single black box) | Per-agent: detection failure vs. segmentation failure vs. grasp-geometry failure vs. semantic-mismatch failure are all separately loggable |
| Swappable components | No — retrain the whole DiT stack | Yes — e.g. swap Grounding DINO → OWLv2, or CLIP → SigLIP2, independently |
| Compute footprint | Needs the VLM + DiT resident and running per action chunk (10s of Hz) | Runs perception once per instruction/scene, not per control tick — far lighter for a single-workstation GPU |
| Language use | Fused implicitly into cross-attention weights | Explicit CLIP cosine-similarity term in the grasp score — auditable, tunable (α, β) |

---

## 3. Physical Target Platform (from the kinematic diagram)

The roadmap is built around the **actual arm**, not a generic simulated embodiment:

- **6 revolute joints**, serial chain: `J1 (base yaw, θ1) → J2 (shoulder pitch, θ2) → J3 (elbow pitch, θ3) → J4 (wrist roll, θ4) → J5 (wrist pitch, θ5) → J6 (gripper rotation, θ6)`
- Link lengths `L1, L3, L4` and torque vectors `τ1, τ3, τ4, τ6` are labelled on the diagram — these belong in a **URDF/Xacro** description (`langgrasp_description` package) with correct joint limits and a matching `ros2_control` hardware interface, since every downstream frame transform (camera → gripper, object → base_link) depends on this being accurate.
- Standard parallel-jaw or servo-driven gripper at the J6 flange (consistent with LeRobot's typical low-cost arm hardware, e.g. SO-101/Koch-style arms) — grasp candidates therefore only need **6-DOF pose + a scalar gripper-width/aperture**, not full dexterous joint configurations. This simplifies the Grasp Scoring output message considerably (Section 8).

This matters directly for Objectives 1–4: object 6D poses (Objective 2) must be published in `base_link` frame (via TF2, not camera frame) so that the grasp score (Objective 3) and confidence gate (Objective 4) are expressed in the same frame the arm's kinematic chain expects, with zero extra transform logic needed at execution time later.

---

## 4. ROS2 as the System Backbone

Every agent from the original proposal becomes a **ROS2 node** (or nodes) in its own package, communicating over topics/services/actions instead of in-process function calls. This is a direct, load-bearing improvement over the proposal's original design, which was vaguer about inter-agent "structured interfaces." Concretely:

- **Nodes, not threads.** Each of the 4 objectives = one composable ROS2 (Python `rclpy`, `Jazzy`/`Kilted` target) lifecycle node. This gives you free process isolation, independent restart, and `ros2 topic echo` inspectability for debugging — directly serving Novelty 4 (diagnosability).
- **TF2** owns every frame transform: `camera_link → base_link → object_frame → grasp_frame`. No hand-rolled matrix math outside TF2.
- **`sensor_msgs`, `vision_msgs`, `moveit_msgs`** are used verbatim wherever they already fit, instead of inventing custom types — this keeps the system compatible with `MoveIt2`/`ros2_control` for Objective 5+ later without redesign.
- Custom interfaces only where ROS2 has no equivalent (semantic score, confidence-gate decision) — defined once in a `langgrasp_interfaces` package.

### 4.1 Node-per-Objective Map

| Objective | ROS2 Package | Node(s) | Type |
|---|---|---|---|
| 1. Zero-Shot VL Perception | `langgrasp_perception` | `instruction_parser_node`, `detector_segmenter_node` | Standard node + lifecycle node |
| 2. 3D Scene Representation | `langgrasp_scene` | `pointcloud_builder_node`, `pose_estimator_node` | Lifecycle node (owns TSDF/OctoMap state) |
| 3. Semantic Grasp Scoring | `langgrasp_grasp` | `grasp_candidate_node`, `semantic_scorer_node` | Standard node |
| 4. Confidence Decision | `langgrasp_confidence` | `confidence_gate_node` | Standard node, tiny — mostly a thresholding service |

All four packages sit under one colcon workspace, `langgrasp_ws`, alongside `langgrasp_description` (URDF from Section 3) and `langgrasp_interfaces` (custom messages).

---

## 5. Objective 1 — Zero-Shot Vision-Language Perception Pipeline

**Goal:** natural-language instruction (text) + RGB-D frame → open-vocabulary detections + segmentation masks, no task-specific training.

### 5.1 Technology selection (researched, current as of 2026)

| Stage | Recommended | Why (evidence-based) | Alternative / fallback |
|---|---|---|---|
| Instruction parsing → structured JSON (target object, action, constraints) | A small local LLM via **Ollama** (e.g. Llama-3.x 8B) *or* GPT-4-class API call, exactly as the proposal specifies | Keeps this stage swappable; JSON schema is the real contract, not the model | Rule-based slot filler as offline fallback if no LLM access during demo |
| Shared instruction embedding | **CLIP ViT-L/14** text encoder (OpenAI or OpenCLIP) — matches the encoder used later for semantic grasp scoring (Objective 3), so embeddings are directly comparable | Consistency between detection-time and grasp-time embeddings is required for Novelty 3 (shared embedding) | SigLIP2 text tower — slightly stronger zero-shot alignment in recent benchmarks, but requires re-validating cosine-similarity thresholds if swapped in |
| Open-vocabulary object detection | **Grounding DINO 1.5** (Pro/Edge) | It is the current accuracy leader for open-set/zero-shot text-conditioned detection and is what the original literature review already cites; 1.5 improves zero-shot COCO/LVIS AP over the 1.0 version used implicitly in the proposal | **YOLO-World** if inference latency on the workstation GPU becomes a bottleneck (throughput leader, small accuracy trade-off) |
| Segmentation | **SAM 2 / SAM 2.1** (not the original SAM) | SAM2 is materially faster (Meta reports large speedups over SAM1) and adds a memory mechanism that lets one first-frame mask be tracked across subsequent RGB-D frames during a multi-step manipulation sequence — directly useful once Objective 5 (NBV, re-scanning) is added later | Grounded-SAM prebuilt pipeline (Grounding DINO + SAM in one repo) to cut integration time |

### 5.2 ROS2 interface design

```
Topics (published):
  /langgrasp/instruction_text            (std_msgs/String)          -- raw operator input
  /langgrasp/parsed_task                 (langgrasp_interfaces/ParsedTask)  -- structured JSON-equivalent
  /langgrasp/instruction_embedding       (langgrasp_interfaces/EmbeddingVector) -- CLIP text embedding, shared downstream
  /langgrasp/detections                  (vision_msgs/Detection2DArray)   -- Grounding DINO boxes + labels + scores
  /langgrasp/segmentation_mask           (sensor_msgs/Image, mono8)       -- SAM2 mask for the top detection

Subscribed:
  /camera/color/image_raw                (sensor_msgs/Image)         -- Intel RealSense RGB stream
  /camera/aligned_depth_to_color/image_raw (sensor_msgs/Image)       -- depth, aligned by realsense2_camera driver
```

`langgrasp_interfaces/ParsedTask.msg`:
```
string target_object_description
string action              # "pick", "place", "hand_over", "sort"
string[] constraints        # e.g. ["fragile", "handle_only", "upright"]
uint8 priority
```

The Intel RealSense feed comes directly from the well-maintained `realsense2_camera` ROS2 driver package — this is the standard, actively supported way to get RGB + aligned depth + camera_info into ROS2, and it already publishes the correct `sensor_msgs/CameraInfo` needed for Objective 2's point-cloud back-projection.

---

## 6. Objective 2 — 3D Scene Representation from RGB-D

**Goal:** turn the RGB-D + camera intrinsics into a metrically correct 3D representation, and localize the segmented object as a 6D pose in the robot's `base_link` frame.

### 6.1 Technology selection

| Stage | Recommended | Why |
|---|---|---|
| RGB-D → point cloud | **Open3D** (`RGBDImage.create_from_color_and_depth` → `create_from_rgbd_image`) | Already specified in the proposal, remains the standard, actively maintained Python 3D library; integrates cleanly with a ROS2 node via `sensor_msgs/PointCloud2` conversion helpers |
| Volumetric fusion (for later NBV compatibility, built but idle in this phase) | **TSDF via Open3D's `ScalableTSDFVolume`** as the primary representation, **OctoMap** kept as an optional secondary occupancy layer | The current objective list (Objective 2) explicitly names "TSDF/OctoMap" — TSDF gives smoother surfaces for pose refinement now; OctoMap is what Objective 5 (NBV, out of scope here) will need later for raycasting information gain. Building the OctoMap publisher now (even if unused until NBV) avoids an architecture change later. |
| Segmented object extraction | Crop the fused point cloud using the SAM2 mask projected through camera intrinsics | Standard mask→point-cloud crop, no extra model needed |
| 6D pose estimation | **ICP alignment** (Open3D `registration_icp`, point-to-plane) against either (a) a coarse primitive/bounding-box prior when no CAD model exists (typical zero-shot case), or (b) a retrieved mesh when available | Matches the proposal's stated method; ICP is training-free, which preserves the zero-shot claim. For textured/glossy zero-shot objects where geometry-only ICP is fragile, log confidence separately (feeds Objective 4) rather than trying to "fix" pose accuracy with a learned model (out of scope) |
| Frame transform | **TF2**: publish `object_frame` relative to `camera_link`, and let TF2's existing `camera_link → base_link` static/kinematic chain (from the URDF in Section 3) resolve the object pose into `base_link` automatically | Removes all manual extrinsic-calibration math from application code — hand-eye calibration becomes a *one-time* static or `robot_state_publisher`-driven transform, not per-frame logic |

### 6.2 ROS2 interface design

```
Topics (published):
  /langgrasp/scene_pointcloud         (sensor_msgs/PointCloud2)      -- fused scene cloud (Open3D → ROS2 bridge)
  /langgrasp/object_pointcloud        (sensor_msgs/PointCloud2)      -- segmented target only
  /langgrasp/object_pose              (geometry_msgs/PoseStamped, frame_id="base_link")
  /langgrasp/scene_tsdf_occupancy     (octomap_msgs/Octomap)         -- built now, consumed later by NBV (Obj. 5)

TF2:
  base_link -> camera_link            (from URDF + hand-eye calibration, static or dynamic if arm-mounted camera)
  camera_link -> object_frame         (published by pose_estimator_node per detection)
```

Publishing `object_pose` already in `base_link` (via TF2, not camera frame) is the detail that makes Objective 3/4 outputs directly consumable by `MoveIt2` later with zero extra transform code.

---

## 7. Objective 3 — Semantic-Aware Grasp Scoring

**Goal:** generate 6-DOF grasp candidates on the segmented object and rank them with `Score = α·G_geometric + β·G_semantic`, where `G_semantic` comes from CLIP similarity between the grasp-region image crop and the (shared) instruction embedding.

### 7.1 Technology selection

| Stage | Recommended | Why |
|---|---|---|
| Grasp candidate generation | **AnyGrasp** (primary) | Current benchmarks show AnyGrasp as the strongest general-purpose, training-free-at-inference 6-DoF grasp generator for cluttered/unseen objects, and it directly outputs a per-grasp geometric quality score usable as `G_geometric` without extra engineering. It also natively supports RGB-D input and is designed for exactly this "unseen object, single workstation GPU" setting. |
| Fallback / open-license alternative | **Contact-GraspNet** or **GraspNet-1Billion baseline model** | AnyGrasp's license requires registration for non-commercial research use; keep Contact-GraspNet as a drop-in fallback with no licensing friction for coursework submission, at some cost to accuracy/robustness in clutter |
| Semantic scoring | **CLIP ViT-L/14 image encoder**, same checkpoint family as the text encoder from Objective 1 | Required for embedding-space consistency (cosine similarity is only meaningful if both towers came from the same joint training run) |
| Grasp-region crop | Reproject the grasp contact point (from AnyGrasp's 6D pose) back into the RGB image plane using the same camera intrinsics from Objective 2, crop a small patch (e.g. gripper-width-scaled box) around it | Keeps `G_semantic` genuinely local to *where* the gripper will contact, not the whole object — this is what differentiates this scoring approach from Lan-Grasp's whole-object-then-region-later sequencing (see Section 2/Novelty 1 of the proposal) |

**Formula (unchanged from proposal, now with a concrete pipeline behind it):**
```
Score_i = α · G_geometric_i + β · G_semantic_i
G_geometric_i  = AnyGrasp's native quality score for candidate i   (already ∈ [0,1]-ish, normalize if needed)
G_semantic_i   = cosine_similarity( CLIP_image(crop_i), CLIP_text(instruction_embedding) )   -- rescale to [0,1]
α = β = 0.5 default, exposed as a ROS2 parameter (not hardcoded) so it can be tuned/ablated per Objective 5's evaluation plan
```

### 7.2 ROS2 interface design

```
Topics (published):
  /langgrasp/grasp_candidates         (langgrasp_interfaces/GraspCandidateArray)
  /langgrasp/best_grasp                (moveit_msgs/Grasp)   -- top-ranked candidate, in STANDARD MoveIt2 format

Parameters (dynamically reconfigurable):
  ~alpha_geometric  (double, default 0.5)
  ~beta_semantic    (double, default 0.5)
```

`langgrasp_interfaces/GraspCandidateArray.msg`:
```
GraspCandidate[] candidates

# GraspCandidate.msg
geometry_msgs/PoseStamped grasp_pose
float32 gripper_width
float32 g_geometric
float32 g_semantic
float32 score
```

**Why publish `best_grasp` as `moveit_msgs/Grasp` (not a custom type):** this is the single highest-leverage ROS2 decision in the whole roadmap. `moveit_msgs/Grasp` already contains `grasp_pose` (`geometry_msgs/PoseStamped`), `grasp_quality` (float64), `pre_grasp_approach`/`post_grasp_retreat` (`moveit_msgs/GripperTranslation`), and pre/post grasp posture trajectories. By emitting this type now, the Objective-5/6 execution stage can hand the message straight to `MoveGroupInterface`/`moveit_msgs::srv::GraspPlanning` with **no adapter code**, and it means this project's output is compatible with the community's existing `ros2_grasp_library` pattern rather than a bespoke format only this project understands.

---

## 8. Objective 4 — Confidence-Based Decision Making

**Goal:** a module that evaluates perception + grasp reliability using detection confidence, depth quality, and grasp consistency, and outputs a clear accept/reject decision (in this phase — since NBV is out of scope, "reject" simply means "flag for operator / log," not yet "trigger NBV").

### 8.1 Confidence composition (concrete, not just "a score")

This objective is the one place the current proposal is vaguest ("evaluates ... reliability" with no formula given), so this roadmap makes it concrete and extensible:

```
Confidence = w1 · C_detection + w2 · C_depth + w3 · C_grasp_consistency + w4 · Score(from Obj.3)

C_detection          = Grounding DINO's own softmax/box confidence for the accepted detection
C_depth               = fraction of valid (non-NaN, non-zero) depth pixels inside the segmentation mask
                        -- a direct, cheap proxy for "did the RealSense actually see this object cleanly"
                        -- (RealSense IR-stereo depth is known to degrade on transparent/reflective/thin objects,
                           so this term catches exactly the failure mode the base project's hardware is prone to)
C_grasp_consistency  = agreement between the top-K AnyGrasp candidates
                        (e.g. 1 - normalized pose variance among top-5 scored grasps;
                         low variance = the generator is confident about *where* to grasp)
Score                = the α/β semantic+geometric score from Objective 3 itself

w1..w4 sum to 1, all exposed as ROS2 parameters
```

This is deliberately built as a **weighted, inspectable combination of already-available signals** rather than a new learned confidence model — preserving the zero-shot, no-additional-training constraint that runs through Objectives 1–3.

### 8.2 Decision logic (this phase only — NBV explicitly deferred)

```
if Confidence >= threshold (default 0.6, matches the proposal's Active Perception threshold so it's a drop-in
                             replacement point later):
      publish DecisionResult{ accepted = true, grasp = best_grasp }
      -> ready to hand to Objective 5/6 (MoveIt2 execution) in a later phase
else:
      publish DecisionResult{ accepted = false, reason = <lowest-scoring component>, grasp = best_grasp }
      -> in THIS phase: log + surface to an operator/dashboard (e.g. rqt or a simple web view)
      -> in the FUTURE phase (Objective 5, not built here): this exact "else" branch is where the
         NBV subroutine gets attached, with zero changes needed to Objectives 1–4
```

Notice the branch is intentionally shaped as the exact hook Objective 5 will need — this is the exposed "extension point" called out in Section 10.

### 8.3 ROS2 interface design

```
Service (not just a topic, since a decision is a discrete request/response the pipeline should synchronously wait on):
  /langgrasp/evaluate_confidence     (langgrasp_interfaces/srv/EvaluateConfidence)

Topics (published, for logging/monitoring/rqt):
  /langgrasp/confidence_breakdown    (langgrasp_interfaces/ConfidenceBreakdown)
  /langgrasp/decision                (langgrasp_interfaces/DecisionResult)
```

`langgrasp_interfaces/srv/EvaluateConfidence.srv`:
```
langgrasp_interfaces/GraspCandidateArray candidates
sensor_msgs/Image depth_mask_region
vision_msgs/Detection2D detection
---
langgrasp_interfaces/DecisionResult result
```

`langgrasp_interfaces/DecisionResult.msg`:
```
bool accepted
float32 confidence
string reason              # empty if accepted; else "low_detection_conf" | "sparse_depth" | "inconsistent_grasps" | "low_semantic_score"
moveit_msgs/Grasp grasp
```

Using a **service** here (not just a topic) is deliberate: this is the one place in the Objective 1–4 pipeline where a downstream consumer needs a synchronous yes/no before doing anything physical — exactly the kind of call that should block and return, not just be observed asynchronously.

---

## 9. End-to-End Data Flow (Objectives 1–4 only)

```
[operator text] ──► instruction_parser_node ──► /parsed_task, /instruction_embedding
                                                          │
[RealSense RGB-D] ──► detector_segmenter_node ◄──────────┘
        │                     │
        │           /detections, /segmentation_mask
        ▼                     ▼
   pointcloud_builder_node ──► /scene_pointcloud, /scene_tsdf_occupancy (idle, for future Obj.5)
        │
        ▼
   pose_estimator_node ──► /object_pose (base_link, via TF2) ──► /object_pointcloud
                                                          │
                                                          ▼
                                            grasp_candidate_node (AnyGrasp)
                                                          │
                                                          ▼
                                           semantic_scorer_node (CLIP) ──► /grasp_candidates, /best_grasp
                                                          │
                                                          ▼
                                            confidence_gate_node ──► /decision
                                                          │
                                     ┌────────────────────┴─────────────────────┐
                              accepted = true                          accepted = false
                     (hand to Objective 5/6, MoveIt2 —              (log + surface to operator;
                      NOT built in this phase)                       exact hook for future NBV)
```

---

## 10. What This Roadmap Extends Beyond the Original Proposal

These are concrete additions/upgrades relative to `capstone-main.pdf`'s Section 7 methodology, justified by the research above:

1. **ROS2-native messages throughout, not custom JSON/dict passing.** The proposal describes agents communicating through "structured interfaces" abstractly; this roadmap pins that down to real, standard ROS2 types (`vision_msgs`, `geometry_msgs`, `moveit_msgs`, `octomap_msgs`) wherever one already exists, so the eventual Objective 5/6 execution stack needs zero adapter code.
2. **TF2-based frame management** replaces ad hoc extrinsic-matrix code — this was implicit/unstated in the original methodology and is a real robustness gain given the multi-agent, multi-process design.
3. **SAM2 instead of SAM1** for segmentation — the original literature review (Section 4, GraspGPT/CROG discussion) predates SAM2's release cadence; SAM2's memory mechanism is also a natural fit for the eventual NBV re-scan loop.
4. **AnyGrasp as primary grasp generator** (with Contact-GraspNet fallback) — the proposal leaves the choice open ("GraspNet or AnyGrasp"); this roadmap picks AnyGrasp as primary based on current bin-clearing/robustness benchmarks on unseen objects, which is precisely this project's target scenario, while keeping an unencumbered fallback for licensing reasons.
5. **A concrete, componentized confidence formula** (Section 8.1) where the original proposal only said "evaluates perception and grasp reliability" without specifying the composition — this makes Objective 4 implementable and ablatable (each `wᵢ` can be zeroed independently for the eventual ablation study in Objective 5/7).
6. **Explicit accept/else decision branch shaped as the exact hook for NBV** — so Objective 5 becomes an additive change (attach a new node to the `else` branch) rather than a pipeline redesign.
7. **`moveit_msgs/Grasp` as the terminal output type of Objective 3**, deliberately chosen so the project's final deliverable for Objectives 1–4 is *directly executable* by a standard `MoveIt2` planning call the moment Objective 5/6 begin, with no format translation layer.
8. **URDF/`ros2_control`-first embodiment description**, driven directly by the arm's actual kinematic diagram (Section 3) rather than treating the "existing hardware integration" as an opaque given — this closes the gap between the proposal's paper-level system diagram and something that will actually run on this specific 6-DOF arm.

---

## 11. Step-by-Step Implementation Roadmap (Objectives 1–4 only)

| Phase | Weeks (suggested) | Deliverable | Exit criteria |
|---|---|---|---|
| **P0 — Foundation** | 1 | `langgrasp_description` (URDF from Section 3), `langgrasp_interfaces` package skeleton, RealSense driver bringup, base_link↔camera_link TF verified | `ros2 run tf2_tools view_frames` shows a clean, correct chain; `rviz2` shows correct point cloud alignment on a static test object |
| **P1 — Objective 1** | 2–3 | `langgrasp_perception` package: instruction parser + Grounding DINO 1.5 + SAM2 nodes | Given 5 held-out instructions on unseen tabletop objects, correct object is boxed+segmented ≥ 80% of trials |
| **P2 — Objective 2** | 3–4 | `langgrasp_scene` package: Open3D point cloud + TSDF fusion + ICP pose estimation, published in `base_link` | Estimated object pose within a few cm of hand-measured ground truth on 5 test objects |
| **P3 — Objective 3** | 5–6 | `langgrasp_grasp` package: AnyGrasp candidate generation + CLIP semantic scoring + combined `Score` | Semantic score measurably discriminates between "grasp the handle" vs "grasp the blade" style instructions on the same object (qualitative + logged cosine similarities) |
| **P4 — Objective 4** | 6–7 | `langgrasp_confidence` package: weighted confidence service + decision publishing | Confidence score correlates with manually-labelled "would a human trust this grasp?" judgments on a held-out test set; low-confidence cases are correctly the ones with occlusion/poor depth |
| **P5 — Integration & Ablation Prep** | 7–8 | Full launch file chaining P1–P4 end to end on live RealSense feed; rqt/RViz dashboard for `/decision`, `/confidence_breakdown` | One `ros2 launch langgrasp_bringup pipeline.launch.py` takes a typed instruction to a published `best_grasp` + `decision`, fully observable via standard ROS2 tools, with **no NBV/execution code present** — clean handoff point for later objectives |

---

## 12. Immediate Next Steps (once you approve this roadmap)

1. Scaffold the colcon workspace and the five packages named in Section 4.1.
2. Write `langgrasp_interfaces` message/service definitions from Sections 5.2, 6.2, 7.2, 8.3 verbatim.
3. Bring up `realsense2_camera` + the URDF from Section 3 and confirm TF2 correctness *before* writing any perception code — this is the dependency everything else sits on.
4. Implement Objective 1 first (it has no dependency on the other three and is independently demoable).

*This document intentionally excludes any NBV/OctoMap raycasting logic, MoveIt2 trajectory execution, or multi-agent orchestration beyond Objectives 1–4, per your instructions — those remain Objective 5/6/7 territory for a later roadmap.*
