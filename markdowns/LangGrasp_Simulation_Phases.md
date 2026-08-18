# LangGrasp — Simulation & No-ROS Validation Roadmap
### Testing `ml_pipeline` (Objectives 1–4) with BlenderProc, before any ROS2 wiring

**Assumption note:** this is built directly against the module layout visible in your `ml_pipeline/` tree (`perception/{detector, instruction_parser, segmenter, vision_language}`, `scene/`, `grasp/{grasp_generator, semantic_scorer}`, `confidence/confidence_gating`, plus `interfaces.py` and `pipeline.py` at the root). Where I can't see actual function signatures inside a file, I describe the *contract* it should expose rather than guessing internals — adjust names to match what's already there.

---

## 1. Why simulate before ROS2

Your `ml_pipeline` package is already structured as plain, ROS-agnostic Python (no `rclpy` imports needed to run `pipeline.py` directly) — that was the right call, because it means the simulation harness below is not a detour, it's just a different **data source** feeding the exact same code that will later sit behind ROS2 topics. Nothing here gets thrown away when ROS2 integration starts; `pipeline.py` stays the same, only *what calls it* changes (a Blender-rendered frame now, a `sensor_msgs/Image` callback later).

---

## 2. Mapping current structure → what each phase validates

| Existing module | Maps to Objective | What the simulation phase needs to prove | Ground truth BlenderProc must provide |
|---|---|---|---|
| `perception/instruction_parser.py` | Obj 1 (task parsing) | Correctly extracts target object + action + constraints from text | None needed (text-only, no scene dependency) |
| `perception/vision_language.py` | Obj 1 / shared embedding | CLIP text & image towers loaded correctly, embeddings comparable | Rendered RGB crop of a known object |
| `perception/detector.py` | Obj 1 (detection) | Correct bounding box for the instructed object among distractors | Scene object list + 2D bbox ground truth |
| `perception/segmenter.py` | Obj 1 (segmentation) | Clean mask on the detected object, not bleeding into neighbors | Instance segmentation mask (BlenderProc gives this natively) |
| `scene/` (point cloud + pose) | Obj 2 | 3D pose estimate close to true pose; depth validity check works | Ground-truth 6D object pose, perfect depth map |
| `grasp/grasp_generator.py` | Obj 3 (geometric) | Plausible grasp candidates generated on the segmented cloud | Object mesh with correct scale/orientation |
| `grasp/semantic_scorer.py` | Obj 3 (semantic) | Score correctly discriminates grasp region by instruction (e.g. handle vs. blade) | A mesh with a **taggable sub-part** (see Phase 4) |
| `confidence/confidence_gating.py` | Obj 4 | Confidence drops correctly under occlusion/poor depth/inconsistent grasps | Deliberately degraded scenes (Phase 5) |
| `interfaces.py` | all | Data classes match what BlenderProc output can populate them with | — |
| `pipeline.py` | all | End-to-end run: text + rendered frame → final `DecisionResult`, no crashes, sane values at each stage | Full scene package (RGB, depth, intrinsics, masks, poses) |

This table *is* your test plan — each row becomes one script in the new `sim/` package below.

---

## 3. New folder to add (does not touch `ml_pipeline/`)

```
capstone/
  .agents/
  markdowns/
  ml_pipeline/                # unchanged — this is what gets tested
    interfaces.py
    pipeline.py
    perception/ ...
    scene/ ...
    grasp/ ...
    confidence/ ...
  sim/                         # NEW — everything Blender/BlenderProc-related lives here
    blender_scenes/
      scene_basic_pick.py         # BlenderProc script: 1 target + 0-2 distractors, neutral lighting
      scene_occluded.py           # target partially behind an occluder object
      scene_low_light.py          # dim/harsh lighting, tests depth + detection confidence degradation
      scene_semantic_grasp.py     # object with a tagged sub-part (e.g. mug handle) for Obj.3 testing
      scene_configs/               # YAML/JSON: object assets, camera radius, light presets, instruction text
    assets/
      meshes/                      # .obj/.blend/.ply models — start with 5-10 household objects (mug, knife,
                                    #   bottle, box, bowl) sourced from ShapeNet/YCB or free Blender asset sites
      hdris/                       # a couple of HDRI environment maps for lighting variety (optional, improves realism)
    outputs/
      <scene_name>/
        rgb.png
        depth.exr
        segmap.png
        camera_intrinsics.json
        gt_pose.json
        gt_grasp_region.json       # only for scene_semantic_grasp.py — which mesh vertices/faces = "handle"
    runners/
      run_perception_test.py       # loads one sim output, calls ml_pipeline.perception.*, prints/asserts results
      run_scene_test.py            # calls ml_pipeline.scene.*, compares estimated pose vs gt_pose.json
      run_grasp_test.py            # calls ml_pipeline.grasp.*, visualizes candidates + scores
      run_confidence_test.py       # calls ml_pipeline.confidence.*, checks accept/reject against expected outcome
      run_full_pipeline.py         # calls ml_pipeline.pipeline.run(...) end-to-end on a sim output folder
    metrics/
      report.py                    # aggregates results across all sim scenes into one table/markdown for your report
    visualize.py                    # Open3D viewer: point cloud + grasp arrows + confidence overlay text
```

---

## 4. Phase-by-Phase Plan

### Phase 0 — Environment Setup (½ day)
1. `pip install blenderproc` inside the same environment `ml_pipeline` already uses (or a dedicated venv if dependency conflicts appear — BlenderProc bundles its own Blender install on first run).
2. Run `blenderproc quickstart` once to confirm it renders a default cube RGB+depth successfully — this validates the install before you write real scenes.
3. Collect 5–10 free household object meshes (mug, knife, bottle, box, bowl) — YCB Object Set meshes or ShapeNet are the standard choice here and match what most grasp-generator baselines (AnyGrasp/Contact-GraspNet) were validated against, so your grasp candidates will look "in-distribution."
4. Drop meshes into `sim/assets/meshes/`.

**Exit criterion:** `blenderproc run sim/blender_scenes/scene_basic_pick.py` produces an RGB PNG + depth EXR you can open.

---

### Phase 1 — Basic Scene → Perception Smoke Test (Obj. 1)
**Blender side (`scene_basic_pick.py`):**
- Load 1 target object + up to 2 distractor objects from `assets/meshes/`, place on a simple ground plane with `blenderproc.object.sample_poses` (physics-based, avoids overlap).
- Add a plain area light + one camera at a fixed, table-facing angle (mimic where your RealSense will actually sit relative to the arm).
- Export: `rgb.png`, `depth.exr`, `segmap.png` (per-instance), `camera_intrinsics.json` (from `bproc.camera.get_intrinsics_as_K_matrix()`), and a `scene_manifest.json` listing which object is "target" and the ground-truth 2D bbox.

**Python side (`runners/run_perception_test.py`):**
- Load `rgb.png` + a hardcoded instruction string (e.g. `"pick up the mug"`).
- Call `instruction_parser` → assert it extracts `target_object_description="mug"`.
- Call `detector` on `rgb.png` → compare returned bbox to `scene_manifest.json`'s ground-truth bbox (IoU metric).
- Call `segmenter` → overlay predicted mask vs. `segmap.png` ground truth, report IoU.

**Exit criterion:** ≥ 80% detection IoU and ≥ 80% mask IoU across 10 rendered variants (vary object choice, position, distractor count).

---

### Phase 2 — 3D Scene Reconstruction Test (Obj. 2)
**Blender side:** reuse `scene_basic_pick.py`, additionally export `gt_pose.json` — the target object's true position + rotation in the camera frame (`bproc.object.get_local2world_mat()` gives this directly, no manual math).

**Python side (`runners/run_scene_test.py`):**
- Back-project `rgb.png` + `depth.exr` + `camera_intrinsics.json` into a point cloud using the same `scene/` module code your ROS2 node will use.
- Crop to the segmented target using `segmap.png`.
- Run your ICP pose estimation → compare estimated pose to `gt_pose.json` → report position error (cm) and rotation error (degrees).

**Exit criterion:** median position error under a few cm, median rotation error under ~10°, across varied object orientations. This becomes your quantitative Objective 2 result for the report — something you cannot easily get from a real camera without a motion-capture rig.

---

### Phase 3 — Grasp Generation + Geometric Score Test (Obj. 3, geometric half)
**Blender side:** no new scene needed yet — reuse Phase 1/2 outputs.

**Python side (`runners/run_grasp_test.py`):**
- Feed the cropped object point cloud into `grasp_generator` → get candidate grasps.
- Sanity-check candidates are physically plausible: gripper-width within your actual gripper's max aperture, approach vector not intersecting the table plane.
- Visualize with `sim/visualize.py` (Open3D): point cloud + top-5 grasp candidates as colored gripper-frame widgets, ranked by `g_geometric`.

**Exit criterion:** visually inspect 10 scenes — grasp candidates should cluster on graspable regions (rim of a bowl, body of a bottle), not floating in space or clipping through the mesh.

---

### Phase 4 — Semantic Grasp Scoring Test (Obj. 3, semantic half) — the differentiator demo
This is the phase that actually demonstrates your project's core novelty, so it deserves its own scene type.

**Blender side (`scene_semantic_grasp.py`):**
- Use an object with a clearly distinct graspable sub-part — a mug (handle vs. body) or a knife (handle vs. blade) are the cleanest choices.
- Tag the sub-part in Blender by assigning it a **separate material/vertex group** before export (e.g. `handle` material slot vs. `body` material slot) — BlenderProc can export per-material segmentation, giving you `gt_grasp_region.json` mapping mask pixels to "handle" vs. "not handle" without any manual annotation.

**Python side (`runners/run_grasp_test.py`, extended):**
- Run the pipeline twice on the *same* rendered scene with two different instructions:
  - `"pick up the knife"` (no constraint)
  - `"hand me the knife safely"` (implies handle-only)
- For each, take the top-scored grasp candidate's contact point and check whether it falls inside the `gt_grasp_region.json` "handle" region.
- Report: for the constrained instruction, % of top candidates landing in the correct region; for the unconstrained instruction, region should be more evenly distributed.

**Exit criterion:** a measurable gap between the two instruction conditions — this is your Novelty-1 evidence, backed by numbers instead of a single anecdotal screenshot.

---

### Phase 5 — Confidence Gating Under Controlled Degradation (Obj. 4)
**Blender side (`scene_occluded.py`, `scene_low_light.py`):**
- `scene_occluded.py`: place a second object partially in front of the target from the camera's viewpoint (30–70% occlusion, parametrized so you can sweep it).
- `scene_low_light.py`: reduce area light strength / use a harsher single point light to degrade the RGB (depth from BlenderProc's simulated depth sensor stays clean by default — if you want *noisy* depth too, see the note below).
- Optionally simulate RealSense-style depth noise/holes (BlenderProc doesn't do this natively — see the RaSim/DREDS approach referenced below) so `C_depth` in your confidence formula has something real to react to; a simpler stand-in is to programmatically zero out a random patch of the depth map to simulate a stereo-matching dropout, which is honestly what happens on shiny/transparent real objects anyway.

**Python side (`runners/run_confidence_test.py`):**
- Run the full pipeline on: (a) a clean scene, (b) the occluded scene, (c) the low-light scene, (d) a depth-dropout scene.
- Assert: clean scene → `accepted=True`; degraded scenes → `accepted=False`, and check that `reason` correctly names the dominant failure mode (e.g. depth-dropout scene should report `"sparse_depth"`, not `"low_detection_conf"`).

**Exit criterion:** each degradation type triggers rejection for the *matching* stated reason, not just "low confidence" generically — this is what makes Objective 4 look like a real diagnostic system rather than a black-box threshold, and it's your cleanest demo slide (4-panel: clean/occluded/dark/noisy-depth, each with its confidence breakdown printed underneath).

---

### Phase 6 — Full Pipeline Dry Run + Metrics Report
**`runners/run_full_pipeline.py`:**
- Point at any `sim/outputs/<scene_name>/` folder, call `ml_pipeline.pipeline.run(instruction_text, rgb, depth, intrinsics)` exactly as it will eventually be called by a ROS2 node's callback — same function signature, just fed from disk instead of a topic.
- Print/save the full intermediate trace: parsed task → detection → mask → pose → grasp candidates → confidence breakdown → decision.

**`metrics/report.py`:**
- Loop over every rendered scene in `sim/outputs/`, run the full pipeline, and produce one aggregated markdown/CSV table: per-scene detection IoU, pose error, semantic-score gap, confidence value, decision. This is the table you drop straight into your capstone report/evaluation section — no manual bookkeeping.

---

## 5. Concrete "how to proceed in Blender" — step order

1. **Install & verify** BlenderProc (Phase 0) — do this before writing any scene logic.
2. **Get one object rendering correctly end-to-end** first (`scene_basic_pick.py` with a single object, no distractors) and confirm `rgb.png`/`depth.exr`/`segmap.png` all open and look correct in a viewer before adding complexity — debugging a broken multi-object scene is much harder than debugging a broken single-object one.
3. **Add camera placement that matches your real rig.** Use the arm's kinematic diagram from the earlier roadmap: mount the virtual camera at roughly the same height/angle your Intel RealSense will actually have relative to the workspace, not an arbitrary top-down shot — this keeps the sim-to-real gap smaller for when you eventually validate on the real camera.
4. **Add distractors + `bproc.object.sample_poses`** for physically plausible clutter (Phase 1), only once the single-object case works.
5. **Export ground truth alongside images** every time — bbox, mask, pose, camera intrinsics — write one shared `export_utils.py` in `sim/blender_scenes/` used by all four scene scripts so the output format is identical and your runners don't need per-scene special-casing.
6. **Build the semantic-part-tagged mesh** (Phase 4) only after Phases 1–3 pass — it's the fiddliest asset to prepare (requires editing material slots per sub-mesh in Blender's Layout/Material Properties tab, or scripting vertex-group assignment) and isn't needed until you're testing the semantic scorer specifically.
7. **Add degraded-scene variants last** (Phase 5) — they're just parameter sweeps on the same base scene script (light strength, occluder position), not new scenes from scratch.
8. **Run `metrics/report.py` continuously** as you add scenes, rather than only at the end — treat it as a regression check: if a change to `ml_pipeline` code drops detection IoU or pose accuracy on scenes that used to pass, you'll see it immediately.

---

## 6. What this buys you for the capstone report specifically

- **Quantitative tables**, not just "it worked in a demo": detection IoU, pose error in cm/degrees, semantic-score separation, confidence-vs-degradation correlation — all directly from Phases 1–5's exit criteria.
- **Controlled ablations for free**: since you control the Blender scene, "geometry-only vs. full semantic score" or "with vs. without occlusion" comparisons are just re-running the same scenes with one pipeline flag toggled — this is exactly the ablation structure your original proposal's evaluation section calls for, achievable weeks before real hardware access is even needed.
- **A clean visual demo**: the semantic-grasp side-by-side (Phase 4) and the four-panel confidence-degradation grid (Phase 5) are strong, reproducible screenshots/video clips for your final presentation, independent of whether the physical robot demo goes smoothly on demo day.

---

## 7. Suggested immediate next steps

1. `pip install blenderproc`, run the quickstart, confirm output.
2. Write `sim/blender_scenes/scene_basic_pick.py` with **one** object (start with the mug) and get `rgb.png` + `depth.exr` + `segmap.png` exporting correctly.
3. Write `sim/runners/run_perception_test.py` and confirm it can call your *actual* `ml_pipeline/perception/detector.py` and `segmenter.py` without modification.
4. Once that loop works, expand outward through Phases 2 → 6 in order — each phase only depends on the previous one's exit criterion being met.
