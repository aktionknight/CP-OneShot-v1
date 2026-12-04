# Semantic grasp session, 3–4 December 2026

Goal: drive the SO-ARM100 from a typed or spoken instruction. The instruction runs
through the CP-OneShot-v1 ML pipeline, which produces inverse-kinematics targets.
The arm then picks the object in the LangGrasp web interface (localhost:8080).

## Results

The run logger was added at 00:19 UTC on 4 Dec. These figures cover the 22 runs it
recorded up to 01:20 UTC. They come from `logs/index.json` and `logs/summary.md`
(produced by `python3 logs/summarize.py`). Runs before 00:19 UTC are not in the
logs. That includes the first successful pick and place, which was run with
`pick_cube.py`.

| Outcome | Runs |
|---|---|
| Runs logged | 22 |
| Targets written by the pipeline | 8 (36%) |
| No targets written | 9 |
|  ↳ non-ML scripts given `--instruction` (argument error) | 3 |
|  ↳ instruction not understood (parse failed, unsupported action from a noisy voice clip) | 3 |
|  ↳ nothing detected | 2 |
|  ↳ object out of reach (0.324 m > 0.31 m) | 1 |
| Nothing detected or matched, but an earlier plan was executed (`stale_plan`) | 2 |
| Planned but not executed | 3 |
| Started, no result (server restarted mid-run) | 2 |
| Executed with the run's own targets | 6 |
|  ↳ reached the grasp pose | 3 of 6 |
|  ↳ blocked on the descent to the cube (3 retries each) | 3 of 6 |
|  ↳ finished the lift | 0 of 6 |
| Grasp success marked in the UI | 0 of 1 marked |

The figures below come from runs that executed. The "ML gate accepted" rate is
0/22 for one reason: the pipeline has no calibrated score threshold yet. The bridge
uses the best-ranked grasp and notes that it did so.

| Measure | Value |
|---|---|
| Mean execution error (all executed runs) | 14.9 mm |
| Runs that stopped at close or lift (grasp pose reached) | 5.0, 8.4, 9.5 mm mean error |
| Runs blocked on the cube descent | 13.9–17.3 mm, stopped ~19 mm above the target |
| Hand-eye calibration (41 poses, held-out marker error) | 4.8 mm median |
| Pipeline time per pick (warm worker) | about 10 s for detection, segmentation and scoring; plus 2–7 s for the Gemini parse |

Not enough logged data yet:
- **Success by object:** the red cube is the only object with several attempts, and none of them lifted.
- **Attempts per success:** there have been no logged successes yet.

## Root causes found and fixed

These came from the calibration and grasp work in the server, ahead of the ML work:

- **Tool axis:** the approach is along the tool +Z axis, not −Z.
- **TCP:** the IK target was the flange. It is now the fingertips, and the fingers are 2.5 cm longer than the model.
- **Fixed jaw:** the SO-ARM100 has one fixed jaw. The server shifts the fingertips by about half the object width plus clearance, so the fixed jaw sits beside the object.
- **Joint zero offsets:** Wrist_Pitch +7.8°, Wrist_Roll −90°, Shoulder_Pitch +2.3°, Elbow +0.8°. These are stored in `~/.ros/so_arm_handeye.json` (copy in `integrations/langgrasp_ui/calibration/`).
- **Table height:** this is now measured from depth around the object. It is about 0 m in base coordinates.
- **Camera movement:** the hand-eye calibration was redone with a wide sweep and a reprojection least-squares fit. It used 41 poses and gave a 4.8 mm median held-out error. A drift guard compares each capture with the calibration image and refuses targets if the camera moved.
- **Grasp rules:**
  - The gripper hovers above the object, then goes straight down.
  - The fingertips stop 10 mm above the table.
  - The close width is the object width minus 35 mm.
  - Square or round objects: the jaws close sideways, perpendicular to the line from the base to the object.
  - Elongated objects: the jaws close across the short side.
- **Retries:** the server retries from a raised pose after a contact. The ML side now offers up to 10 other jaw rotations per pick, each with its own width measured from depth.

## ML pipeline integration

- **Instruction flow:** the instruction goes verbatim from the UI text box or the 🎤 button (Gemini transcription) through these steps:
  1. Gemini parse (gemini-3.5-flash-lite) into object, action, part, avoid and constraints.
  2. Grounding DINO detection.
  3. Disambiguation between candidates.
  4. SAM2 segmentation.
  5. Grasp sampling and scoring.
  6. `ml_pipeline/ui_bridge.py`, which turns the result into IK waypoints (grasp, close, lift).
- **Resident worker:** a background worker on port 8765 keeps the models loaded. A cold load takes about 2.5 min; a warm run takes about 10 s.
- **UI panel:** a "how your prompt was passed" panel shows the parse, the detection and the decision.
- **No detection, no run:** when nothing is detected, no targets are written and a red banner says so. Execute only ever happens when Mannat presses it.
- **Run logging:** every run is saved under `logs/runs/<id>/`. That covers the scene, the server log, the script output, the targets, the ML result, the plan, the execution and the grasp verdict. Each run is also indexed in `logs/index.json`.
- **Auto-refresh:** the page reloads itself after a server restart, but never during an Execute. `restart_ui.sh` refuses to restart while the arm is busy.

## Open issues

1. **Cube descent blocked.** In every cube attempt the descent stopped about 19 mm above the target, with the same jaw angle each time. The likely cause is a finger landing on the cube or the table edge, rather than an over-strict block check. Retries can now use a different jaw rotation, and the grasp thread is raising the number of tries to 5. Neither is verified on the arm yet.
2. **Lift never completes.** The lift was not reached in any executed run.
3. **Stale plan (server).** A failed run cleared the targets but not the previous plan, so Execute could replay an earlier run. Two logged runs did this. The fix is to clear the plan at the start of every run, and it is with the grasp thread.
4. **Non-ML scripts break on `--instruction`.** The server passes `--instruction` to every script, so `close_lift.py` and similar scripts fail. The server should pass it only to `ml_*` scripts.
5. **Homing refused from low poses.** When the gripper rests within a few mm of the table, homing refuses with "path to rest hits table". For now, jog up first.
6. **Drift guard missing from the live script.** The repo copy of `ml_semantic_grasp.py` has the camera drift guard; the live copy in `~/langgrasp_ui/scripts/` no longer does. It needs restoring, or a decision to keep it off.
7. **ML score threshold not calibrated.** The decision gate needs labelled outcomes, which come from the ✓ and ✗ buttons in the UI.
8. **Few runs marked.** Only 1 of 22 runs has a grasp verdict. Marking each run makes the success rate measurable.
