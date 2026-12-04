# Commit audit: ML decision to IK-server targets (UI bridge)

- Base commit: `9dfc54a` (branch `Agents`). Final hash assigned by Git after commit.
- Auditor: independent final audit subagent, with no implementation role.
- Scope: `ml_pipeline/ui_bridge.py` (new), `ml_pipeline/voice.py` (modified), `tests/test_ui_bridge.py` (new), `integrations/langgrasp_ui/{ml_semantic_grasp.py,start_worker.sh,restart_ui.sh}` (new). `langgrasp_ml.egg-info/` is excluded. It is not git-ignored, so it must be left unstaged by hand.

## Goal and context
Mannat's request: "Continue to implement the entire ML part and any required intermediary code or files to translate for inverse kinematics." Later steering added these requirements. The UI at localhost:8080 runs the pipeline on the instruction exactly as typed or spoken. A voice option uses the repo's own Gemini transcription. Targets follow the server contract. Square or round objects get sideways jaws. Elongated objects close across the short side. Width comes from depth. The camera drift guard runs before targets are written. ML files stay on E:.

## Objectives

| # | Objective | Acceptance check | Evidence | Result |
|---|---|---|---|---|
| 1 | Turn an ML decision into server waypoints | `build_targets` writes grasp, close and lift waypoints. They carry `object_width_m`, `object.top_z_base`, approach `[0,0,-1]` and a horizontal unit `jaw_axis_base` | `ui_bridge.py` `build_targets`. `test_standing_can_targets_follow_server_contract` passes. `scene_live2/targets.json` has 3 waypoints with approach `[0,0,-1]`, jaw `[0.9997,0.0256,0]` and top z 0.040 | PASS |
| 2 | Close width = size − 35 mm and grasp tip = table + 10 mm for all objects | `squeeze_m=0.035` and `tip_above_table_m=0.010` are applied to every object | Live run: width 43.3 mm, close 8.3 mm, table −0.0034 m, tip z 0.0066 m. `test_grasp_tip_is_10_mm_above_table_for_any_height` passes | PASS |
| 3 | Square or round objects close sideways and elongated objects close across the short side. Width comes from depth, not the ML contact diagonal | Square-cube, rotated-square and elongated tests pass. The live cube width is near 43 mm, not the ML value of 58 mm | `jaw_from_depth`. The 3 tests pass. Live: `object_width_m` 0.0433 against ML `width_m` 0.0585. The note says "jaws close sideways" | PASS |
| 4 | The instruction reaches the pipeline verbatim, with no hard-coded targets | `INSTRUCTION`, `TARGET` and the other defaults are `None`. The instruction is logged and stored unchanged. Gemini parses it | `ml_semantic_grasp.py` constants. `_run_and_write` logs `instruction (verbatim)`. `scene_live2/ml_result.json` shows the instruction "pick up the red cube" and the parsed object 'red cube'. Detection 'red cube' scored 0.81 | PASS |
| 5 | The UI log shows the flow: raw text → parse → detection → waypoints | The worker log includes the instruction, parsed task, detection, decision, object and waypoint lines | `_say_flow` and `_run_and_write` emit these lines, and the worker returns them in `log`. The UI rendering lives in `~/langgrasp_ui`, outside this repo | PASS (repo side) |
| 6 | Voice uses the repo's Gemini transcription | `voice.transcribe_audio` holds the single Gemini prompt. Both the microphone CLI and the worker `/transcribe` route use it | Diff of `voice.py`. `_transcribe` calls `transcribe_audio` with `DEFAULT_GEMINI_MODEL`. `server.py:953` forwards `/api/transcribe` to the worker. Per the master agent, a live spoken transcript reached `ml_result.json` (not re-run by the auditor) | PASS |
| 7 | Camera drift guard runs before ML targets are written. Exit 1 refuses and exit 2 warns | The guard runs in the script that the UI actually executes | Repo copy: `check_camera` runs before the worker call, exits on code 1 and warns on any other non-zero code. The installed copy had been overwritten three times by a stale browser tab, because `runScript()` always saved first. The coordinator patched `~/langgrasp_ui/static/index.html` (outside this repo) to save only edited text, and reinstalled the repo copy. Auditor re-check: `diff` shows the installed script identical to the repo copy | PASS (see limits) |
| 8 | The integration files are copies of what is installed | `diff` against the installed files shows no difference | Auditor re-check: all three files are identical to `~/langgrasp_ui/scripts/` and `/mnt/e/wsl_ml/` | PASS |
| 9 | ML venv, models and caches stay on E: | Paths point to `/mnt/e/wsl_ml` | `env.sh` sets every cache and TMPDIR under `/mnt/e/wsl_ml`. The fallback in `ml_semantic_grasp.py` sets the same caches, and the venv is on E: | PASS |
| 10 | Nothing moves without Execute | The bridge only writes files and calls no robot endpoint | `ui_bridge.py` has no robot or HTTP client calls. The worker listens on 127.0.0.1 only | PASS |
| 11 | Tests pass | `pytest tests` in the WSL venv | Re-run by the auditor: **31 passed** in 6.4 s | PASS |
| 12 | The new jaw and width targets plan and grasp on the live arm | A UI run plans IK for the new targets, then the grasp succeeds on Execute | `E:/wsl_ml/runs/wheel_run_log.txt` (00:08:42). The spoken instruction was passed verbatim and parsed by Gemini. The wheel was detected at 0.42. The bridge noted "elongated: across its short side" and a width of 24 mm, then wrote 3 waypoints. The server reported "IK + plan: 3/3 waypoints OK". No Execute or grasp result was logged | PASS (IK planning); UNVERIFIED (physical grasp) |

## Defects and observations
- D1 (resolved): the installed script lacked the drift guard because a stale UI tab overwrote it (`runScript()` saved unconditionally). It has been reinstalled and `diff` shows it identical. The UI fix lives outside this repo.
- O1: for a square that is rotated about its vertical axis, `jaw_from_depth` (`ui_bridge.py:160-164`) measures the width along the sideways axis. For a cube rotated 35°, that is the projected extent (about 60 mm for a 43 mm cube), not the face width. Close width then becomes about 25 mm, so the jaws first touch corners. This follows the requested sideways rule. `test_rotated_square_is_not_treated_as_elongated` does not check the width.
- O2: an exit code other than 1 or 2 (for example a crash) is treated like exit 2 and only warns. A guard timeout (`TimeoutExpired`) aborts without writing targets. Both fail safely or loudly.
- O3: the `target` argument of `pipeline_for` is unused. This is harmless.

## Overall verdict
**PASS, ready to commit.** Every required objective passes. Tests: 31/31. The physical grasp with the new jaw and width targets is still unverified (#12, IK planning passed). The coordinator reported this as pending Mannat's Execute and recorded it as a verification limit, not a code defect.

## Delegation decision
The master agent did the implementation directly, with no implementation subagents, because the change was tightly coupled to the live server contract. This audit was written by a separate subagent with no implementation role.

## Project status
The ML pipeline now runs end to end from the UI: raw text or voice, Gemini parse, Grounding DINO and SAM 2 detection, depth measurement, then `targets.json` with grasp, close and lift waypoints. A resident worker keeps the models loaded. The ML side still has no calibrated score threshold, so the best-ranked grasp is used and flagged `uncalibrated`. An earlier live grasp missed because the jaw closed radially. This change replaces that with sideways or short-side jaws, but that has not yet been confirmed on hardware.

## Verification limits
- Until Mannat hard-reloads the UI, the stale browser tab can overwrite the installed script again and drop the drift guard. The `index.html` fix and its backup (`~/langgrasp_ui/backup_ml_2330/index.html.pre_ui3`) are outside this repo.
- The wheel run at 00:08:42 used the stale script, which had no drift guard. Its targets came from the repo bridge code running in the worker. No live run with the guard active has been observed yet.
- The physical grasp result for the new jaw and width logic has not been observed.
- The auditor did not call any localhost:8080 endpoint and did not move hardware.
- The voice end-to-end result and the earlier UI run come from the master agent's report.
- The `server.py` and `index.html` changes are outside this repo and were not audited.
