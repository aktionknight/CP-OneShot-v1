# Commit audit: semantic grasp sync, run logs and session summary

- **Base commit:** 66a6129 (branch `Agents`). The final hash is assigned at commit time; the commit carries `Audit-File: markdowns/commit audits/commit_66a6129-next_semantic_grasp_sync_and_logs.md`.
- **Auditor:** an independent audit subagent with no implementation role. It wrote only this file.
- **Audit date:** 2026-12-04
- **Staged scope:** 173 files, +18254 / −11. 33 are code or docs files; 140 are under `logs/runs/`.

## Overall verdict: BLOCKED (first pass)

The code, the tests, the sync and the secret hygiene all pass. The **data results** in
`markdowns/session_2026-12-04_semantic_grasp.md` misreport the executed runs, and one open
issue is out of date. Mannat asked for these results directly, so they must be corrected
before the commit. See "Required fixes".

## Objectives

| # | Objective (source) | Acceptance check | Evidence observed | Result |
|---|---|---|---|---|
| 1 | Logs folder, written after every run whether it succeeds or fails (prompt 1) | `logs/` exists. Every run has `record.json` and an entry in `index.json`. Failed runs are logged too. | `logs/index.json` has 22 runs: 9 `no_targets`, 5 `execute_incomplete`, 3 `planned`, 2 `started`, 2 `stale_plan`, 1 `grasp_failed`. Failed runs are present (argument errors, parse failures, nothing detected). `run_logger.py` swallows its own errors (`test_logging_errors_never_raise`). | PASS |
| 2 | Each entry marks pass or fail, accuracy, the prompt, the prompt breakdown, positioning and other run facts (prompt 1) | Index fields cover status, the reason, the verdict, the prompt, the parse, detection, the grasp pose and the plan and execution errors. | The index keys are `status, failure_reason, grasp_outcome, prompt, parse, ml_decision, detection, object, grasp, drift_guard, plan, execution, accuracy, timings, calibration, files`. `logs/README.md` documents them. | PASS |
| 3 | A report (prompt 1) | `summarize.py` produces `summary.md` and `summary.csv`. | `logs/summary.md` gives headline figures that match the `index.json` status counts: 22 runs, targets 8/22, executed 8/22, all waypoints 1/8, success 0/1, mean execution error 14.88 mm. `test_summary_script` passes. | PASS |
| 4a | A boot id in `/api/status` (prompt 2) | The server returns `boot_id`. | `server.py:1221` returns `"boot_id": BOOT_ID`. The file compiles. | PASS (static) |
| 4b | The page reloads when the boot id changes, but never during an Execute (prompt 2) | The client compares ids and checks for an Execute. | `index.html:190-192` reloads only when `!executing && !s.busy`. The stored id is kept, so a reload deferred by an Execute happens at the next poll. Not run in a browser. | UNVERIFIED (browser) |
| 4c | `restart_ui.sh` refuses while an Execute is running (prompt 2) | A busy check, with `--force` and `--ml` flags. | `/api/status.busy` is checked through curl, and the script exits 1 unless `--force` is given. `--ml` restarts the ML worker. `bash -n` passes. Not exercised against a busy server. | PASS (static) |
| 5a | No detection, no targets (prompt 3) | `build_targets` raises "nothing detected" and writes no targets. | `ui_bridge.py` gate. `test_nothing_detected_writes_no_targets` passes. | PASS |
| 5b | A UI banner for "nothing detected" (prompt 3) | The banner text is in `index.html`. | `index.html:251`: "Nothing detected - not attempting this run." Not seen in a browser. | PASS (static) |
| 5c | The log records the "nothing detected" case (prompt 3) | The logger has a `nothing_detected` status. | `run_logger.py:195`. `test_nothing_detected_and_stale_plan` passes. The 2 historical runs show `no_targets`, because they ran before the gate and their reason text is "No target object detected". | PASS |
| 5d | Alternative jaw rotations in `targets.json` (prompt 3) | `targets["grasp_alternatives"]`, each entry with its own width, within the gripper limit. | `jaw_alternatives()` (11 offsets, duplicates removed, capped at 10, too-wide entries dropped). `test_grasp_alternatives_vary_the_jaw_and_fit_the_gripper` passes. | PASS |
| 6 | The live `~/langgrasp_ui` files and the calibration are synced into `integrations/langgrasp_ui/` (prompt 4) | Byte-compare the live files with the repo copies. | Identical: `server.py`, `ik.py`, `ros_bridge.py`, `run_logger.py`, `static/index.html`, `scripts/ml_semantic_grasp.py`, `scripts/pick_cube.py`, `scripts/ml_bridge/infer.py`. The drift guard matches its live location `~/lg_inv/camera_drift_guard.py`. `~/.ros/so_arm_handeye.json` matches `calibration/so_arm_handeye.json`. `restart_ui.sh` has no live copy in `~/langgrasp_ui`. | PASS |
| 7 | The drift guard is kept in `ml_semantic_grasp.py`, and the server refuses saves that strip it | The repo copy and the live copy both reference the guard, and `server.py` has the refusal. | 3 `drift` references in each copy (they are identical). `server.py:1313-1318` refuses the save. | PASS |
| 8 | No secrets or junk committed (prompt 4) | No `.env`, no `AIza…` keys, no `depth.npy`, no `__pycache__` or `.pyc` in the staged set. | The staged file list and diff grep found none of them. `.gitignore` adds `logs/runs/*/depth.npy` and `*.egg-info/`. | PASS |
| 9 | Tests pass | The full suite passes in WSL. | Rerun independently: **38 passed in 6.60 s**. `py_compile` is OK for `server.py`, `run_logger.py`, `summarize.py` and `reindex.py`. | PASS |
| 10 | The session summary's data results are accurate (prompt 4) | The numbers in `markdowns/session_2026-12-04_semantic_grasp.md` match `logs/index.json` and the run records. | Matched: 22 runs; 8 targets written; 9 runs without targets (3 argument errors, 3 not understood, 2 nothing detected, 1 out of reach); 3 planned; 2 started; mean error 14.9 mm. **Mismatched**: see "Required fixes". | **FAIL** |
| 11 | The session summary is written (prompt 4) | The markdown exists and covers the results, the root causes, the integration and the open issues. | The file is present (91 lines) and covers all four. Open issue 6 is out of date (see the fixes). | FAIL (via #10) |
| 12 | Commit and push (prompt 4) | — | Out of scope for the audit. The master agent does this after the fixes. | n/a |

## Required fixes (blocking)

Run `20261204T003746Z_0b08` ("Pick up the object that is on the right of the marker.") had
`ml_decision.reason = "No target object detected"`, `detection = null`, and no targets of its
own. Its plan is identical to the earlier replays: grasp `pos_err_mm` 10.99 and q_deg
`[-17.6, 24.5, -14.6, 72.0, -95.6]`, the same as stale run `c10d`. So it executed an
**earlier run's plan**. It shows `grasp_failed` only because `_status()` in
`run_logger.py` lets a ✓/✗ mark take precedence over `stale_plan`.

The session summary therefore needs these corrections:

1. **"Executed with the run's own targets: 6"** should be **5**: `ff55`, `e43d`, `acf4`, `f87c` and `2916`. "Executed an earlier plan (`stale_plan`)" should be **3**: `f1dc`, `c10d` and `0b08`.
2. **"blocked on the descent to the cube: 3 of 6"** should be **2 of 5** (`acf4` and `f87c`). "Reached the grasp pose" should be 3 of 5.
3. **"Runs blocked on the cube descent: 13.9–17.3 mm"**: 13.9 mm is from the stale run `c10d`. The runs' own blocked descents measured 16.5 and 17.3 mm.
4. **"Grasp success marked: 0 of 1"**: state that the only marked run (`0b08`) replayed a stale plan. No run with its own targets has a verdict yet.
5. **Open issue 3**: "Two logged runs did this" should be three.
6. **Open issue 6** says the live `ml_semantic_grasp.py` no longer has the drift guard. That is out of date. The live copy now matches the repo, has the guard, and the server refuses saves that strip it. Mark the issue resolved, or drop it.

Recommended, but not blocking if it is recorded as an open issue: in
`run_logger._status()`, check for `stale_plan` before the mark, or keep the mark only in
`grasp_outcome`. Then run `logs/reindex.py` and `logs/summarize.py` so that `index.json` and
`summary.md` show 3 `stale_plan` runs. If this is not changed, add a note to `logs/summary.md`
or the session summary saying that `0b08` was a replay.

## Delegation decision

The implementer (master agent) did the logging, the ML gate, the jaw alternatives, the sync
and the summary directly. These were tightly coupled changes in a single thread. Server-side
retries and obstruction handling in `server.py` were delegated to another thread. Because
`server.py` is a byte-for-byte copy of the live file, the committed copy includes whatever
retry work that thread has made live (backups `server.py.bak_retry*` exist in
`~/langgrasp_ui`). The other thread has not audited that work. This audit verified only that
it compiles. The final audit was done by this separate subagent.

## Project status

- **ML pipeline:** the pipeline (`markdowns/ml_implementation_plan.md` and `one-shot-pick-roadmap.md`) is integrated end to end with the SO-ARM100 UI:
  - Gemini parse, then Grounding DINO detection, then SAM2 segmentation, then grasp scoring, then `ui_bridge`, then IK waypoints;
  - a resident worker keeps the models loaded.
- **Logging:** run logging is now persistent and indexed.
- **Physical results:** 8 runs were executed, but none has a grasp of its own targets that completed the lift. The cube descent stops about 19 mm above the target.
- **Next steps:**
  - verify jaw-rotation retries on the arm;
  - clear stale plans at the start of each run;
  - pass `--instruction` only to `ml_*` scripts;
  - collect ✓ and ✗ labels to calibrate the ML score threshold.

## Verification limits

- No physical grasp success has been observed or logged. Arm behaviour (the retries and the jaw alternatives on hardware) is unverified.
- Browser behaviour is unverified: the auto-reload on a boot id change, the reload deferred during an Execute, the "nothing detected" banner and the save guard's error message. A server restart by another thread is pending.
- The `restart_ui.sh` busy guard was checked only statically (`bash -n` and reading the script), not against a busy server. No motion endpoints were called during the audit.
- `summarize.py` was not rerun (to avoid rewriting the staged files). `summary.md` was compared with `index.json` instead, and they agree.
