# Run logs

Every **Capture & Run** in the LangGrasp interface (localhost:8080) is one run.
The server records it here at each stage, whether it succeeds or fails:
script → IK plan → execution → the grasp result you mark in the UI.

| path | contents |
|---|---|
| `index.json` | one summary entry per run (see fields below) |
| `runs/<run_id>/record.json` | everything known about the run |
| `runs/<run_id>/server_log.txt` | every server log line during the run |
| `runs/<run_id>/script_stdout.txt`, `script_stderr.txt` | what the script printed (ML steps, drift guard) |
| `runs/<run_id>/rgb.png`, `meta.json` | the captured scene (joints, intrinsics, camera pose) |
| `runs/<run_id>/depth.npy` | aligned depth in metres (kept on disk, not committed) |
| `runs/<run_id>/targets.json`, `ml_result.json` | the waypoints and the ML pipeline's full result |
| `summary.md`, `summary.csv` | report table, made by `summarize.py` |

## Index entry fields

- `run_id`, `started_utc`, `script`
- `status`: the furthest stage reached. One of `started`, `nothing_detected`
  (no object found, so no targets and no attempt), `no_targets`,
  `stale_plan` (this run wrote no targets but an earlier plan was executed),
  `targets_written`, `plan_error`, `plan_failed`, `planned`, `execute_error`,
  `execute_incomplete`, `executed`, `grasp_success`, `grasp_failed`.
  `failure_reason` says why a run stopped.
- `grasp_outcome`, `grasp_note`: your verdict from the ✓ / ✗ buttons
- `prompt`: the instruction exactly as typed or transcribed
- `parse`: the Gemini breakdown (object, action, part, avoid part, constraints)
- `ml_decision`: gate result, reason, confidence, candidate counts
- `detection`: label, score, box in pixels
- `object`: centre and top in base_link (m), width (mm), table height
- `grasp`: fingertip target, approach, jaw axis, open and close widths, bridge notes
- `drift_guard`: camera shift in px and rotation, and whether the camera moved
- `plan`: per waypoint whether it is reachable, IK position error (mm), table clearance (mm), joint angles
- `execution`: per waypoint whether it was reached, its status, and achieved error (mm)
- `accuracy`: mean plan error, minimum table clearance, mean and max execution
  error, waypoints reached
- `timings`, `calibration` (hand-eye file hash and held-out accuracy), `files`

## Report

```bash
python3 logs/summarize.py                 # all runs
python3 logs/summarize.py --since 2026-12-04
```

It prints headline rates (targets written, IK reachable, executed, grasp
success) and writes `summary.md` and `summary.csv`.
