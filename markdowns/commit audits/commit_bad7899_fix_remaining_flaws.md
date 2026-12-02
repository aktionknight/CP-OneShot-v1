# Commit Audit: Fix Remaining Flaws (`bad7899` -> working tree)

## Metadata
- **Base Commit:** `bad7899` (`Replace Ollama LLM parser with Gemini API and .env config`)
- **Prompt:** `"give a fix to all the current flaws remaining in the project"`
- **Audit File:** `markdowns/commit audits/commit_bad7899_fix_remaining_flaws.md`
- **Overall Verdict:** **PASS** (with documented offline/hardware verification limits)
- **Delegation Decision:** Implementation was handled directly by the primary agent without spawning implementation subagents because the changes are tightly coupled across `InstructionParser`, `RobotPipeline`, and `DecisionResult` contracts. This audit was performed independently by a separate final audit subagent with no implementation role.
- **Project Status:** Core ML pipeline flaws—single-box blind selection, ignored task constraints (`upright`, `fragile`), missing scene obstacle collision filtering, untracked `env_path` isolation in tests, and unignored Python bytecode artifacts—are resolved and verified by the 12-test unit/integration suite. Note that the working tree also contains other pre-existing modified/untracked files outside the intended commit scope; only the intended scope files should be staged together with this audit.

## Intended Commit Scope
- `.gitignore` — Added `__pycache__/` and `*.py[cod]`.
- `ml_pipeline/contracts.py` — Added `constraints` and `grip_effort_scale` fields to `DecisionResult`.
- `ml_pipeline/perception/instruction_parser.py` — Added `env_path: Optional[Path] = None` to `InstructionParser` and multimodal Set-of-Mark `disambiguate()` using Gemini.
- `ml_pipeline/robot_pipeline.py` — Retained top-3 candidate detections, wired `disambiguate()`, enforced upright roll constraint and scene obstacle collision corridor filtering in `filter_grasps()`, and propagated `constraints` and fragile/careful `grip_effort_scale` to `DecisionResult`.
- `tests/test_robot_integration.py` — Updated `test_instruction_parser_gemini_strict_and_dotenv` with isolated `env_path` and added `test_disambiguate_constraints_and_collision_filtering`.

---

## Objective Verification Table

| # | Objective | Measurable Acceptance Check | Observed Evidence | Result |
|---|-----------|-----------------------------|-------------------|--------|
| 1 | Ignore Python bytecode artifacts in Git | `.gitignore` contains `__pycache__/` and `*.py[cod]` | Verified in `git diff .gitignore`: `+__pycache__/` and `+*.py[cod]` added. | **PASS** |
| 2 | Propagate task constraints and grip effort scaling in `DecisionResult` | `DecisionResult` in `ml_pipeline/contracts.py` defines `constraints: List[str]` and `grip_effort_scale: float = 1.0`, populated by `RobotPipeline.run()` | Verified in `ml_pipeline/contracts.py` (lines 192–193) and `ml_pipeline/robot_pipeline.py` (`finish()` sets `result.constraints` and `result.grip_effort_scale = 0.5` for `fragile`/`careful`/`gentle`/`delicate`). Verified by `test_disambiguate_constraints_and_collision_filtering`. | **PASS** |
| 3 | Multimodal Set-of-Mark disambiguation & isolated `.env` path in `InstructionParser` | `InstructionParser` accepts `env_path` for `_resolve_api_key()` and implements `disambiguate(rgb_image, instruction, detections) -> int` returning `-1`..`n-1` | Verified in `ml_pipeline/perception/instruction_parser.py`: `env_path` restricts `.env` lookup when provided; `disambiguate()` draws numbered boxes `[0]`..`[n-1]` and parses JSON `selected_index` via `genai.Client`. Tested via mocked `FakeClient` and `tmp_path / ".env"` in `tests/test_robot_integration.py`. | **PASS** |
| 4 | Multi-candidate detection disambiguation, upright roll filtering, and scene collision filtering in `RobotPipeline` | `RobotPipeline` retains top-3 valid detections, calls `disambiguate()`, rejects `abs(roll_rad) > 20°` under upright constraints, and rejects grasps colliding with `~target.mask` obstacle points | Verified in `ml_pipeline/robot_pipeline.py`: `ranked_boxes` slices `[:3]`, `disambiguate` stage handles `choice == -1`, `filter_grasps()` checks `max_upright_roll = np.deg2rad(20.0)` and `_collides_with_scene()` along approach steps `(0.0, 0.025, 0.05)` with `clearance_m=0.018`. Verified in `test_disambiguate_constraints_and_collision_filtering`. | **PASS** |
| 5 | Automated test suite passes after final edits | `pytest -q` exits 0 with all tests passing | Independently executed `pytest -q`: `12 passed in 4.57s` (exit code 0). | **PASS** |

---

## Verification Limits & Scope Notes
- **Live Gemini API Calls:** `InstructionParser.parse()` and `InstructionParser.disambiguate()` were verified against mocked `google.genai.Client` objects; live network calls to the Gemini API were not executed in this offline/test-isolated environment.
- **Physical ROS Arm Hardware:** Physical SO-ARM100 execution (hand-eye calibration, caliper jaw aperture verification, `grip_effort_scale` actuation, and closed-loop lift verification) cannot be verified in this hardware-free environment.
- **Staging Hygiene:** `git status --short` shows unrelated modified/untracked files in the working tree (e.g., `ml_pipeline/interfaces.py`, `ml_pipeline/perception/detector.py`, `sim/outputs/`, `test_logs/`, and other new modules). Only the 5 files in the Intended Commit Scope plus this audit file should be staged for the commit.
