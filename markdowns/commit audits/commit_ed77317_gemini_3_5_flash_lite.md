# Commit Audit: Route Gemini Model Names to `gemini-3.5-flash-lite`

- **Base Commit:** `ed77317` (`Use Gemini 3.5 Flash with bounded deadline retries`)
- **Audit Target:** Working tree changes relative to `ed77317`
- **Audit File:** `markdowns/commit audits/commit_ed77317_gemini_3_5_flash_lite.md`
- **Original Prompt:** `"update the model names in the project to route to 3.5"`
- **Intended Commit Scope:**
  - `ml_pipeline/perception/instruction_parser.py` (update `DEFAULT_GEMINI_MODEL` from `"gemini-3.5-flash"` to `"gemini-3.5-flash-lite"`; `MODEL_RECIPE["parser"]` in `ml_pipeline/robot_pipeline.py` imports `DEFAULT_GEMINI_MODEL`)
  - `tests/test_robot_integration.py` (update expected model name in `test_instruction_parser_gemini_strict_and_dotenv` to `"gemini-3.5-flash-lite"`)
- **Delegation Decision:** Handled directly without implementation subagents because the change is a 2-line model routing update across `DEFAULT_GEMINI_MODEL` and its unit test.
- **Overall Verdict:** **PASS (Ready to Commit Scoped Files)**

---

## Objectives & Acceptance Checks

| # | Objective | Measurable Acceptance Check | Observed Evidence | Result |
|---|-----------|-----------------------------|-------------------|--------|
| 1 | Route default Gemini model to `gemini-3.5-flash-lite` | `DEFAULT_GEMINI_MODEL == "gemini-3.5-flash-lite"` in `ml_pipeline/perception/instruction_parser.py`, `MODEL_RECIPE["parser"]` in `ml_pipeline/robot_pipeline.py` references `DEFAULT_GEMINI_MODEL`, and no stale `gemini-2.5-*` or `gemini-3.5-flash` (non-lite) model strings remain in `ml_pipeline/` or `tests/`. | `ml_pipeline/perception/instruction_parser.py:9` sets `DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"`; `ml_pipeline/robot_pipeline.py:25` sets `"parser": DEFAULT_GEMINI_MODEL`; `git grep -n "3\.5" -- ml_pipeline/ tests/ pyproject.toml langgrasp_contract/` and `git grep -n "2\.5" -- ml_pipeline/ tests/ pyproject.toml langgrasp_contract/` show no other Gemini model strings. | **PASS** |
| 2 | Update unit test model assertion and pass test suite | `tests/test_robot_integration.py` asserts `calls["model"] == integration.MODEL_RECIPE["parser"] == "gemini-3.5-flash-lite"`, and `pytest -q` exits 0 with all tests passing. | `tests/test_robot_integration.py:489` updated to `"gemini-3.5-flash-lite"`; auditor ran `pytest -q` after final edit -> `19 passed in 5.22s`. | **PASS** |
| 3 | Keep diff strictly within intended scope without regressions | `git diff` on scoped files contains only the 2-line model name update; no unintended behavioral changes or regressions are introduced. | Prior out-of-scope singleton shortcut in `ml_pipeline/perception/instruction_parser.py:147-148` was reverted. `git diff -- ml_pipeline/perception/instruction_parser.py tests/test_robot_integration.py` now shows only the 2-line change (`DEFAULT_GEMINI_MODEL` and `test_instruction_parser_gemini_strict_and_dotenv`). | **PASS** |
| 4 | Live Gemini API compatibility with `gemini-3.5-flash-lite` | Live `InstructionParser(strict=True).parse(...)` succeeds against the Gemini API using `gemini-3.5-flash-lite`. | Caller reported `OK in 6.91 s: ParsedTask(target_object_description='white mug', action='pick', constraints=[], priority=1, target_part='handle', avoid_part=None)`. Not independently re-executed by the auditor. | **UNVERIFIED** |

---

## Summary of Changes & Context

- `ml_pipeline/perception/instruction_parser.py`: Updated `DEFAULT_GEMINI_MODEL` from `"gemini-3.5-flash"` to `"gemini-3.5-flash-lite"`. Because `InstructionParser.__init__` defaults `model_name` to `DEFAULT_GEMINI_MODEL` and `ml_pipeline/robot_pipeline.py` sets `MODEL_RECIPE["parser"] = DEFAULT_GEMINI_MODEL`, both parsing, Set-of-Mark disambiguation, and voice transcription (when invoked via `integration.py` using `MODEL_RECIPE["parser"]`) route to `"gemini-3.5-flash-lite"`.
- `tests/test_robot_integration.py`: Updated `test_instruction_parser_gemini_strict_and_dotenv` to assert `calls["model"] == integration.MODEL_RECIPE["parser"] == "gemini-3.5-flash-lite"`.
- **Working tree hygiene:** Unrelated unstaged modifications/deletions (`ml_pipeline/__pycache__/*.pyc`, `sim/outputs/custom_test/*`, `test_logs/*`) and untracked files (`langgrasp_ml.egg-info/`, `markdowns/ROS-MDs/`, `markdowns/final integration.md`, `markdowns/ros-integration-runbook.md`, `test_logs/*`) must remain excluded when staging this commit.

---

## Verification Limits

- **Mocked unit tests:** `tests/test_robot_integration.py` mocks `google.genai.Client` (`FakeClient`); it verifies model-name plumbing and HTTP options, not live Gemini API availability.
- **Live API call not re-run by auditor:** `.env` was not inspected and no live Gemini network call was executed during this audit; live API verification rests on the caller-reported check.

---

## Project Status

- **Ready to commit** the scoped files (`ml_pipeline/perception/instruction_parser.py`, `tests/test_robot_integration.py`, and `markdowns/commit audits/commit_ed77317_gemini_3_5_flash_lite.md`) with `Audit-File: markdowns/commit audits/commit_ed77317_gemini_3_5_flash_lite.md`.
