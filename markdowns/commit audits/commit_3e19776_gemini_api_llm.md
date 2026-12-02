# Commit Audit: Replace Ollama LLM Provider with Gemini API

- **Base Commit:** `3e19776` (`Document one-shot ROS picking experiments and evaluation`)
- **Audit Scope:** Pre-commit audit for replacing the local Ollama LLM provider with the Google Gemini API and `.env`-based API key configuration
- **Overall Verdict:** **PASS**
- **Delegation Decision:** Implementation was handled directly without spawning implementation subagents because the changes are small and tightly coupled across `InstructionParser`, `MODEL_RECIPE`, dependency metadata, and `.env` configuration.

---

## Original Prompt & Context

- **Original Prompt:** `"replace the LLM provider with a gemini api call i will paste the key into the env file"`
- **Intended Commit Scope:**
  - `.gitignore` (added `.env`)
  - `.env.example` (template with `GEMINI_API_KEY` placeholder)
  - `pyproject.toml` (replaced `ollama` with `google-genai` and `python-dotenv` in `inference` optional dependencies)
  - `ml_pipeline/perception/instruction_parser.py` (replaced `ollama` with `google.genai.Client` using `gemini-2.5-flash`, resolving `GEMINI_API_KEY` from `api_key`, `os.environ`, or `.env` via `dotenv_values`)
  - `ml_pipeline/robot_pipeline.py` (updated `MODEL_RECIPE["parser"]` to `"gemini-2.5-flash"`)
  - `ml_pipeline/pipeline.py` (updated `run_pipeline` docstring from Ollama to Gemini API)
  - `tests/test_robot_integration.py` (added `test_instruction_parser_gemini_strict_and_dotenv`)
  - Local `.env` file created with an empty `GEMINI_API_KEY=` placeholder (gitignored, not committed).

---

## Objective Verification Table

| # | Objective | Measurable Acceptance Check | Observed Evidence | Result |
|---|-----------|-----------------------------|-------------------|--------|
| 1 | Replace Ollama with Gemini API in `InstructionParser` | `ml_pipeline/perception/instruction_parser.py` removes `ollama`, uses `google.genai.Client` (`gemini-2.5-flash`, JSON MIME type, `temperature=0.0`, 15s timeout), and preserves `strict` / fallback `ParsedTask` behavior. | `ml_pipeline/perception/instruction_parser.py` lines 1–111 inspected; `git grep -n -i ollama -- ml_pipeline/ tests/ pyproject.toml .env.example` returned zero source matches. | **PASS** |
| 2 | Support `.env` API key loading and protect secrets | `_resolve_api_key()` checks `self.api_key`, `os.environ["GEMINI_API_KEY"]`, and `.env` via `dotenv_values`; `.env` is gitignored; `.env.example` exists as a template; local `.env` has an empty placeholder. | `ml_pipeline/perception/instruction_parser.py` lines 21–37; `.gitignore` line 2 (`git check-ignore -v .env` -> `.gitignore:2:.env`); `.env.example` lines 1–2; `.env` lines 1–2 (`GEMINI_API_KEY=`). | **PASS** |
| 3 | Update package dependencies, model recipe, and pipeline docs | `pyproject.toml` `inference` extras list `google-genai` and `python-dotenv` instead of `ollama`; `MODEL_RECIPE["parser"] == "gemini-2.5-flash"`; `ml_pipeline/pipeline.py` docstring references Gemini API. | `pyproject.toml` line 13; `ml_pipeline/robot_pipeline.py` line 24; `ml_pipeline/pipeline.py` line 25. | **PASS** |
| 4 | Automated test coverage and regression check | `tests/test_robot_integration.py` tests missing-key strict/fallback behavior and `.env` key resolution with `google.genai.Client`; `pytest -q` passes all tests. | `tests/test_robot_integration.py` lines 286–332 (`test_instruction_parser_gemini_strict_and_dotenv`); `pytest -q` exited 0 with `11 passed in 8.72s`. | **PASS** |

---

## Architectural & Design Summary

- **`InstructionParser` (`ml_pipeline/perception/instruction_parser.py`):**
  - Replaced `ollama.chat(...)` with `google.genai.Client(api_key=..., http_options=types.HttpOptions(timeout=15000))` calling `client.models.generate_content(...)` with `model="gemini-2.5-flash"`, `response_mime_type="application/json"`, and `temperature=0.0`.
  - Key resolution order in `_resolve_api_key()`: explicit `api_key` constructor argument -> `GEMINI_API_KEY` environment variable -> `.env` in `Path.cwd()` or repository root (`Path(__file__).resolve().parents[2] / ".env"`) via `python-dotenv`'s `dotenv_values`.
  - Preserved `strict=True` validation (raising on missing key or invalid `target_object_description` / `target_part` / `avoid_part`) and `strict=False` simulation fallback (`constraints=["fallback_parsing"]`).
- **Configuration & Packaging:**
  - `.gitignore` ignores `.env`; `.env.example` documents `GEMINI_API_KEY=your_gemini_api_key_here`.
  - `pyproject.toml` updates `inference` optional dependencies to include `google-genai` and `python-dotenv`.
  - `ml_pipeline/robot_pipeline.py` updates `MODEL_RECIPE["parser"]` to `"gemini-2.5-flash"`.

---

## Project Status

- The codebase is ready for Gemini-backed instruction parsing once the user pastes a valid key into `.env` (`GEMINI_API_KEY=...`).
- Note on working tree cleanliness: `git status -s` shows pre-existing uncommitted ROS integration files and test log changes in the workspace outside this task's scope; only the intended scope files should be staged for this commit.

---

## Verification Limits

- **Live Gemini API call not executed:** Because `.env` currently contains an empty `GEMINI_API_KEY=` placeholder, end-to-end network execution against Google's Gemini API was not run. `test_instruction_parser_gemini_strict_and_dotenv` verifies the request payload, `.env` resolution, strict validation, and fallback behavior using a mocked `google.genai.Client`.
