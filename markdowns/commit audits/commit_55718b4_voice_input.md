# Voice instruction commit audit

Base commit `55718b4`. The candidate adds microphone input as an optional source of instructions for the existing pipeline.

| Objective | Acceptance check | Observed evidence | Result |
| --- | --- | --- | --- |
| Accept a spoken prompt | Record a bounded microphone clip and return a Gemini transcript as the instruction | The audio regression test verifies the 16 kHz mono PCM WAV passed to Gemini, the returned transcript, and rejection of its no-speech marker. The recorder and API are test doubles. | Pass |
| Route speech through the CLI | `record`, `live`, and `replay` accept `--voice SECONDS` and use the resulting text | Record and replay tests exercise the override. Live command help exposes the same argument group, and source inspection confirms that live uses the shared transcript assignment and capture path. | Pass |
| Preserve typed inputs | Typed calls and replay of a recorded instruction remain supported. Invalid duration and mutually exclusive inputs are rejected | Existing record/replay/live tests and the new CLI regression checks passed. The optional dependency group leaves audio imports inside the voice function. | Pass |
| Show the transcript and extracted command in isolation | The standalone demo prints the transcript and strict parser output without running robot inference | The demo invokes the shared microphone recorder and instruction parser. The focused test checks the printed transcript and JSON action, object, and part against a mock instruction. | Pass |
| Keep the change scoped | The commit candidate consists of the voice module, standalone demo, CLI wiring, optional dependencies, focused tests and this audit | The index was empty at the initial review. The tracked diff and new modules were inspected. Pre-existing binary, log and documentation changes are outside the candidate scope. | Pass |

Overall verdict is pass for the candidate scope. The primary agent implemented the tightly coupled change directly and assigned the final audit to an independent agent. The auditor reran `python -B -m pytest -q` before the demo was added and observed 16 passing tests. The primary agent ran the suite with the demo and reported 17 passing tests. `git diff --check` passed with line-ending notices. Actual microphone capture and live Gemini transcription remain unverified.
