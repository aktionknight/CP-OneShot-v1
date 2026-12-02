"""Show how a spoken instruction is transcribed and parsed, without robot inference."""

import argparse
from dataclasses import asdict
import json

from ml_pipeline.perception.instruction_parser import InstructionParser
from ml_pipeline.voice import capture_instruction


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=5,
                        help="Recording duration from 0.5 to 30 seconds. Audio is sent to Gemini.")
    args = parser.parse_args(argv)
    if not 0.5 <= args.seconds <= 30:
        parser.error("--seconds must be between 0.5 and 30")

    instruction_parser = InstructionParser(strict=True)
    try:
        transcript = capture_instruction(args.seconds, instruction_parser.model_name)
    except Exception as exc:
        parser.exit(1, f"Voice input failed: {exc}\n")
    print(f"Transcript: {transcript}", flush=True)
    try:
        task = instruction_parser.parse(transcript)
    except Exception as exc:
        parser.exit(1, f"Instruction parsing failed: {exc}\n")
    print(json.dumps(asdict(task), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
