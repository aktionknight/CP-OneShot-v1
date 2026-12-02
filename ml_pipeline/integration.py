"""Command-line capture, replay, live inference and threshold calibration."""

import argparse
from dataclasses import asdict
import json
from importlib import import_module
from pathlib import Path

import numpy as np
from langgrasp_contract.contracts import HANDEYE_PATH, load_handeye

from ml_pipeline.robot_pipeline import DecisionConfig, MODEL_RECIPE, RobotPipeline
from ml_pipeline.scene_io import capture_realsense, load_scene, save_scene
from ml_pipeline.voice import capture_instruction


def read_config(path):
    if path is None:
        return DecisionConfig()
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data.get("model_recipe") != MODEL_RECIPE:
        raise ValueError("Calibration configuration does not match the inference model recipe")
    return DecisionConfig(**{key: data[key] for key in ("alpha", "beta", "threshold")})


def capture(args):
    transform = None
    if args.handeye:
        transform = load_handeye(args.handeye)
    elif args.transform:
        data = json.loads(args.transform.read_text(encoding="utf-8-sig"))
        transform = load_handeye(args.transform) if isinstance(data, dict) else np.asarray(data, dtype=float)
    source = capture_realsense
    if args.source:
        module, name = args.source.split(":", 1)
        source = getattr(import_module(module), name)
    return source(args.instruction, transform)


def write_run(scene, args):
    decision, info = RobotPipeline().run(scene, read_config(args.config))
    decision.to_json(args.output)
    if args.diagnostics:
        detection = info.detection
        payload = {
            "frame_id": info.frame_id, "stamp": info.stamp, "calibrated": info.calibrated,
            "task": asdict(info.task) if info.task is not None else None,
            "detection": ({"label": detection.label, "box": detection.bbox_xyxy,
                           "score": detection.detection_score,
                           "valid_points": (len(detection.points_cam)
                                            if detection.points_cam is not None else None)}
                          if detection is not None else None),
            "camera_candidates": info.camera_candidates,
            "rejections": info.rejections,
            "ranked": [asdict(candidate) for candidate in info.ranked],
        }
        args.diagnostics.write_text(json.dumps(
            payload, indent=2, default=lambda array: array.tolist(), allow_nan=False
        ), encoding="utf-8")
    print(decision.reason)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("record", help="Capture RGB-D without loading models")
    replay = commands.add_parser("replay", help="Run inference on a recorded bundle")
    live = commands.add_parser("live", help="Capture RGB-D and run inference")
    fit = commands.add_parser("calibrate", help="Fit a score threshold on labelled observations")
    for command in (record, live):
        command.add_argument("--source", help="Optional module:callable(instruction, transform)")
        calibration = command.add_mutually_exclusive_group()
        calibration.add_argument("--transform", type=Path, help="JSON camera-to-base matrix or hand-eye object")
        calibration.add_argument("--handeye", nargs="?", const=HANDEYE_PATH,
                                 help="Load a measured hand-eye file (default ~/.ros/so_arm_handeye.json)")
    record.add_argument("directory", type=Path)
    replay.add_argument("directory", type=Path)
    for command in (record, live, replay):
        instruction = command.add_mutually_exclusive_group(required=command is not replay)
        instruction.add_argument("--instruction", help="Use a typed instruction")
        instruction.add_argument("--voice", type=float, metavar="SECONDS",
                                 help="Record 0.5 to 30 seconds and send the audio to Gemini for transcription")
    for command in (replay, live):
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--diagnostics", type=Path)
        command.add_argument("--config", type=Path)
    live.add_argument("--record", type=Path, help="Also save the captured observation")
    fit.add_argument("labels", type=Path)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--plot", type=Path, required=True)
    fit.add_argument("--alpha", type=float, default=0.5)
    args = parser.parse_args(argv)
    if getattr(args, "voice", None) is not None:
        if not 0.5 <= args.voice <= 30:
            parser.error("--voice duration must be between 0.5 and 30 seconds")
        try:
            args.instruction = capture_instruction(args.voice, MODEL_RECIPE["parser"])
        except Exception as exc:
            parser.exit(1, f"Voice input failed: {exc}\n")
        print(f"Transcribed instruction: {args.instruction}")
    if args.command == "calibrate":
        from ml_pipeline.calibration import calibrate

        DecisionConfig(args.alpha, 1 - args.alpha)
        print(json.dumps(calibrate(args.labels, args.output, args.plot, args.alpha), indent=2))
    elif args.command == "record":
        save_scene(capture(args), args.directory)
    elif args.command == "replay":
        write_run(load_scene(args.directory, args.instruction), args)
    else:
        scene = capture(args)
        if args.record:
            save_scene(scene, args.record)
        write_run(scene, args)


if __name__ == "__main__":
    main()
