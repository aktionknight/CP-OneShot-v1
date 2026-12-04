#!/usr/bin/env python3
"""Run the CP-OneShot-v1 semantic-grasp pipeline on one interface scene.

Runs inside the ML venv (~/langgrasp_ml_venv), never in the server's python.
Called by ../ml_semantic_grasp.py; it does not move anything.

    infer.py --scene work/scene --out result.json --instruction "pick up the red can"
             [--target "red can" [--part ...] [--avoid ...]]   # skip Gemini parsing

The result JSON holds the repo's DecisionResult ("decision"), a short
diagnostics summary and the selected object's extent in base_link ("object").
"""
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ml_pipeline.contracts import ParsedTask, SceneInput
from ml_pipeline.robot_pipeline import DecisionConfig, MODEL_RECIPE, RobotPipeline, reconstruct
from ml_pipeline.scene_io import validate_scene


class _NoParser:
    """Stands in for Gemini when the task is given on the command line."""

    def parse(self, instruction):
        raise RuntimeError("no parser: pass --target or set GEMINI_API_KEY")


def load_ui_scene(directory: Path, instruction: str) -> SceneInput:
    import cv2

    meta = json.loads((directory / "meta.json").read_text())
    if meta.get("T_base_cam") is None:
        sys.exit("scene has no T_base_cam (hand-eye calibration missing)")
    if meta.get("K") is None:
        sys.exit("scene has no camera intrinsics")
    bgr = cv2.imread(str(directory / "rgb.png"), cv2.IMREAD_COLOR)
    if bgr is None:
        sys.exit("cannot read rgb.png")
    depth = np.load(directory / "depth.npy").astype(np.float32)
    # D455 reports a few far outliers (~28 m); the repo rejects >20 m as millimetres.
    depth[~np.isfinite(depth) | (depth <= 0) | (depth > 6.0)] = np.nan
    if depth.shape != bgr.shape[:2]:
        sys.exit(f"depth {depth.shape} is not aligned with colour {bgr.shape[:2]}")
    dist = np.asarray(meta.get("dist") or np.zeros(5), dtype=float).reshape(-1)
    dist = np.r_[dist, np.zeros(5)][:5]
    scene = SceneInput(instruction, bgr, depth, np.asarray(meta["K"], float), dist,
                       np.asarray(meta["T_base_cam"], float),
                       stamp=float(meta.get("stamp", 0.0)))
    validate_scene(scene)
    return scene


def circle_fit(xy):
    """Least-squares circle through the visible side of a round object (top view).

    The camera only sees the near half of an object, so the visible-point
    centroid sits ~0.4 r toward the camera. A circle fit recovers the axis.
    """
    if len(xy) < 30:
        return None
    x, y = xy[:, 0], xy[:, 1]
    A = np.column_stack((x, y, np.ones_like(x)))
    b = x * x + y * y
    (c0, c1, c2), *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = c0 / 2, c1 / 2
    r = float(np.sqrt(max(c2 + cx * cx + cy * cy, 0.0)))
    resid = float(np.median(np.abs(np.hypot(x - cx, y - cy) - r)))
    return {"centre": [float(cx), float(cy)], "radius": r, "median_resid_m": resid,
            "n": int(len(xy))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--instruction", required=True)
    ap.add_argument("--target", help="object description; skips Gemini parsing")
    ap.add_argument("--part", help="part to grasp (with --target)")
    ap.add_argument("--avoid", help="part to avoid (with --target)")
    ap.add_argument("--threshold", type=float, default=None,
                    help="calibrated score threshold; omit if none is calibrated")
    a = ap.parse_args()

    scene = load_ui_scene(a.scene, a.instruction)
    task = None
    kwargs = {}
    if a.target:
        task = ParsedTask(a.instruction, a.target, "pick", a.part, a.avoid, [])
        kwargs["parser"] = _NoParser()
    pipe = RobotPipeline(**kwargs)
    decision, info = pipe.run(scene, DecisionConfig(threshold=a.threshold), task=task)

    obj = None
    if info.detection is not None and info.detection.mask is not None:
        rgb = scene.rgb[..., ::-1].copy()
        pts_cam = reconstruct(scene, rgb, info.detection.mask)
        if len(pts_cam):
            pts = pts_cam @ scene.T_base_cam[:3, :3].T + scene.T_base_cam[:3, 3]
            lo, hi = np.quantile(pts[:, 2], [0.03, 0.97])
            obj = {"n_points": int(len(pts)),
                   "centroid_base": np.median(pts, axis=0).tolist(),
                   "z_bottom": float(lo), "z_top": float(hi),
                   "xy_extent": np.ptp(pts[:, :2], axis=0).tolist(),
                   "circle_xy": circle_fit(pts[(pts[:, 2] > lo + 0.2 * (hi - lo))
                                               & (pts[:, 2] < hi - 0.1 * (hi - lo)), :2])}

    det = info.detection
    out = {
        "decision": json.loads(decision.to_json()),
        "model_recipe": MODEL_RECIPE,
        "task": asdict(info.task) if info.task is not None else None,
        "detection": ({"label": det.label, "box": list(map(float, det.bbox_xyxy)),
                       "score": det.detection_score} if det is not None else None),
        "rejections": info.rejections[:50],
        "n_ranked": len(info.ranked),
        "ranked_top": [{"position_base": np.asarray(g.position_base).tolist(),
                        "approach_base": np.asarray(g.approach_base).tolist(),
                        "width_m": g.width_m, "roll_rad": g.roll_rad, "score": g.score,
                        "g_geometric": g.g_geometric, "g_semantic": g.g_semantic}
                       for g in info.ranked[:5]],
        "object": obj,
    }
    a.out.write_text(json.dumps(out, indent=1))
    print(f"[ml] {decision.reason}")
    print(f"[ml] timings ms: {json.dumps({k: round(v) for k, v in decision.timings_ms.items()})}")


if __name__ == "__main__":
    main()
