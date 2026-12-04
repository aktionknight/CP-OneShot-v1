"""Translate one ML decision into waypoints for the arm's IK server.

The LangGrasp control interface (``~/langgrasp_ui/server.py``) captures a scene
directory (``rgb.png``, ``depth.npy``, ``meta.json``), runs a script and plans
inverse kinematics for the ``targets.json`` that script writes. This module is
the ML side of that exchange:

    python -m ml_pipeline.ui_bridge --scene work/scene --out work/targets.json \
        --instruction "pick up the red can" [--target "red can"]

It runs :class:`RobotPipeline` (Gemini parse, Grounding DINO, SAM 2, side-grasp
sampler, CLIP part scoring), measures the selected object in ``base_link`` and
writes three waypoints: ``grasp`` (jaws open), ``close`` and ``lift``.

Target contract agreed with the server (03 Dec 2026):

* ``position_base`` is the object-axis centre the fingertips should reach; its
  z is the fingertip height. The server applies the fixed-jaw offset itself.
* ``object_width_m`` and ``object.top_z_base`` are always sent, so the offset
  uses the measured width and the hover clears the object.
* Every pick approaches from above (``approach_base`` = straight down). The
  server moves above the object first and then descends vertically.
* ``jaw_axis_base`` is horizontal: the direction the jaws close along.

Nothing here moves the arm. The server plans only when asked and executes only
after a person presses Execute.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from langgrasp_contract.contracts import GRIPPER_WIDTH_MAX_M, REACH_MAX_M, REACH_MIN_M

DOWN = np.array([0.0, 0.0, -1.0])
UNCALIBRATED_REASON = "Missing calibrated score threshold"
NO_FEASIBLE_REASON = "no feasible candidates after platform filtering"


@dataclass(frozen=True)
class TargetSettings:
    table_z_default: float = 0.0        # server's table height in base_link (recalibrated 03 Dec)
    tip_above_table_m: float = 0.010    # grasp fingertips this far above the table
    open_margin_m: float = 0.025        # open this much wider than the object
    squeeze_m: float = 0.035            # close this much narrower than the object (firm squeeze)
    lift_m: float = 0.055
    allow_uncalibrated: bool = True     # no score threshold is calibrated yet
    allow_geometry_only: bool = True    # top-down pick when no side grasp passes


# ----------------------------------------------------------------- geometry
def jaw_axis(approach, roll):
    """Jaw closing direction as the ML sampler defines roll (0 = lateral)."""
    approach = np.asarray(approach, dtype=float)
    lateral = np.cross([0.0, 0.0, 1.0], approach)
    lateral /= np.linalg.norm(lateral)
    return np.cos(roll) * lateral + np.sin(roll) * np.cross(approach, lateral)


def circle_fit(xy):
    """Least-squares circle through the visible side of a round object (top view).

    The camera sees only the near half of a can or cup, so the centroid of the
    visible points sits toward the camera. A circle fit recovers the axis.
    """
    xy = np.asarray(xy, dtype=float)
    if len(xy) < 30:
        return None
    x, y = xy[:, 0], xy[:, 1]
    a = np.column_stack((x, y, np.ones_like(x)))
    (c0, c1, c2), *_ = np.linalg.lstsq(a, x * x + y * y, rcond=None)
    cx, cy = c0 / 2, c1 / 2
    r = float(np.sqrt(max(c2 + cx * cx + cy * cy, 0.0)))
    resid = float(np.median(np.abs(np.hypot(x - cx, y - cy) - r)))
    return {"centre": [float(cx), float(cy)], "radius": r,
            "median_resid_m": resid, "n": int(len(xy))}


def table_height(points_base, object_xy, object_bottom, default):
    """Table z under the object: lower band of the non-object points nearby."""
    if points_base is None or not len(points_base):
        return default, "default"
    near = points_base[np.linalg.norm(points_base[:, :2] - object_xy, axis=1) < 0.15]
    near = near[near[:, 2] < object_bottom + 0.02]
    if len(near) < 200:
        return default, "default"
    z = float(np.median(near[:, 2]))
    if abs(z - default) > 0.04:      # implausible: probably not the table
        return default, "default"
    return z, "depth"


def measure_object(points_base, obstacle_base=None, table_default=0.0):
    """Extent of the selected object's cloud in base_link."""
    pts = np.asarray(points_base, dtype=float)
    lo, hi = np.quantile(pts[:, 2], [0.03, 0.97])
    band = pts[(pts[:, 2] > lo + 0.2 * (hi - lo)) & (pts[:, 2] < hi - 0.1 * (hi - lo))]
    top = pts[pts[:, 2] > hi - 0.01]
    table_z, source = table_height(obstacle_base, np.median(pts[:, :2], axis=0), lo, table_default)
    return {
        "n_points": int(len(pts)),
        "centroid_base": np.median(pts, axis=0).tolist(),
        "top_centre_xy": np.median(top[:, :2], axis=0).tolist() if len(top) >= 30 else None,
        "z_bottom": float(lo), "z_top": float(hi),
        "circle_xy": circle_fit(band[:, :2]),
        "table_z_base": table_z, "table_source": source,
        "points_xy": pts[:, :2],      # these three are used for the grasp; not serialised
        "band_xy": band[:, :2],
        "top_xy": top[:, :2],
    }


def _extent_along(points_xy, axis_xy):
    if points_xy is None or not len(points_xy):
        return 0.0
    proj = np.asarray(points_xy) @ axis_xy
    lo, hi = np.quantile(proj, [0.05, 0.95])
    return float(hi - lo)


def _span(points_xy, axis_xy, q=(0.005, 0.995)):
    lo, hi = np.quantile(np.asarray(points_xy) @ axis_xy, q)
    return float(lo), float(hi)


def jaw_from_depth(obj, step_deg=2.0, elongated_ratio=1.3):
    """Jaw direction, opening and centre from the measured cloud (top view).

    Elongated objects: the jaws close across the narrowest side of the top
    surface. Square or round objects: the jaws close sideways, perpendicular to
    the base->object direction. Closing radially puts the moving jaw where the
    arm sags most, and it lands on the object's edge (grasp thread, 03 Dec).
    The width is the larger of the top-surface and side-band extents along the
    jaw, so a lying cylinder is not under-measured from its top ridge. The centre
    is the middle of the top surface's extent box. None without enough points.
    """
    top, band = obj.get("top_xy"), obj.get("band_xy")
    ref = top if top is not None and len(top) >= 30 else band
    if ref is None or len(ref) < 30:
        return None
    spans = []
    for theta in np.radians(np.arange(0.0, 180.0, step_deg)):
        axis = np.array([np.cos(theta), np.sin(theta)])
        lo, hi = _span(ref, axis)
        spans.append((hi - lo, axis))
    narrow, axis = min(spans, key=lambda sp: sp[0])
    perp = np.array([-axis[1], axis[0]])
    a_lo, a_hi = _span(ref, axis)
    p_lo, p_hi = _span(ref, perp)
    centre = axis * (a_lo + a_hi) / 2 + perp * (p_lo + p_hi) / 2
    # aspect of the box aligned with the narrow side (a square's diagonal is not "long")
    elongated = (p_hi - p_lo) > elongated_ratio * max(narrow, 1e-6)
    if not elongated and np.linalg.norm(centre) > 1e-6:
        axis = np.array([-centre[1], centre[0]]) / np.linalg.norm(centre)   # sideways
    widths = [_span(ref, axis)[1] - _span(ref, axis)[0]]
    if band is not None and len(band) >= 30:
        widths.append(_span(band, axis)[1] - _span(band, axis)[0])
    return {"jaw": np.r_[axis, 0.0], "width": float(max(widths)), "centre_xy": centre,
            "from": "top surface" if ref is top else "side band",
            "shape": "elongated" if elongated else "square or round"}


ALT_OFFSETS_DEG = (90, 45, -45, 20, -20, 65, -65, 10, -10, 35, -35)


def jaw_alternatives(obj, jaw, settings, max_n=10):
    """Other jaw directions for retries, best first: the primary rotated by the
    offsets above (90 deg = closing on the other pair of faces). Each gets its own
    width measured from depth along that direction; ones the jaws cannot span are
    left out. Rotating about the vertical keeps the approach straight down."""
    top, band = obj.get("top_xy"), obj.get("band_xy")
    clouds = [c for c in (top, band) if c is not None and len(c) >= 30]
    if not clouds:
        return []
    base = np.arctan2(jaw[1], jaw[0])
    out, seen = [], set()
    for off in ALT_OFFSETS_DEG:
        th = base + np.radians(off)
        axis = np.array([np.cos(th), np.sin(th)])
        if axis[0] < 0 or (abs(axis[0]) < 1e-9 and axis[1] < 0):
            axis = -axis                     # a jaw axis and its negative are the same grasp
        key = round(float(np.degrees(np.arctan2(axis[1], axis[0]))) % 180)
        if key in seen:
            continue
        seen.add(key)
        width = max(_span(c, axis)[1] - _span(c, axis)[0] for c in clouds)
        open_w = width + settings.open_margin_m
        if open_w > GRIPPER_WIDTH_MAX_M:
            continue
        out.append({"rotation_deg": off, "jaw_axis_base": [float(axis[0]), float(axis[1]), 0.0],
                    "object_width_m": float(width), "open_width_m": float(open_w),
                    "close_width_m": float(max(0.0, width - settings.squeeze_m))})
        if len(out) >= max_n:
            break
    return out


def geometry_grasp(obj):
    """Top-down grasp from the object cloud alone: jaws across its narrow side."""
    xy = np.asarray(obj["points_xy"], dtype=float)
    centre = np.median(xy, axis=0)
    _, vecs = np.linalg.eigh(np.cov((xy - centre).T))
    minor = vecs[:, 0]                       # smallest spread: close the jaws along it
    radial = np.r_[centre, 0.0] / max(np.linalg.norm(centre), 1e-9)
    return {"position_base": [*centre, obj["z_top"]], "approach_base": radial.tolist(),
            "jaw_axis_base": [minor[0], minor[1], 0.0], "roll_rad": 0.0,
            "width_m": _extent_along(xy, minor), "score": None, "source": "mask geometry"}


# ------------------------------------------------------------ translation
def build_targets(decision: dict, obj: dict | None, instruction: str,
                  settings: TargetSettings = TargetSettings(), extra: dict | None = None):
    """DecisionResult JSON + measured object -> the server's targets.json.

    Raises ``ValueError`` with a plain reason when no safe target exists.
    """
    task = (extra or {}).get("task") or {}
    part_constrained = bool(task.get("target_part") or task.get("avoid_part"))
    best = decision.get("best")
    # Mannat (04 Dec): no detection, no run. Without a detected and measured
    # object nothing is written, so the UI has nothing to plan or execute.
    if (extra or {}).get("detection") is None and "detection" in (extra or {}):
        raise ValueError(f"nothing detected: {decision.get('reason') or 'no target object in the scene'}")
    if not obj or obj.get("points_xy") is None or len(obj["points_xy"]) < 30:
        raise ValueError("nothing detected: the object has no usable depth points"
                         + (f" ({decision.get('reason')})" if not decision.get("accepted") else ""))
    notes = []
    if best is None:
        # The ML side-grasp filter models a horizontal approach. The server picks
        # from above, so a target the filter rejected can still be picked: use the
        # segmented object's own geometry, without a semantic grasp score.
        if not (settings.allow_geometry_only and decision.get("reason") == NO_FEASIBLE_REASON
                and not task.get("target_part") and not task.get("avoid_part")
                and obj.get("points_xy") is not None and len(obj["points_xy"]) >= 30):
            raise ValueError(f"no grasp: {decision.get('reason')}")
        best = geometry_grasp(obj)
        notes.append("no side grasp passed the ML filter; top-down grasp from the object mask only")
    elif not decision.get("accepted"):
        if not (settings.allow_uncalibrated and decision.get("reason") == UNCALIBRATED_REASON):
            raise ValueError(f"grasp rejected: {decision.get('reason')}")
        notes.append("no calibrated score threshold yet; using the best-ranked grasp")

    pos = np.asarray(best["position_base"], dtype=float).copy()
    width = float(best["width_m"])
    jaw = (np.asarray(best["jaw_axis_base"], dtype=float) if "jaw_axis_base" in best
           else jaw_axis(best["approach_base"], float(best["roll_rad"])))
    approach = np.asarray(best["approach_base"], dtype=float) if part_constrained else DOWN
    centre_source = "ml grasp"
    table_z = float(obj.get("table_z_base", settings.table_z_default))
    top_z = obj.get("z_top")
    if not part_constrained:
        jaw[2] = 0.0
        if np.linalg.norm(jaw) < 0.5:
            jaw = jaw_axis(best["approach_base"], 0.0)
            jaw[2] = 0.0
            notes.append("ML jaw axis was near vertical; jaws set square to the arm")
        geo = jaw_from_depth(obj)
        if geo is not None:
            jaw, width, centre_source = geo["jaw"], geo["width"], geo["from"]
            pos[:2] = geo["centre_xy"]
            notes.append(f"{geo['shape']} object: jaws close "
                         + ("across its short side" if geo["shape"] == "elongated"
                            else "sideways (perpendicular to the base->object direction)"))
        pos[2] = table_z + settings.tip_above_table_m
    jaw /= np.linalg.norm(jaw)

    reach = float(np.linalg.norm(pos[:2]))
    if not REACH_MIN_M <= reach <= REACH_MAX_M:
        raise ValueError(f"object {reach:.3f} m from the base, outside "
                         f"{REACH_MIN_M}..{REACH_MAX_M} m")
    open_w = width + settings.open_margin_m
    if open_w > GRIPPER_WIDTH_MAX_M:
        raise ValueError(f"object {width*1000:.0f} mm wide; the jaws open only "
                         f"{GRIPPER_WIDTH_MAX_M*1000:.0f} mm")
    close_w = max(0.0, width - settings.squeeze_m)

    def waypoint(name, p, w):
        return {"name": name, "position_base": [float(v) for v in p],
                "approach_base": approach.tolist(), "jaw_axis_base": [float(v) for v in jaw],
                "gripper_width_m": float(w)}

    return {
        "instruction": instruction,
        "generated_by": "ml_pipeline.ui_bridge",
        "table_z_base": table_z,
        "object_width_m": width,
        # Optional, for retries (server may ignore): other jaw directions about the
        # same centre and height, each with its own measured opening and squeeze.
        "part_constrained": part_constrained,
        "grasp_alternatives": [] if part_constrained else jaw_alternatives(obj, jaw, settings),
        "object": {"centre_base": [float(v) for v in pos], "width_m": width,
                   "top_z_base": None if top_z is None else float(top_z),
                   "centre_from": centre_source,
                   "table_from": obj.get("table_source", "default")},
        "ml": {"accepted": bool(decision.get("accepted")), "reason": decision.get("reason"),
               "confidence": decision.get("confidence"),
               "uncalibrated": not decision.get("accepted"), "grasp_ml": best,
               "notes": notes, **(extra or {})},
        "targets": [
            waypoint("grasp", pos, open_w),
            waypoint("close", pos, close_w),
            waypoint("lift", pos + [0.0, 0.0, settings.lift_m], close_w),
        ],
    }


# ------------------------------------------------------------------- scene
def load_ui_scene(directory: Path, instruction: str):
    """Read the server's scene directory (rgb.png, depth.npy, meta.json)."""
    import cv2

    from ml_pipeline.contracts import SceneInput
    from ml_pipeline.scene_io import validate_scene

    directory = Path(directory)
    meta = json.loads((directory / "meta.json").read_text())
    if meta.get("T_base_cam") is None:
        raise ValueError("scene has no T_base_cam (hand-eye calibration missing)")
    if meta.get("K") is None:
        raise ValueError("scene has no camera intrinsics")
    bgr = cv2.imread(str(directory / "rgb.png"), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("cannot read rgb.png")
    depth = np.load(directory / "depth.npy").astype(np.float32)
    # The D455 reports a few far outliers (~28 m); validate_scene reads >20 m as millimetres.
    depth[~np.isfinite(depth) | (depth <= 0) | (depth > 6.0)] = np.nan
    if depth.shape != bgr.shape[:2]:
        raise ValueError(f"depth {depth.shape} is not aligned with colour {bgr.shape[:2]}")
    dist = np.r_[np.asarray(meta.get("dist") or np.zeros(5), dtype=float).reshape(-1), np.zeros(5)][:5]
    scene = SceneInput(instruction, bgr, depth, np.asarray(meta["K"], float), dist,
                       np.asarray(meta["T_base_cam"], float), stamp=float(meta.get("stamp", 0.0)))
    validate_scene(scene)
    return scene


class _NoParser:
    def parse(self, instruction):
        raise RuntimeError("no parser: pass --target or set GEMINI_API_KEY")


def _default_pipeline():
    from ml_pipeline.robot_pipeline import RobotPipeline
    from ml_pipeline.grasp.side_sampler import sample_side_grasps

    def sample(points):
        return [grasp for tilt in (89.9, 80, 70, 60, 50, 45)
                for grasp in sample_side_grasps(points, elevation_deg=tilt)]

    options = {"sampler": sample, "platform_limits": {"max_elevation_deg": 90.0}}
    try:
        return RobotPipeline(**options)
    except Exception:                 # no Gemini key: --target still works
        return RobotPipeline(parser=_NoParser(), **options)


def infer(scene_dir, instruction, target=None, part=None, avoid=None, threshold=None,
          settings=TargetSettings(), pipeline=None):
    """Run the ML pipeline on a scene directory. Returns (ml_result, measured object)."""
    from ml_pipeline.contracts import ParsedTask
    from ml_pipeline.robot_pipeline import DecisionConfig, MODEL_RECIPE, RobotPipeline, reconstruct

    scene = load_ui_scene(Path(scene_dir), instruction)
    task = ParsedTask(instruction, target, "pick", part, avoid, []) if target else None
    if pipeline is None:
        pipeline = _default_pipeline()
    decision, info = pipeline.run(scene, DecisionConfig(threshold=threshold), task=task)
    decision_json = json.loads(decision.to_json())

    obj = None
    det = info.detection
    if det is not None and det.mask is not None:
        rgb = scene.rgb[..., ::-1].copy()
        rot, off = scene.T_base_cam[:3, :3], scene.T_base_cam[:3, 3]
        pts_cam = reconstruct(scene, rgb, det.mask, voxel_size=0.0015)
        if len(pts_cam):
            rest = reconstruct(scene, rgb, ~det.mask, voxel_size=0.01)
            obj = measure_object(pts_cam @ rot.T + off,
                                 rest @ rot.T + off if len(rest) else None,
                                 settings.table_z_default)
    ml_result = {
        "instruction": instruction, "decision": decision_json, "model_recipe": MODEL_RECIPE,
        "task": asdict(info.task) if info.task is not None else None,
        "detection": ({"label": det.label, "box": list(map(float, det.bbox_xyxy)),
                       "score": det.detection_score} if det is not None else None),
        "rejections": info.rejections[:50], "n_ranked": len(info.ranked),
        "object": None if obj is None else {k: v for k, v in obj.items() if not k.endswith("_xy")
                                            or k in ("top_centre_xy", "circle_xy")},
    }
    return ml_result, obj


def run(scene_dir, instruction, target=None, part=None, avoid=None, threshold=None,
        settings=TargetSettings(), pipeline=None):
    """Scene directory -> (targets, ml_result). Raises ValueError with ml_result attached."""
    ml_result, obj = infer(scene_dir, instruction, target, part, avoid, threshold, settings, pipeline)
    try:
        targets = build_targets(ml_result["decision"], obj, instruction, settings,
                                extra={"detection": ml_result["detection"], "task": ml_result["task"]})
    except ValueError as exc:
        exc.ml_result = ml_result
        raise
    return targets, ml_result


def serve(port, settings=TargetSettings()):
    """Keep the models loaded between picks (a cold load from E: takes ~80 s).

    POST / with {"scene", "out", "instruction"} and optional "target", "part",
    "avoid", "threshold", "ml_json"; the reply is {"ok", "log"}. Listens on
    localhost only and handles one request at a time (one GPU).
    """
    from http.server import BaseHTTPRequestHandler, HTTPServer

    cached = []

    def pipeline_for(target):
        # One pipeline, so each model sits on the GPU once. A given target skips parsing.
        if not cached:
            cached.append(_default_pipeline())
        return cached[0]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            lines = []
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if self.path.rstrip("/") == "/transcribe":
                    reply = _transcribe(body)
                    return self._reply(reply)
                code = _run_and_write(body["scene"], body["out"], body["instruction"],
                                      body.get("target"), body.get("part"), body.get("avoid"),
                                      body.get("threshold"), body.get("ml_json"), settings,
                                      pipeline_for(body.get("target")), lines.append)
                reply = {"ok": code == 0, "log": lines}
            except Exception as exc:          # keep serving after a bad request
                reply = {"ok": False, "log": lines + [f"[ml] worker error: {type(exc).__name__}: {exc}"]}
            for line in reply["log"]:
                print(line, flush=True)
            self._reply(reply)

        def _reply(self, reply):
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    print(f"[ml] worker listening on 127.0.0.1:{port}", flush=True)
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


def _transcribe(body):
    """Browser recording (base64 WAV) -> text, with the repo's Gemini transcription."""
    import base64

    from ml_pipeline.perception.instruction_parser import DEFAULT_GEMINI_MODEL
    from ml_pipeline.voice import transcribe_audio

    try:
        audio = base64.b64decode(body["audio_b64"])
        text = transcribe_audio(audio, body.get("mime_type", "audio/wav"), DEFAULT_GEMINI_MODEL)
    except Exception as exc:
        return {"ok": False, "log": [f"[voice] {type(exc).__name__}: {exc}"]}
    print(f"[voice] heard: {text!r}", flush=True)
    return {"ok": True, "text": text, "log": [f"[voice] heard: {text!r}"]}


def _say_flow(ml_result, say):
    """How the instruction moved through the pipeline: parse -> detection -> decision."""
    if not ml_result:
        return
    task = ml_result.get("task") or {}
    if task:
        say(f"[ml] parsed task: object={task.get('target_object')!r} action={task.get('action')!r} "
            f"part={task.get('target_part')!r} avoid={task.get('avoid_part')!r} "
            f"constraints={task.get('constraints')}")
    det = ml_result.get("detection")
    if det:
        say(f"[ml] detected {det['label']!r} score {det['score']:.2f} box "
            f"{[round(v) for v in det['box']]}")
    say(f"[ml] decision: {ml_result['decision']['reason']}")


def _run_and_write(scene, out, instruction, target, part, avoid, threshold, ml_json,
                   settings, pipeline, say=print):
    """Run one pick request and write targets.json. Returns 0, or 2 with no targets."""
    ml_result = None
    say(f"[ml] instruction (verbatim): {instruction!r}")
    try:
        targets, ml_result = run(scene, instruction, target, part, avoid, threshold,
                                 settings, pipeline)
    except ValueError as exc:
        ml_result = getattr(exc, "ml_result", None)
        _say_flow(ml_result, say)
        say(f"[ml] no targets: {exc}")
        return 2
    finally:
        if ml_json and ml_result is not None:
            Path(ml_json).write_text(json.dumps(ml_result, indent=1))
    Path(out).write_text(json.dumps(targets, indent=1))
    d, o = ml_result["decision"], targets["object"]
    _say_flow(ml_result, say)
    say(f"[ml] object centre {np.round(o['centre_base'], 3).tolist()} ({o['centre_from']}), "
        f"width {o['width_m']*1000:.0f} mm, top z {o['top_z_base']}, table z "
        f"{targets['table_z_base']:.3f} ({o['table_from']})")
    for note in targets["ml"]["notes"]:
        say(f"[ml] note: {note}")
    say(f"[ml] timings ms: {json.dumps({k: round(v) for k, v in d['timings_ms'].items()})}")
    say(f"[ml] wrote {len(targets['targets'])} waypoints to {out}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--serve", type=int, metavar="PORT",
                    help="run as a resident worker that keeps the models loaded")
    ap.add_argument("--scene", type=Path)
    ap.add_argument("--out", type=Path, help="targets.json for the IK server")
    ap.add_argument("--instruction")
    ap.add_argument("--target", help="object description; skips Gemini parsing")
    ap.add_argument("--part", help="part to grasp (with --target)")
    ap.add_argument("--avoid", help="part to avoid (with --target)")
    ap.add_argument("--threshold", type=float, help="calibrated score threshold, if one exists")
    ap.add_argument("--strict", action="store_true",
                    help="refuse grasps that the calibrated gate did not accept")
    ap.add_argument("--ml-json", type=Path, help="also save the raw ML result here")
    a = ap.parse_args(argv)
    settings = TargetSettings(allow_uncalibrated=not a.strict, allow_geometry_only=not a.strict)
    if a.serve:
        return serve(a.serve, settings)
    if not (a.scene and a.out and a.instruction):
        ap.error("--scene, --out and --instruction are required unless --serve is given")
    return _run_and_write(a.scene, a.out, a.instruction, a.target, a.part, a.avoid,
                          a.threshold, a.ml_json, settings, None)


if __name__ == "__main__":
    sys.exit(main())
