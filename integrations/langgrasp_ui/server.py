#!/usr/bin/env python3
"""LangGrasp control interface.

    python3 server.py                  # http://localhost:8080
    python3 server.py --port 9000 --urdf /path/to.urdf

Pipeline the UI drives:
    capture  ->  run your ML script  ->  targets.json  ->  IK  ->  review  ->  execute

Nothing moves until you press Execute. Standard library only; no pip installs.
"""
from __future__ import annotations

import argparse
import itertools, json
import os
import subprocess
import sys
import threading
import time
import traceback
from uuid import uuid4
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ik as IK                                   # noqa: E402
import ros_bridge                                 # noqa: E402
try:                                              # per-run logs for the report
    import run_logger as RUNLOG                   # noqa: E402
except Exception as _e:                           # never block the server on logging
    RUNLOG = None
    print(f"run logger unavailable: {_e}", flush=True)

DEFAULT_URDF = os.path.expanduser(
    "~/ros2_ws/src/SO-100-arm/so_arm_100_description/urdf/so_arm_100_5dof.urdf")
HANDEYE = os.path.expanduser("~/.ros/so_arm_handeye.json")
WORK = os.path.join(HERE, "work")
SCENE = os.path.join(WORK, "scene")
SCRIPTS = os.path.join(HERE, "scripts")
TARGETS = os.path.join(WORK, "targets.json")
ML_WORKER = "http://127.0.0.1:8765/"   # ml_pipeline.ui_bridge --serve

BOOT_ID = f"{time.time():.3f}"                 # changes on every restart; the page reloads
OPERATION = threading.Lock()
STATE = {
    "run_id": None, "plan_id": None,
    "bridge": None, "chain": None, "urdf": None, "T_base_cam": None,
    "targets": None, "solved": None, "log": [], "busy": False,
    "tool_axis": [0.0, -1.0, 0.0], "plan": None, "plan_q0": None,
    "jog_q": None, "jog_g": None,
}


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')}  {msg}"
    STATE["log"].append(line)
    del STATE["log"][:-400]
    print(line, flush=True)
    if RUNLOG is not None:
        RUNLOG.line(line)


# --------------------------------------------------------------- kinematics
def load_chain(urdf_path: str):
    chain = IK.parse_urdf(urdf_path)
    STATE["chain"], STATE["urdf"] = chain, urdf_path
    log(f"URDF loaded: {len(IK.movable(chain))} movable joints from {urdf_path}")
    return chain


def load_calibration():
    if not os.path.exists(HANDEYE):
        log(f"NO hand-eye calibration at {HANDEYE} - camera->base disabled")
        return None
    T = np.array(json.load(open(HANDEYE))["T_base_cam"], float)
    STATE["T_base_cam"] = T
    log(f"calibration loaded: camera at "
        f"({T[0,3]:+.3f}, {T[1,3]:+.3f}, {T[2,3]:+.3f}) m")
    return T



class OffsetBridge:
    """Joint zero-offset correction from the wide hand-eye solve.

    real angle = servo reading + offset. Everything in this server (FK, IK,
    planning, logs) works in REAL angles; the servos get reading-space
    commands (real - offset). Offsets come from so_arm_handeye.json
    "joint_offsets_deg" (only joints listed there; others 0)."""

    def __init__(self, inner, off_rad):
        self._b, self.off = inner, np.asarray(off_rad, float)

    def __getattr__(self, k):
        return getattr(self._b, k)

    def joints(self):
        q = self._b.joints()
        return None if q is None else np.asarray(q, float) + self.off

    def status(self):
        st = self._b.status()
        q = self.joints()
        if isinstance(st, dict) and isinstance(st.get("joints"), dict) and q is not None:
            st["joints"] = {n: float(v) for n, v in zip(ros_bridge.JOINT_NAMES, q)}
        return st

    def send(self, q, seconds=0.5):
        return self._b.send(np.asarray(q, float) - self.off, seconds)

    def move(self, q, seconds=3.0):
        r = self._b.move(np.asarray(q, float) - self.off, seconds)
        return r if r is None or r is False else np.asarray(r, float) + self.off


def load_joint_offsets():
    try:
        d = json.load(open(HANDEYE)).get("joint_offsets_deg") or {}
    except Exception:
        d = {}
    off = np.radians([float(d.get(n, 0.0)) for n in ros_bridge.JOINT_NAMES])
    STATE["joint_off"] = off
    if np.any(off):
        STATE["bridge"] = OffsetBridge(STATE["bridge"], off)
        # the servo range is fixed in READING space: real = reading + off must
        # also stay inside the URDF limits, so narrow them accordingly
        if STATE.get("chain"):
            for j, o in zip(IK.movable(STATE["chain"]), off):
                j.lower, j.upper = max(j.lower, j.lower + o), min(j.upper, j.upper + o)
        log("joint zero offsets (deg, real = reading + offset): " +
            ", ".join(f"{n} {v:+.2f}" for n, v in zip(ros_bridge.JOINT_NAMES, np.degrees(off)) if v))


# ------------------------------------------------------------------ capture
def capture_scene(scene=SCENE) -> dict:
    b = STATE["bridge"]
    rgb, depth = b.capture_rgbd()
    os.makedirs(scene, exist_ok=True)
    for name in ("rgb.png", "rgb.npy", "depth.npy", "meta.json"):
        fp = os.path.join(scene, name)
        if os.path.isfile(fp):
            os.unlink(fp)
    if depth is None or depth.shape != rgb.shape[:2]:
        raise RuntimeError("no aligned depth for the captured RGB frame")
    K, dist = b.intrinsics()
    try:
        import cv2
        if not cv2.imwrite(os.path.join(scene, "rgb.png"), rgb):
            raise RuntimeError("could not write the captured RGB frame")
    except ImportError:
        np.save(os.path.join(scene, "rgb.npy"), rgb)
    if depth is not None:
        np.save(os.path.join(scene, "depth.npy"), depth.astype(np.float32))
    meta = {
        "stamp": time.time(),
        "K": K.tolist() if K is not None else None,
        "dist": dist.tolist() if dist is not None else None,
        "T_base_cam": STATE["T_base_cam"].tolist() if STATE["T_base_cam"] is not None else None,
        "joints": {n: float(v) for n, v in zip(ros_bridge.JOINT_NAMES, b.joints())}
                  if b.joints() is not None else None,
        "rgb_shape": list(rgb.shape),
        "depth_valid_frac": (float(np.mean(np.isfinite(depth)))
                             if depth is not None else 0.0),
    }
    json.dump(meta, open(os.path.join(scene, "meta.json"), "w"), indent=1)
    log(f"captured {rgb.shape[1]}x{rgb.shape[0]}, "
        f"depth valid {meta['depth_valid_frac']*100:.0f}%")
    return meta


# ----------------------------------------------------------- script running
def run_script(path: str, timeout: int = 180, instruction: str = None,
               *, scene=SCENE, targets_path=TARGETS) -> dict:
    if not os.path.isabs(path):
        path = os.path.join(SCRIPTS, path)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    # 4 Dec: a failed run left the previous plan executable -- clear it first
    STATE["targets"] = None; STATE["solved"] = None
    STATE["plan"] = None; STATE["plan_q0"] = None
    if os.path.exists(targets_path):
        os.remove(targets_path)
    cmd = [sys.executable, "-I", path, "--scene", scene, "--out", targets_path]
    instruction = (instruction or "").strip()
    if instruction and os.path.basename(path).startswith("ml_"):   # only ML scripts take it
        cmd += ["--instruction", instruction]
        log(f"running {os.path.basename(path)}: {instruction!r}")
    else:
        log(f"running {os.path.basename(path)} ...")
    t0 = time.time()
    # -I so a stray module in the scene directory cannot shadow a real import.
    # stdout is streamed into the log so the UI shows progress as it happens.
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, cwd=HERE)
    err_buf = []
    err_thread = threading.Thread(target=lambda: err_buf.append(proc.stderr.read()), daemon=True)
    err_thread.start()
    timer = threading.Timer(timeout, proc.kill)
    timer.start()
    lines = []
    try:
        for line in proc.stdout:
            lines.append(line)
            if line.strip():
                log("  | " + line.rstrip()[:300])
        proc.wait()
    finally:
        timer.cancel()
    err_thread.join(5)
    dt = time.time() - t0
    stdout, stderr = "".join(lines), "".join(err_buf)
    if dt >= timeout:
        stderr += f"\nkilled after {timeout} s"
    out = {"returncode": proc.returncode, "stdout": stdout[-8000:],
           "stderr": stderr[-8000:], "seconds": round(dt, 2)}
    if proc.returncode != 0:
        log(f"script FAILED (exit {proc.returncode}) after {dt:.1f}s")
        out["targets"] = None
        return out
    if not os.path.exists(targets_path):
        log("script exited 0 but wrote no targets.json")
        out["targets"] = None
        out["error"] = f"no targets file written to {targets_path}"
        return out
    targets = json.load(open(targets_path))
    ok, why = validate_targets(targets)
    out["targets"] = targets
    out["valid"] = ok
    out["validation"] = why
    STATE["targets"] = targets if ok else None
    log(f"script finished in {dt:.1f}s - "
        f"{len(targets.get('targets', []))} target(s), valid={ok}")
    return out


def _runlog(stage, *args):
    """Record a stage of the current run; a logging failure is reported, never raised."""
    if RUNLOG is None:
        return
    err = getattr(RUNLOG, stage)(*args)
    if err:
        log(err)


def validate_targets(t) -> tuple:
    if not isinstance(t, dict):
        return False, "top level must be a JSON object"
    arr = t.get("targets")
    if not isinstance(arr, list) or not arr:
        return False, "'targets' must be a non-empty list"
    exact = bool(t.get("part_constrained"))
    if exact:
        if [w.get("name") for w in arr if isinstance(w, dict)] != ["grasp", "close", "lift"] or len(arr) != 3:
            return False, "part targets must contain grasp, close, then lift"
        contact_width = t.get("object_width_m")
        widths = [w.get("gripper_width_m") for w in arr]
        if (not all(isinstance(width, (int, float)) for width in [contact_width, *widths])
                or not 0 <= widths[1] == widths[2] < contact_width < widths[0] <= 0.145):
            return False, "part targets require a verified contact width and explicit open and close widths"
        for key in ("position_base", "approach_base", "jaw_axis_base"):
            if arr[0].get(key) != arr[1].get(key):
                return False, "part close must preserve the grasp pose"
    for i, w in enumerate(arr):
        if not isinstance(w, dict):
            return False, f"target {i} is not an object"
        p = w.get("position_base")
        if not (isinstance(p, (list, tuple)) and len(p) == 3):
            return False, f"target {i}: position_base must be [x,y,z] in metres"
        try:
            if not np.isfinite(np.array(p, float)).all():
                return False, f"target {i}: position_base must be finite"
        except Exception:
            return False, f"target {i}: position_base is not numeric"
        a = w.get("approach_base")
        if a is not None:
            if not (isinstance(a, (list, tuple)) and len(a) == 3):
                return False, f"target {i}: approach_base must be [x,y,z]"
            if np.linalg.norm(np.array(a, float)) < 1e-6:
                return False, f"target {i}: approach_base is a zero vector"
        jaw = w.get("jaw_axis_base")
        if exact:
            if a is None or jaw is None:
                return False, f"target {i}: part grasp requires an approach and jaw axis"
            jaw = np.asarray(jaw, float)
            if jaw.shape != (3,) or not np.isfinite(jaw).all() or not np.isclose(np.linalg.norm(jaw), 1):
                return False, f"target {i}: part grasp requires a finite unit jaw axis"
            approach = np.asarray(a, float)
            if (not np.isclose(np.linalg.norm(approach), 1) or abs(jaw @ approach) > 1e-5
                    or approach[2] > -0.7):
                return False, f"target {i}: part grasp requires orthogonal unit axes and a steep downward approach"
        g = w.get("gripper_width_m")
        if g is not None and not (0.0 <= float(g) <= 0.145):
            return False, f"target {i}: gripper_width_m {g} outside 0..0.145"
    ml = t.get("ml")
    if isinstance(ml, dict) and not ml.get("detection"):
        return False, "nothing was detected in the scene -- not attempting a run"
    return True, f"{len(arr)} target(s) valid"


# ----------------------------------------------------------------- solve IK
# ------------------------------------------------- motion plan (03 Dec 2026)
# One rule for every move (Mannat, 03 Dec): get ABOVE the target first, then
# go straight DOWN. Never travel sideways low over the table.
#   rise    -- if the fingertips are low, lift them straight up first
#   travel  -- one joint move to the hover pose HOVER_M above the target;
#              every pose along the way is checked against the table
#   descend -- straight down in STEP_M steps, same tilt and roll
# A waypoint already under the fingertips (close, lift) is one straight line.
# Targets are FINGERTIP positions (IK.TCP_OFFSET); the fingers are
# Fixed_Gripper -Y. "Solve IK" builds the whole plan and checks it with FK
# only -- that IS the dry run. "Execute" replays exactly that plan.
REACH_TOL_MM = 8.0     # how close the fingertips must land to call it reached
COMP_TARGET_MM = 3.0   # keep re-aiming until this close
COMP_PASSES = 3        # corrective re-aims after a move
COMP_MAX_DEG = 12.0    # never aim more than this past the real goal

TABLE_Z_DEFAULT = 0.0    # 4 Dec recalibration: table is at base_link z ~ -0.003   # table top in base_link, measured from depth 03 Dec
FLOOR_M = 0.006           # no gripper point is ever planned below table + this
TRAVEL_FLOOR_M = 0.030    # while travelling, everything stays this far above it
SAFE_Z_ABOVE_TABLE = 0.10 # fingertips rise to at least this before travelling
HOVER_OPTIONS_M = [0.08, 0.06, 0.05]  # travel ends this far above the target (highest that works)
STEP_M = 0.01             # straight-line step length
STEP_S = 0.8              # seconds per step
TRAVEL_DPS = 20.0         # travel speed (biggest joint change, deg/s)
TILTS_DEG = [90, 80, 70, 60, 50, 45]   # finger tilt below horizontal, steepest first
CONTACT_MM = 12.0         # fingertips this far above a downward step = touching something
MAX_STEP_JUMP_DEG = 20.0  # a straight-line step must not swing any joint further
STOP_SHORT_MAX_M = 0.015  # may stop a descent this far above the target if the table is in the way
MAX_ATTEMPTS = 5         # per waypoint: contact/miss -> back off up, retry with a variant
STALL_LOAD_PCT = 55.0    # 'blocked' needs a joint that did not move under this much servo load
CONTACT_CONFIRM = 2      # consecutive non-descending steps before calling it contact
ACCEPT_XY_MM = 10.0      # short of the plan but good enough to close: sideways error ...
ACCEPT_HIGH_MAX_MM = 25.0  # ... and this much high, while still ...
ACCEPT_BELOW_TOP_M = 0.015  # ... this far below the object's top
RETRY_OPEN_EXTRA_M = 0.010  # open this much wider on varied retries
RETRY_FIXED_GAP_M = 0.008   # and plan for an object this much wider (fixed jaw further out)
HOVER_TOL_MM = 15        # hover only has to be roughly right; the descent re-aims
OBJ_CLEAR_M = 0.035      # hover: fingertips this far above the object top (open jaw swings below the tips)


def _table_z() -> float:
    t = STATE.get("targets") or {}
    z = t.get("table_z_base")
    return float(z) if z is not None else TABLE_Z_DEFAULT


def _width_rad(w):
    return float(np.interp(np.clip(w, 0, 0.145),
                           [0.0, 0.048, 0.090, 0.120, 0.130, 0.145],
                           [-1.55, -1.00, -0.50, 0.00, 0.25, 0.50]))


def _clearance(q, width, table):
    return IK.min_point_z(STATE["chain"], q, width or 0.0) - table


def _roll_index():
    names = [j.name for j in IK.movable(STATE["chain"])]
    return names.index(IK.ROLL_JOINT) if IK.ROLL_JOINT in names else None


def _tilt_dir(tilt_deg, xy):
    r = np.array([xy[0], xy[1], 0.0])
    r = r / (np.linalg.norm(r) + 1e-12)
    t = np.radians(tilt_deg)
    return np.cos(t) * r + np.array([0.0, 0.0, -np.sin(t)])


def _line(q0, p_from, p_to, approach, jaw, width, table, floor):
    """IK every STEP_M along the straight fingertip line p_from -> p_to.
    Returns ([(q, p), ...], None) or (partial, reason)."""
    chain = STATE["chain"]
    ir = _roll_index()
    L = float(np.linalg.norm(p_to - p_from))
    n = max(1, int(np.ceil(L / STEP_M - 1e-9)))
    out, q = [], np.asarray(q0, float)
    for k in range(1, n + 1):
        p = p_from + (p_to - p_from) * k / n
        r = IK.solve_grasp(chain, p, approach, jaw, q0=q,
                           roll_ref=None if ir is None else q[ir],
                           seed_tries=3 if out else 10)
        if not r.ok:
            return out, f"step {k}/{n} (fingertips z {p[2]:.3f}): {r.reason}"
        jump = float(np.degrees(np.max(np.abs(r.q - q))))
        if jump > MAX_STEP_JUMP_DEG and out:
            return out, f"step {k}/{n}: joints would swing {jump:.0f} deg in one step"
        c = _clearance(r.q, width, table)
        if c < floor:
            return out, (f"step {k}/{n}: gripper would be {c*1000:.0f} mm above the "
                         f"table (minimum {floor*1000:.0f})")
        out.append((r.q, p))
        q = r.q
    return out, None


def _travel_ok(q_a, q_b, width, table):
    """Min clearance along the joint-space travel (what the controller does)."""
    worst = 1e9
    for s in np.linspace(0.0, 1.0, 31):
        worst = min(worst, _clearance(q_a + (q_b - q_a) * s, width, table))
    return worst


def _matches_contact_pose(q, position, approach, jaw, width):
    if q is None or not np.isfinite(q).all():
        return False
    p, rotation = IK.tcp_pose(STATE["chain"], q)
    centre = p - IK.grasp_offset(rotation, width)
    return (np.linalg.norm(centre - position) <= 0.003
            and (rotation @ IK.TOOL_AXIS) @ approach >= np.cos(np.radians(3))
            and abs((rotation @ IK.JAW_AXIS) @ jaw) >= np.cos(np.radians(3)))


def _plan_waypoint(q_cur, w, table, width_prev, ctx):
    """Plan one waypoint from joint state q_cur. Returns a dict.

    ctx carries what belongs to the object being worked on across waypoints:
      anchor  -- the original (unshifted) target xy of the last travel
      shift   -- fingertip shift for the fixed jaw (IK.grasp_offset), reused
                 by every later waypoint over the same object
      prev    -- the previous waypoint's original target
      obj_w   -- object width (m) for the jaw offset; None = no offset
      top_z   -- object top (m) if known; hover must clear it
    """
    chain = STATE["chain"]
    tgt0 = np.array(w["position_base"], float)        # as the script gave it
    app = np.array(w.get("approach_base") or [0, 0, -1], float)
    jaw = w.get("jaw_axis_base")
    jaw = None if jaw is None else np.array(jaw, float)
    if jaw is None:
        # no jaw direction given: keep the wrist roll as it is (4 Dec: a lift
        # without one re-picked the roll and twisted the held can 90 deg)
        jaw = IK.tcp_pose(STATE["chain"], q_cur)[1][:, 0].copy()
    width = w.get("gripper_width_m")
    width = width_prev if width is None else float(width)
    # first waypoint: open BEFORE moving whatever the gripper reads now
    exact = ctx.get("part_constrained", False)
    closing = (w["name"] == "close" if exact else
               ctx.get("prev") is not None and width is not None
               and width_prev is not None and width < width_prev - 1e-4)
    # opening happens before the moves, closing after them: check with the
    # width the gripper has while moving
    w_chk = (width_prev or 0.0) if closing else max(width or 0.0, width_prev or 0.0)
    p_cur, R_cur = IK.tcp_pose(chain, q_cur)
    d_cur = R_cur @ IK.TOOL_AXIS
    moves, notes = [], []
    if tgt0[2] - table < 0.0:
        return {"ok": False, "reason": f"target is {abs(tgt0[2]-table)*1000:.0f} mm BELOW the table"}

    same_obj = ctx.get("anchor") is not None and \
        np.hypot(*(tgt0[:2] - ctx["anchor"])) <= 0.02
    shift = ctx["shift"] if same_obj else np.zeros(3)
    tgt = tgt0 + shift

    straight_fail = None
    full = bool(w.get("_full")) or (exact and ctx.get("prev") is None)          # retry variant: always hover -> straight down
    same_pt = not full and ctx.get("prev") is not None and np.linalg.norm(tgt0 - ctx["prev"]) < 0.003
    near = not full and np.hypot(*(tgt[:2] - p_cur[:2])) <= 0.015
    if same_pt:
        # same point as the last waypoint (e.g. "close" after "grasp"): the arm
        # is already where that one ended (maybe stopped short) -- don't move
        q_end, tilt = np.asarray(q_cur, float), IK.down_deg(d_cur)
        notes.append("same point as the previous waypoint: no motion")
    elif near:
        # already above/below it: one straight line, keeping the current tilt
        if np.linalg.norm(tgt - p_cur) > 0.002:
            steps, err = _line(q_cur, p_cur, tgt, d_cur, jaw, w_chk, table, FLOOR_M)
            if not exact and err and "above the table" in err and tgt[2] < p_cur[2] \
                    and (steps[-1][1][2] if steps else p_cur[2]) - tgt[2] <= STOP_SHORT_MAX_M + 0.002:
                notes.append("stopped short of the target: table in the way")
                err = None
            if not err:
                moves += [{"kind": "step", "q": q, "p": p} for q, p in steps]
                notes.append(f"{len(steps)} step(s) {'up' if tgt[2] > p_cur[2] else 'down'}")
            else:
                straight_fail = "straight line failed (" + err.split(':')[0] + ")"
        else:
            notes.append("no motion")
        if straight_fail is None:
            q_end = moves[-1]["q"] if moves else np.asarray(q_cur, float)
            tilt = IK.down_deg(d_cur)
    if exact and ctx["prev"] is not None and (straight_fail or not (same_pt or near)):
        return {"ok": False, "reason": straight_fail or "cannot lift the verified grasp vertically"}
    if straight_fail is not None or not (same_pt or near):
        if straight_fail:
            notes.append(straight_fail + ": full approach instead")
        # 1. rise straight up if low
        q_r, p_r = np.asarray(q_cur, float), p_cur
        z_safe = table + SAFE_Z_ABOVE_TABLE
        if p_cur[2] < z_safe - 0.005:
            steps, err = _line(q_cur, p_cur, np.array([p_cur[0], p_cur[1], z_safe]),
                               d_cur, None, w_chk, table, FLOOR_M)
            if steps:
                moves += [{"kind": "step", "q": q, "p": p} for q, p in steps]
                q_r, p_r = steps[-1]
                notes.append(f"rise {len(steps)} cm")
            if err and exact:
                return {"ok": False, "reason": "cannot rise safely: " + err}
            if err:
                notes.append("rise stopped early (" + err.split(':')[0] + ")")
        # 2. hover + 3. descent: steepest tilt, then highest hover, that works
        ir = _roll_index()
        obj_w = ctx.get("obj_w")
        min_hover_z = max(tgt0[2] + 0.04, (ctx.get("top_z") or -1) + OBJ_CLEAR_M)
        tried, chosen = [], None
        want_tilt = IK.down_deg(app)
        tilts = [want_tilt] if exact else ([t for t in TILTS_DEG if t <= want_tilt + 1e-6] or [want_tilt])
        for tilt in tilts:
            a = app if exact else _tilt_dir(tilt, tgt0[:2])
            need = min_hover_z - tgt0[2]
            for hover_m in [h for h in (w.get("_hover") or HOVER_OPTIONS_M) if h >= need - 1e-6] or                     [round(need + 0.005, 3), round(need + 0.02, 3)]:
                if tgt0[2] + hover_m < min_hover_z - 1e-6:
                    continue
                # the jaw offset depends on the roll the IK picks, so solve,
                # read the jaw direction, shift the target, solve again
                hover_offset = -a * hover_m / -a[2] if exact else np.array([0, 0, hover_m])
                shift_t = np.zeros(3)
                r = None
                for _ in range(3 if obj_w else 1):
                    t_eff = tgt0 + shift_t
                    # keep the roll branch of the previous pass: the jaw axis
                    # is +/- ambiguous, and a flipped roll flips the shift
                    rr = None if ir is None else (r.q[ir] if r is not None and r.ok else q_r[ir])
                    r = IK.solve_grasp(chain, t_eff + hover_offset, a, jaw, q0=q_r,
                                       roll_ref=rr)
                    if not r.ok or not obj_w:
                        break
                    _, R_h = IK.tcp_pose(chain, r.q)
                    new = IK.grasp_offset(R_h, obj_w)
                    if not exact:
                        new[2] = 0.0                       # shift sideways only
                    if np.linalg.norm(new - shift_t) < 0.001:
                        break
                    shift_t = new
                if not r.ok:
                    tried.append(f"{tilt}deg/{hover_m*100:.0f}cm: hover {r.reason}")
                    continue
                t_eff = tgt0 + shift_t
                hov = t_eff + hover_offset
                miss = np.linalg.norm(IK.tcp_pose(chain, r.q)[0] - hov)
                if miss > 0.004:
                    # 4 Dec: the shift iteration ran out while flipping sides,
                    # so the hover joints pointed at the OTHER end of the can
                    tried.append(f"{tilt}deg/{hover_m*100:.0f}cm: hover pose {miss*1000:.0f} mm from hover point (jaw side not settled)")
                    continue
                if _clearance(r.q, w_chk, table) < TRAVEL_FLOOR_M:
                    tried.append(f"{tilt}deg/{hover_m*100:.0f}cm: hover pose too close to the table")
                    continue
                down, err = _line(r.q, hov, t_eff, a, jaw, w_chk, table, FLOOR_M)
                short_mm = 0.0
                if not exact and err and "above the table" in err and down \
                        and down[-1][1][2] - t_eff[2] <= STOP_SHORT_MAX_M + 1e-6:
                    short_mm = (down[-1][1][2] - t_eff[2]) * 1000
                    err = None
                if err:
                    tried.append(f"{tilt}deg/{hover_m*100:.0f}cm: descent {err}")
                    continue
                c = _travel_ok(q_r, r.q, w_chk, table)
                if c < TRAVEL_FLOOR_M:
                    tried.append(f"{tilt}deg/{hover_m*100:.0f}cm: travel dips to {c*1000:.0f} mm above the table")
                    continue
                chosen = (tilt, hover_m, r.q, hov, down, c, short_mm, shift_t)
                break
            if chosen:
                break
        if chosen is None:
            return {"ok": False, "reason": "no safe approach -- " + " | ".join(tried[-3:])}
        tilt, hover_m, q_h, hov, down, c, short_mm, shift = chosen
        ctx["anchor"], ctx["shift"] = tgt0[:2].copy(), shift
        moves.append({"kind": "travel", "q": q_h, "p": hov})
        moves += [{"kind": "step", "q": q, "p": p} for q, p in down]
        notes.append(f"travel (min {c*1000:.0f} mm above table)")
        descent = "along the verified approach" if exact else "vertically"
        notes.append(f"hover {hover_m*100:.0f} cm up, {len(down)} steps {descent} at {tilt:g} deg tilt")
        if obj_w:
            notes.append(f"fingertips {np.linalg.norm(shift)*1000:.0f} mm off the object centre "
                         f"(fixed jaw, object {obj_w*1000:.0f} mm wide)")
        if short_mm > 0:
            notes.append(f"STOPS {short_mm:.0f} mm above the target (table in the way at this tilt)")
        q_end = down[-1][0] if down else q_h
    if exact and not _matches_contact_pose(q_end, tgt0, app, jaw, ctx["obj_w"]):
        return {"ok": False, "reason": "IK cannot preserve the verified part grasp pose"}
    ctx["prev"] = tgt0
    p_end, _ = IK.tcp_pose(chain, q_end)
    clear = min([_clearance(m["q"], w_chk, table) for m in moves] or
                [_clearance(q_end, w_chk, table)])
    return {"ok": True, "moves": moves, "q_end": q_end, "tilt": tilt,
            "requested_tcp": tgt0 + shift,
            "width": width, "close_after": closing,
            "err_mm": float(np.linalg.norm(p_end - (tgt0 + shift)) * 1000),
            "min_clear_mm": clear * 1000,
            "reason": "; ".join(notes) + f"; lowest gripper point {clear*1000:.0f} mm above table"}


def solve_targets() -> dict:
    """Plan every waypoint (IK + table checks, FK only -- nothing moves)."""
    if STATE["targets"] is None:
        raise RuntimeError("no valid targets - run a script first")
    if STATE["chain"] is None:
        raise RuntimeError("no URDF loaded")
    q = STATE["bridge"].joints()
    if q is None:
        raise RuntimeError("no joint states - is the arm launch up?")
    q = np.asarray(q, float)
    STATE["plan_q0"] = q.copy()
    table = _table_z()
    width = None
    try:
        g = STATE["bridge"].gripper_pos()
        width = None if g is None else float(np.interp(g, [-1.55, -1.00, -0.50, 0.00, 0.25, 0.50],
                                                       [0.0, 0.048, 0.090, 0.120, 0.130, 0.145]))
    except Exception:
        pass
    out, plans, failed = [], [], False
    T = STATE["targets"]
    obj = T.get("object") or {}
    obj_w = next((v for v in (T.get("object_width_m"), obj.get("width_m"), obj.get("diameter_m"))
                  if v is not None), None)
    if obj_w is None:
        ws = [float(w["gripper_width_m"]) for w in T["targets"] if w.get("gripper_width_m") is not None]
        if ws:
            obj_w = min(ws) + 0.015
            log(f"  WARNING: no object_width_m in targets -- assuming {obj_w*1000:.0f} mm "
                f"(smallest gripper width + 15 mm) for the fixed-jaw offset")
    top_z = T.get("object_top_z_base", obj.get("top_z_base"))
    ctx = {"part_constrained": bool(T.get("part_constrained")), "anchor": None, "shift": np.zeros(3), "prev": None,
           "obj_w": None if obj_w is None else float(obj_w),
           "top_z": None if top_z is None else float(top_z)}
    for i, w in enumerate(STATE["targets"]["targets"]):
        name = w.get("name", f"waypoint {i}")
        if failed:
            r = {"ok": False, "reason": "not planned (an earlier waypoint failed)"}
        else:
            ctx0, wprev = _ctx_copy(ctx), width
            r = _plan_waypoint(q, w, table, width, ctx)
            r.update({"w": w, "ctx0": ctx0, "width_prev": wprev})
        rec = {"index": i, "name": name,
               "position_base": list(map(float, w["position_base"])),
               "approach_base": w.get("approach_base"),
               "gripper_width_m": w.get("gripper_width_m"),
               "reachable": bool(r["ok"]), "reason": r["reason"],
               "planned_position_base": None,
               "q": None, "q_deg": None, "pos_err_mm": None, "dir_err_deg": None}
        if r["ok"]:
            q = r["q_end"]
            width = r["width"]
            planned_p, rotation = IK.tcp_pose(STATE["chain"], q)
            requested = np.asarray(w.get("approach_base") or [0, 0, -1], float)
            cosine = (rotation @ IK.TOOL_AXIS) @ (requested / np.linalg.norm(requested))
            rec.update({"planned_position_base": planned_p.tolist(),
                        "q": [round(float(v), 5) for v in q],
                        "q_deg": [round(float(np.degrees(v)), 1) for v in q],
                        "pos_err_mm": round(r["err_mm"], 2),
                        "dir_err_deg": round(float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))), 1),
                        "steps": len(r["moves"]), "tilt_deg": r["tilt"],
                        "min_clear_mm": round(r["min_clear_mm"], 1)})
            plans.append({"name": name, **r})
        else:
            failed = True
        log(f"  plan {name}: {'OK' if r['ok'] else 'FAIL'} - {r['reason']}")
        out.append(rec)
    n_ok = sum(1 for o in out if o["reachable"])
    STATE["solved"] = out
    STATE["plan"] = plans if n_ok == len(out) else None
    log(f"IK + plan: {n_ok}/{len(out)} waypoints OK (table at z {table:+.3f} m)")
    return {"joint_names": ros_bridge.JOINT_NAMES, "waypoints": out,
            "all_reachable": n_ok == len(out), "table_z_base": table}


# Rest pose for the Home button, in degrees, joint order as in the URDF:
# Shoulder_Rotation, Shoulder_Pitch, Elbow, Wrist_Pitch, Wrist_Roll.
# This is the arm's own settled posture as measured on 02 Dec -- tucked in,
# low, and known reachable. It is deliberately NOT all-zeros: zeros put the
# arm straight out horizontally, which is max gravity torque on the shoulder
# and swings the gripper through whatever is on the table.
# Change these five numbers to retune where Home parks the arm.
REST_DEG = [0.0, -97.0, 68.0, 58.0, 0.0]
REST_FILE = os.path.join(WORK, "rest_pose.json")


def rest_deg():
    """Rest pose in degrees -- the saved one if it exists, else the default."""
    try:
        with open(REST_FILE) as f:
            rec = json.load(f)
        v = [float(x) for x in rec["rest_deg"]]
        if not rec.get("real_angles"):          # saved before the offset fix
            off = np.degrees(STATE.get("joint_off", np.zeros(len(v))))
            v = [a + o for a, o in zip(v, off)]
        return v
    except Exception:
        return list(REST_DEG)


def rest_gripper():
    """Saved gripper angle (rad) for the rest pose, or None."""
    try:
        with open(REST_FILE) as f:
            v = json.load(f).get("gripper_rad")
        return None if v is None else float(v)
    except Exception:
        return None


def _residual(mj, want, got, min_deg=1.0) -> str:
    """'Elbow -1.4, Wrist_Pitch +3.2' for joints still off by > min_deg."""
    d = np.degrees(np.asarray(want, float) - np.asarray(got, float))
    return ", ".join(f"{j.name} {v:+.1f}" for j, v in zip(mj, d) if abs(v) > min_deg)


# --------------------------------------------------------------------- jog
GRIP_RANGE = (-1.55, 0.50)        # measured: fully closed .. fully open (rad)


def jog(joint: str, delta_deg: float) -> dict:
    b = STATE["bridge"]
    delta_deg = float(np.clip(delta_deg, -20.0, 20.0))   # no huge single steps
    if joint == "Gripper":
        cur = b.gripper_pos()
        g = STATE["jog_g"]
        if g is None or (cur is not None and abs(g - cur) > np.radians(15)):
            g = cur if cur is not None else 0.0
        want = g + np.radians(delta_deg)
        g = float(np.clip(want, *GRIP_RANGE))
        if not b.gripper(g, wait=False):
            raise RuntimeError("gripper action server not available")
        STATE["jog_g"] = g
        return {"joint": joint, "target_deg": round(float(np.degrees(g)), 1),
                "clamped": bool(abs(want - g) > 1e-9)}

    mj = IK.movable(STATE["chain"])
    names = [j.name for j in mj]
    if joint not in names:
        raise RuntimeError(f"unknown joint {joint!r}")
    i = names.index(joint)
    cur = b.joints()
    if cur is None:
        raise RuntimeError("no joint states - is the arm launch up?")
    cur = np.asarray(cur, float)
    # Step from the COMMANDED target, not the measured angle. Re-commanding a
    # joint at its sagged reading makes the shoulder ratchet down a little on
    # every click of any other joint. Re-seed only when the arm is somewhere
    # else entirely (moved by hand, by Home or by Execute).
    jq = STATE["jog_q"]
    if jq is None or np.max(np.abs(jq - cur)) > np.radians(8):
        jq = cur.copy()
    jq = jq.copy()
    want = jq[i] + np.radians(delta_deg)
    jq[i] = float(np.clip(want, mj[i].lower, mj[i].upper))
    clamped = bool(abs(want - jq[i]) > 1e-9)
    if not b.send(jq, 0.4 + abs(delta_deg) / 40.0):
        raise RuntimeError("arm_controller not subscribed - is the arm launch up?")
    STATE["jog_q"] = jq
    if clamped:
        log(f"jog {joint}: at URDF limit "
            f"[{np.degrees(mj[i].lower):.0f}, {np.degrees(mj[i].upper):.0f}] deg")
    return {"joint": joint, "target_deg": round(float(np.degrees(jq[i])), 1),
            "clamped": clamped}

# ------------------------------------------------------------------ execute
def _tip_err_mm(final, tgt):
    if final is None:
        return None
    p, _ = IK.tcp_pose(STATE["chain"], np.asarray(final, float))
    return float(np.linalg.norm(p - tgt) * 1000.0)


def _loads(b):
    f = getattr(b, "efforts", None)
    try:
        return None if f is None else f()
    except Exception:
        return None


def _ctx_copy(ctx):
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ctx.items()}


def _split_mm(final, tgt):
    p, _ = IK.tcp_pose(STATE["chain"], np.asarray(final, float))
    return float(np.hypot(*(p[:2] - tgt[:2])) * 1000), float((p[2] - tgt[2]) * 1000)


def _close_enough(final, tgt):
    """Short of the plan, but the fingertips straddle the object low enough
    to close on it (4 Dec: shoulder sag left them 12-20 mm high every time)."""
    T = STATE.get("targets") or {}
    obj = T.get("object") or {}
    top = T.get("object_top_z_base", obj.get("top_z_base"))
    if final is None or top is None or tgt[2] > top - ACCEPT_BELOW_TOP_M:
        return None
    dxy, dz = _split_mm(final, tgt)
    hi = min(ACCEPT_HIGH_MAX_MM, (top - ACCEPT_BELOW_TOP_M - tgt[2]) * 1000)
    if dxy <= ACCEPT_XY_MM and -5.0 <= dz <= hi:
        return (f"fingertips {dz:.0f} mm above plan, {dxy:.0f} mm sideways, "
                f"{(top - tgt[2]) * 1000 - dz:.0f} mm below the object top")
    return None


def _settle(b, q_goal, tgt, cmd, final, name):
    """Aim past the goal by the measured sag until the fingertips are within
    COMP_TARGET_MM. If aiming further does not help, return to the best pose
    seen. 'blocked' only with evidence: a joint asked to move that did not,
    under high servo load. Returns (final, cmd, err_mm, blocked)."""
    mj = IK.movable(STATE["chain"])
    lo = np.array([j.lower for j in mj]); hi = np.array([j.upper for j in mj])
    err = _tip_err_mm(final, tgt)
    prev_cmd = np.asarray(cmd, float).copy()
    best = (err, prev_cmd.copy())
    for _ in range(COMP_PASSES):
        if err is None or err <= COMP_TARGET_MM:
            break
        short = q_goal - np.asarray(final, float)
        short[np.abs(short) < np.radians(0.8)] = 0.0
        if not np.any(short):
            break
        c = q_goal + np.clip(prev_cmd - q_goal + short,
                             -np.radians(COMP_MAX_DEG), np.radians(COMP_MAX_DEG))
        c = np.clip(c, lo, hi)
        if np.allclose(c, prev_cmd, atol=np.radians(0.2)):
            break
        log(f"  {name}: {err:.1f} mm off -- aiming past: "
            + _residual(mj, c, q_goal, 0.5))
        before, q_before = err, np.asarray(final, float)
        prev_cmd = c
        final = b.move(c, seconds=1.2)
        err = _tip_err_mm(final, tgt)
        if err is not None and (best[0] is None or err < best[0]):
            best = (err, c.copy())
        if err is not None and err > before - 1.0:
            asked = np.degrees(np.abs(c - q_before))
            moved = np.degrees(np.abs(np.asarray(final, float) - q_before))
            ld = _loads(b)
            idx = [i for i in range(len(mj)) if asked[i] > 1.5]
            stalled = [mj[i].name for i in idx if moved[i] < 0.5 and ld is not None
                       and abs(ld[i]) >= STALL_LOAD_PCT]
            ltxt = "" if ld is None else "; load " + ", ".join(
                f"{mj[i].name} {ld[i]:+.0f}%" for i in idx)
            if best[0] is not None and err > best[0] + 1.0:
                final = b.move(best[1], seconds=0.8)
                prev_cmd = best[1].copy()
                err = _tip_err_mm(final, tgt)
            dxy, dz = _split_mm(final, tgt)
            if stalled:
                log(f"  {name}: aiming further did nothing ({before:.1f} mm); {', '.join(stalled)} "
                    f"stalled under load{ltxt} -- blocked; holding at {dxy:.0f} mm sideways, {dz:+.0f} mm up")
                b.send(np.asarray(final, float), 0.5)
                return final, prev_cmd, err, True
            log(f"  {name}: aiming further did not help ({before:.1f} mm){ltxt} -- sag/reach limit, "
                f"not an obstacle; best pose {dxy:.0f} mm sideways, {dz:+.0f} mm up")
            return final, prev_cmd, err, False
    return final, prev_cmd, err, False


# Retry variants (Mannat 4 Dec: 5 tries, as varied as possible). Each one is a
# fresh plan from the backed-off pose: rise, travel to a hover, straight down.
VARIANTS = [
    {"label": "alternative jaw angle, re-aimed by the last miss", "alt": True, "reaim": True},
    {"label": "jaw turned 90 deg, re-aimed", "jaw": 90, "reaim": True},
    {"label": "10 deg shallower tilt, re-aimed", "tilt_drop": 10, "reaim": True, "alt": True},
    {"label": "jaw -15 deg, 6 mm closer to the base, low hover, slow travel",
     "jaw": -15, "radial_mm": -6, "hover_low": True, "slow": True, "alt": True},
    {"label": "20 deg shallower tilt, jaw +15 deg, slow travel", "tilt_drop": 20, "jaw": 15,
     "slow": True, "reaim": True},
    {"label": "jaw +20 deg, 6 mm further out", "jaw": 20, "radial_mm": 6, "alt": True},
    {"label": "jaw +45 deg", "jaw": 45},
]


def _rotz(v, deg):
    c, s_ = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    v = np.asarray(v, float)
    return np.array([c * v[0] - s_ * v[1], s_ * v[0] + c * v[1], v[2]])


def _symmetric():
    T = STATE.get("targets") or {}
    obj = T.get("object") or {}
    notes = " ".join(map(str, (T.get("ml") or {}).get("notes") or []))
    return str(obj.get("pose", "")).lower() in ("cube", "upright", "round", "square") \
        or "square or round" in notes or bool(T.get("grasp_alternatives"))


def _apply_variant(w, var, q_ref, opening):
    """w with the variant applied (same object only). opening: the plan's first
    (open) width, to tell open waypoints from closed ones."""
    w2 = dict(w)
    anchor = var.get("anchor")
    p = np.array(w["position_base"], float)
    if anchor is not None and np.hypot(*(p[:2] - anchor)) > 0.03:
        return w2                                       # a different object/place
    p[:2] += var.get("dxy", np.zeros(2))
    w2["position_base"] = p.tolist()
    jaw = w.get("jaw_axis_base")
    alt = var.get("alt_rec")
    if alt is not None and alt.get("jaw_axis_base") is not None:
        jaw = alt["jaw_axis_base"]
    if var.get("jaw_deg"):
        base = jaw if jaw is not None else IK.tcp_pose(STATE["chain"], q_ref)[1][:, 0]
        jaw = _rotz(base, var["jaw_deg"]).tolist()
    if jaw is not None:
        w2["jaw_axis_base"] = list(map(float, jaw))
    g = w.get("gripper_width_m")
    if g is not None:
        is_open = opening is not None and float(g) >= opening - 1e-4
        if alt is not None:
            k = "open_width_m" if is_open else "close_width_m"
            if alt.get(k) is not None:
                g = float(alt[k])
        if is_open:
            g = min(0.142, float(g) + var.get("open_extra", 0.0))
        w2["gripper_width_m"] = float(g)
    return w2


def execute() -> dict:
    STATE["jog_q"] = None
    if STATE.get("plan") is None or STATE["solved"] is None:
        raise RuntimeError("solve IK (plan) before executing")
    b = STATE["bridge"]
    chain = STATE["chain"]
    mj = IK.movable(chain)
    lo = np.array([j.lower for j in mj]); hi = np.array([j.upper for j in mj])
    # the plan was made from the arm's pose at Solve time; refuse if it moved
    cur = b.joints()
    if cur is None:
        raise RuntimeError("no joint states - is the arm launch up?")
    if STATE.get("plan_q0") is not None and \
            np.max(np.abs(np.asarray(cur) - STATE["plan_q0"])) > np.radians(4):
        raise RuntimeError("the arm moved since Solve IK - solve again")
    done = []
    STATE["attempt_log"] = []
    bias = np.zeros(len(mj))          # sag correction carried from the last settle
    T = STATE.get("targets") or {}
    exact = bool(T.get("part_constrained"))
    alts = [a for a in (T.get("grasp_alternatives") or []) if isinstance(a, dict)]
    opening = next((p["width"] for p in STATE["plan"] if p.get("width") is not None), None)
    var, run_ctx, width_now = None, None, None
    for wp in STATE["plan"]:
        name = wp["name"]
        attempts = []
        if var is not None:
            # an earlier waypoint succeeded with a variant: re-plan this one from
            # where the arm is, with the same jaw/offset (else the lift would
            # twist the held object back)
            q_now = np.asarray(b.joints(), float)
            r = _plan_waypoint(q_now, _apply_variant(wp["w"], var, q_now, opening),
                               _table_z(), width_now, run_ctx)
            if not r["ok"]:
                log(f"  {name}: re-plan after variant failed -- {r['reason']}")
                done.append({"name": name, "ok": False, "status": "re-plan failed",
                             "attempts": [], "err_mm": None})
                break
            wp = {**wp, **r}
            log(f"  {name}: re-planned to match '{var['label']}' -- {r['reason'][:120]}")
        vi, aim_off, label = 0, np.zeros(2), "planned approach"
        for attempt in range(1, MAX_ATTEMPTS + 1):
            def _set_gripper():
                if wp.get("width") is not None:
                    rad = _width_rad(wp["width"])
                    g = b.gripper_pos()
                    if g is None or abs(g - rad) > 0.05:
                        b.gripper(rad)
                        log(f"  {name}: gripper -> {wp['width']*1000:.0f} mm ({rad:+.3f} rad)")
            moves = wp["moves"]
            final = b.joints()
            if final is None:
                status, ok, err = "no joint feedback", False, None
                attempts.append({"attempt": attempt, "status": status, "ok": False})
                break
            final = np.asarray(final, float)
            if not wp.get("close_after"):
                _set_gripper()              # open BEFORE moving (jaws clear on the way down)
            cmd = final.copy()
            status, blocked = "reached", False
            stuck_n = 0
            prev_meas_z = IK.tcp_pose(chain, final)[0][2]
            for k, mv in enumerate(moves):
                q = np.asarray(mv["q"], float)
                p = np.asarray(mv["p"], float)
                if mv["kind"] == "travel":
                    dur = max(2.5, float(np.degrees(np.max(np.abs(q - final))))
                              / (TRAVEL_DPS * (0.5 if wp.get("slow") else 1.0)))
                    log(f"  {name}: travel to hover ({dur:.1f} s)")
                    cmd = q.copy()
                    final = b.move(cmd, seconds=dur)
                    final, cmd, err, blocked = _settle(b, q, p, cmd, final, name + " hover")
                    bias = np.clip(cmd - q, -np.radians(COMP_MAX_DEG), np.radians(COMP_MAX_DEG))
                    # within tolerance is good enough for a hover even if the
                    # last re-aim made no progress (sag oscillation, not a block)
                    if err is None or err > HOVER_TOL_MM:
                        status = f"hover not reached ({'no feedback' if err is None else f'{err:.1f} mm off'})"
                        break
                    log(f"  {name}: above target, {err:.1f} mm off")
                    prev_meas_z = IK.tcp_pose(chain, final)[0][2]
                    continue
                # carry the hover's sag correction down -- but if the arm stopped
                # sagging, that extra aim would land below the plan; never command
                # a pose whose own FK is closer to the table than the plan allows
                scale = 1.0
                cmd = np.clip(q + bias, lo, hi)
                while scale > 0.05 and _clearance(cmd, wp.get("width"), _table_z()) < FLOOR_M:
                    scale *= 0.5
                    cmd = np.clip(q + bias * scale, lo, hi)
                final = b.move(cmd, seconds=STEP_S)
                if final is None:
                    status = "no joint feedback"
                    break
                meas = IK.tcp_pose(chain, np.asarray(final, float))[0]
                going_down = k > 0 and p[2] < np.asarray(moves[k - 1]["p"])[2] - 1e-4 \
                    or (k == 0 and p[2] < prev_meas_z - 1e-4)
                if going_down and (meas[2] - p[2]) * 1000 > CONTACT_MM \
                        and prev_meas_z - meas[2] < 0.003 and np.any(bias):
                    # may just be the carried sag aim holding it up: retry once
                    # on the plain plan before calling it contact
                    log(f"  {name}: not descending ({meas[2]:.3f} vs {p[2]:.3f}) -- retrying without sag bias")
                    bias = np.zeros_like(bias)
                    final = b.move(np.clip(q, lo, hi), seconds=STEP_S + 0.6)
                    meas = IK.tcp_pose(chain, np.asarray(final, float))[0]
                if going_down and (meas[2] - p[2]) * 1000 > CONTACT_MM \
                        and prev_meas_z - meas[2] < 0.003:
                    stuck_n += 1
                else:
                    stuck_n = 0
                if stuck_n and stuck_n < CONTACT_CONFIRM and k < len(moves) - 1:
                    # one slow step is sag lag as often as contact: confirm it
                    log(f"  {name}: slow descent ({(meas[2]-p[2])*1000:.0f} mm above plan) -- one more step to confirm")
                    prev_meas_z = meas[2]
                    continue
                if stuck_n:
                    ld = _loads(b)
                    log(f"  {name}: CONTACT -- fingertips stuck at z {meas[2]:.3f} "
                        f"(commanded {p[2]:.3f})"
                        + ("" if ld is None else " load " + ", ".join(
                            f"{j.name} {v:+.0f}%" for j, v in zip(mj, ld)))
                        + "; holding position")
                    b.send(np.asarray(final, float), 0.5)
                    status, blocked = "stopped on contact", True
                    break
                if meas[2] < p[2] - 0.003:
                    # carried sag correction now overshoots (less load going
                    # down): back it off so the next steps don't dive below plan
                    bias *= 0.5
                    log(f"  {name}: {(p[2]-meas[2])*1000:.0f} mm below plan -- halving sag bias")
                prev_meas_z = meas[2]
            tgt = np.asarray(moves[-1]["p"], float) if moves else \
                IK.tcp_pose(chain, np.asarray(wp["q_end"], float))[0]
            err = _tip_err_mm(final, tgt)
            if status == "reached" and moves:
                final, cmd, err, blocked = _settle(b, np.asarray(wp["q_end"], float), tgt,
                                                   cmd, final, name)
                if blocked and (err is None or err > REACH_TOL_MM):
                    status = "blocked"
                elif err is None or err > REACH_TOL_MM:
                    status = "not reached"
            accepted = None
            grasp = name == "grasp"
            if not exact and grasp and status in ("blocked", "not reached", "stopped on contact"):
                accepted = _close_enough(final, tgt)
                if accepted:
                    log(f"  {name}: {status} but {accepted} -- good enough to close")
                    status = "reached"
            if status == "reached" and wp.get("close_after"):
                final = b.joints()
                err = _tip_err_mm(final, tgt)
                if exact:
                    w = wp["w"]
                    if not _matches_contact_pose(final, np.asarray(w["position_base"]),
                                                 np.asarray(w["approach_base"]), np.asarray(w["jaw_axis_base"]),
                                                 T["object_width_m"]):
                        status = "verified part pose not reached"
                else:
                    requested = wp["requested_tcp"]
                    close_err = _tip_err_mm(final, requested)
                    if close_err is None or (close_err > REACH_TOL_MM
                                             and not _close_enough(final, requested)):
                        status = "close pose not reached"
            ok = status == "reached"
            if ok and wp.get("close_after"):
                _set_gripper()              # close only AFTER the arm is in place
            resid = _residual(mj, wp["q_end"], final) if final is not None else ""
            sp = _split_mm(final, tgt) if final is not None else None
            log(f"  {name}: {status.upper() if not ok else 'reached'}"
                + (f" - {err:.1f} mm off" if err is not None else "")
                + (f" ({sp[0]:.0f} mm sideways, {sp[1]:+.0f} mm up)" if sp and err and err > 3 else "")
                + (f"  ({resid})" if resid and not ok else ""))
            attempts.append({"attempt": attempt, "status": status, "ok": ok, "variant": label,
                             "accepted_as": accepted,
                             "err_mm": None if err is None else round(err, 1),
                             "sideways_mm": None if sp is None else round(sp[0], 1),
                             "up_mm": None if sp is None else round(sp[1], 1)})
            descends = any(m["kind"] == "travel" for m in wp["moves"]) or (
                wp["moves"] and np.asarray(wp["moves"][-1]["p"])[2] <
                IK.tcp_pose(chain, np.asarray(wp["moves"][0]["q"], float))[0][2] - 0.005)
            if ok or exact or final is None or status == "no joint feedback"                     or attempt == MAX_ATTEMPTS or not descends:
                break
            # back off straight up to the hover height (or 3 cm), then retry the
            # same approach: hover -> straight down (Mannat 4 Dec: don't give up
            # after one contact/miss)
            trav = [m for m in wp["moves"] if m["kind"] == "travel"]
            p_now, R_now = IK.tcp_pose(chain, np.asarray(final, float))
            z_up = float(np.asarray(trav[0]["p"])[2]) if trav else p_now[2] + 0.03
            if z_up > p_now[2] + 0.005:
                steps, e2 = _line(np.asarray(final, float), p_now,
                                  np.array([p_now[0], p_now[1], z_up]), R_now @ IK.TOOL_AXIS,
                                  R_now[:, 0], wp.get("width") or 0.0, _table_z(), FLOOR_M)
                for qq, _ in steps:
                    final = b.move(qq, seconds=STEP_S)
                log(f"  {name}: backed off {len(steps)} cm up" + (f" ({e2.split(':')[0]})" if e2 else ""))
            bias = np.zeros(len(mj))
            # next try: a different approach, not a replay (Mannat 4 Dec)
            if "w" not in wp:
                log(f"  {name}: RETRY {attempt + 1}/{MAX_ATTEMPTS} after '{status}' (same approach)")
                continue
            e = p_now[:2] - tgt[:2]
            n_e = np.linalg.norm(e)
            if n_e > 0.003:                 # correct for the systematic miss (sideways only)
                aim_off = aim_off - 0.8 * e
                if np.linalg.norm(aim_off) > 0.012:
                    aim_off *= 0.012 / np.linalg.norm(aim_off)
            q_b = np.asarray(final, float)
            picked = None
            while vi < len(VARIANTS) and picked is None:
                v = VARIANTS[vi]; vi += 1
                o = np.array(wp["w"]["position_base"], float)
                radial = o[:2] / (np.linalg.norm(o[:2]) + 1e-9)
                var2 = {"label": v["label"], "anchor": o[:2].copy(),
                        "dxy": (aim_off if v.get("reaim") else np.zeros(2))
                        + radial * v.get("radial_mm", 0) / 1000.0,
                        "jaw_deg": v.get("jaw", 0), "open_extra": RETRY_OPEN_EXTRA_M}
                if v.get("jaw") == 90 and not _symmetric():
                    var2["jaw_deg"], var2["label"] = 15, v["label"].replace("90", "15")
                if v.get("alt"):
                    a_i = sum(1 for u in VARIANTS[:vi - 1] if u.get("alt"))
                    if a_i < len(alts):
                        var2["alt_rec"] = alts[a_i]
                        var2["label"] += f" (alternative {a_i + 1}: {alts[a_i].get('rotation_deg', '?')} deg)"
                    elif not v.get("jaw"):
                        var2["jaw_deg"] = -20
                w2 = _apply_variant(wp["w"], var2, q_b, opening)
                w2["_full"] = True
                cap = IK.down_deg(np.asarray(w2.get("approach_base") or [0, 0, -1], float))
                cap = min(cap, wp.get("tilt", cap)) - v.get("tilt_drop", 0)
                if v.get("tilt_drop"):
                    w2["approach_base"] = _tilt_dir(max(cap, TILTS_DEG[-1]), o[:2]).tolist()
                if v.get("hover_low"):
                    w2["_hover"] = sorted(HOVER_OPTIONS_M)
                ctx2 = _ctx_copy(wp["ctx0"])
                if ctx2.get("obj_w"):
                    ow = (var2.get("alt_rec") or {}).get("object_width_m")
                    ctx2["obj_w"] = float(ow or ctx2["obj_w"]) + RETRY_FIXED_GAP_M
                r = _plan_waypoint(q_b, w2, _table_z(), wp.get("width_prev"), ctx2)
                if not r["ok"]:
                    log(f"  {name}: variant '{var2['label']}' not possible -- {r['reason'][:140]}")
                    continue
                picked = (var2, r, ctx2, bool(v.get("slow")))
            if picked is None:
                log(f"  {name}: no other approach plans; RETRY {attempt + 1}/{MAX_ATTEMPTS} repeats the last one")
                continue
            var2, r, ctx2, slow = picked
            wp = {**wp, **r, "slow": slow}
            var, run_ctx, label = var2, ctx2, var2["label"]
            log(f"  {name}: RETRY {attempt + 1}/{MAX_ATTEMPTS} after '{status}' -- {label}: {r['reason'][:160]}")
        STATE.setdefault("attempt_log", []).append({"name": name, "attempts": attempts})
        width_now = wp.get("width", width_now)
        done.append({"name": name, "ok": ok, "status": status, "attempts": attempts,
                     "err_mm": None if err is None else round(err, 1)})
        if not ok:
            break
    STATE["plan"] = None              # the arm moved; plan again before re-running
    return {"waypoints": done, "complete": len(done) == len(STATE["solved"])
            and all(d["ok"] for d in done)}


def _home_path(cur, q_rest, width, table):
    """Joint-space legs from cur to rest that keep the gripper off the table.
    Direct if that is clear; else one joint at a time, in the order that keeps
    the most clearance (4 Dec: the direct path from a low, reached-out pose
    swept the jaw through the table). Returns (legs, min_clear) or (None, c)."""
    c0 = _clearance(cur, width, table)
    thr = min(0.005, c0 - 0.003)          # a low start may not dip any lower
    c = _travel_ok(cur, q_rest, width, table)
    if c >= thr:
        return [q_rest], c
    best = (None, c)
    for order in itertools.permutations(range(len(cur))):
        q, legs, worst = np.asarray(cur, float).copy(), [], 1.0
        for i in order:
            if abs(q[i] - q_rest[i]) < np.radians(0.5):
                continue
            nq = q.copy(); nq[i] = q_rest[i]
            ci = _travel_ok(q, nq, width, table)
            worst = min(worst, ci)
            if ci < min(0.005, _clearance(q, width, table) - 0.003):
                worst = -1.0
                break
            legs.append(nq); q = nq
        if worst >= 0 and (best[0] is None or worst > best[1]):
            best = (legs, worst)
    return best


def go_home() -> dict:
    """Up first, then over to the rest pose (same rule as picking)."""
    b = STATE["bridge"]
    chain = STATE["chain"]
    n = len(IK.movable(chain))
    q_rest = np.radians(np.array(rest_deg()[:n], float))
    cur = b.joints()
    if cur is None:
        return {"ok": False, "error": "no joint feedback"}
    cur = np.asarray(cur, float)
    table = _table_z()
    g = b.gripper_pos()
    width = 0.0 if g is None else float(np.interp(g, [-1.55, -1.00, -0.50, 0.00, 0.25, 0.50],
                                                 [0.0, 0.048, 0.090, 0.120, 0.130, 0.145]))
    p, R = IK.tcp_pose(chain, cur)
    z_safe = table + SAFE_Z_ABOVE_TABLE
    STATE["jog_q"] = STATE["jog_g"] = None
    if p[2] < z_safe - 0.005 and np.max(np.abs(cur - q_rest)) > np.radians(3):
        # a start already at/near the table may not get lower, but must be
        # allowed to rise (4 Dec: step 1 refused at "-1 mm above the table")
        fl = min(0.0, _clearance(cur, width, table) - 0.003)
        steps, err = _line(cur, p, np.array([p[0], p[1], z_safe]), R @ IK.TOOL_AXIS,
                           None, width, table, fl)
        if steps:
            log(f"homing: rising {len(steps)} cm straight up first")
            for q, _ in steps:
                cur = np.asarray(b.move(q, seconds=STEP_S), float)
        if err:
            log(f"homing: rise stopped early ({err})")
    legs, c = _home_path(cur, q_rest, width, table)
    if legs is None:
        log(f"homing REFUSED: every path to rest would put the gripper "
            f"{abs(c)*1000:.0f} mm into the table -- jog Shoulder_Pitch towards -90 first")
        return {"ok": False, "error": "path to rest pose hits the table"}
    rd = np.degrees(q_rest)
    log(f"homing to rest pose {[round(float(v), 1) for v in rd]} "
        f"({'direct' if len(legs) == 1 else f'{len(legs)} single-joint moves'}, "
        f"path min {c*1000:.0f} mm above table)")
    final = cur
    for q in legs:
        dur = max(2.5 if len(legs) > 1 else 5.0,
                  float(np.degrees(np.max(np.abs(q - np.asarray(final, float))))) / TRAVEL_DPS)
        final = b.move(q, dur)
        if final is None:
            break
    gr = rest_gripper()
    if gr is not None:
        b.gripper(gr, wait=False)
    if final is None:
        return {"ok": False, "error": "no joint feedback"}
    final = np.asarray(final, float)
    d = float(np.degrees(np.max(np.abs(final - q_rest))))
    resid = _residual(IK.movable(chain), q_rest, final)
    log(f"  at rest, worst joint {d:.1f} deg off" + (f"  ({resid})" if resid else ""))
    return {"ok": d < 6.0, "joint_err_deg": round(d, 1),
            "q_deg": [round(float(v), 1) for v in np.degrees(final)]}



# -------------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, body: bytes, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        p = urlparse(self.path).path
        try:
            if p in ("/", "/index.html"):
                with open(os.path.join(HERE, "static", "index.html"), "rb") as f:
                    return self._send(200, f.read(), "text/html; charset=utf-8")
            if p == "/stream.mjpg":
                return self._stream()
            if p == "/api/status":
                st = STATE["bridge"].status()
                st.update({
                    "urdf": STATE["urdf"],
                    "calibrated": STATE["T_base_cam"] is not None,
                    "has_targets": STATE["targets"] is not None,
                    "has_solution": STATE["solved"] is not None,
                    "busy": STATE["busy"],
                    "tool_axis": STATE["tool_axis"],
                    "run_id": RUNLOG.current_run_id() if RUNLOG else None,
                    "boot_id": BOOT_ID,
                })
                return self._json(st)
            if p == "/api/ml_result":
                # what the ML pipeline did with the last instruction (written by
                # scripts/ml_semantic_grasp.py next to targets.json)
                artifact_dir = STATE.get("artifact_dir")
                requested_id = parse_qs(urlparse(self.path).query).get("run_id", [None])[0]
                if not artifact_dir or os.path.basename(artifact_dir) != requested_id:
                    return self._json({"error": "this capture is no longer current"}, 409)
                fp = os.path.join(artifact_dir, "ml_result.json") if artifact_dir else None
                if not fp or not os.path.exists(fp):
                    return self._json({"error": "no ML result yet"}, 404)
                return self._json({"ml": json.load(open(fp)),
                                   "targets": STATE["targets"]})
            if p == "/api/log":
                return self._json({"lines": STATE["log"][-200:]})
            if p == "/api/scripts":
                os.makedirs(SCRIPTS, exist_ok=True)
                return self._json({"scripts": sorted(
                    f for f in os.listdir(SCRIPTS) if f.endswith(".py"))})
            if p == "/api/script":
                name = urlparse(self.path).query.split("name=")[-1]
                fp = os.path.join(SCRIPTS, os.path.basename(name))
                if not fp or not os.path.exists(fp):
                    return self._json({"error": "not found"}, 404)
                return self._json({"name": os.path.basename(name),
                                   "text": open(fp).read()})
            return self._json({"error": "not found"}, 404)
        except Exception as e:
            traceback.print_exc()
            return self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def do_POST(self):
        p = urlparse(self.path).path
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}") if n else {}
        stateful = p in {"/api/capture", "/api/run", "/api/solve", "/api/execute",
                         "/api/jog", "/api/home", "/api/set_rest", "/api/save_script", "/api/mark"}
        if stateful and not OPERATION.acquire(blocking=False):
            return self._json({"error": "another operation is running"}, 409)
        try:
            if stateful:
                STATE["busy"] = True
            if p in ("/api/capture", "/api/run"):
                STATE.update(run_id=None, artifact_dir=None, plan_id=None, targets=None, solved=None,
                             plan=None, plan_q0=None)
            if p in ("/api/solve", "/api/execute", "/api/mark"):
                if STATE["run_id"] is None or body.get("run_id") != STATE["run_id"]:
                    return self._json({"error": "capture and run again: this run is no longer current"}, 409)
            if p in ("/api/jog", "/api/home"):
                STATE.update(plan_id=None, plan=None, solved=None, plan_q0=None)
            if p == "/api/capture":
                return self._json(capture_scene())
            if p == "/api/run":
                run_id = uuid4().hex
                artifact_dir = os.path.join(WORK, "runs", run_id)
                scene = os.path.join(artifact_dir, "scene")
                targets_path = os.path.join(artifact_dir, "targets.json")
                ml_path = os.path.join(artifact_dir, "ml_result.json")
                capture_scene(scene)
                _runlog("start", os.path.basename(body.get("script", "")),
                        body.get("instruction"), scene)
                try:
                    r = run_script(body.get("script", ""), instruction=body.get("instruction"),
                                   scene=scene, targets_path=targets_path)
                except Exception as e:
                    _runlog("script_done", {"error": f"{type(e).__name__}: {e}"}, targets_path, None)
                    raise
                _runlog("script_done", r, targets_path, ml_path)
                STATE["artifact_dir"] = artifact_dir
                r["artifact_id"] = run_id
                STATE["run_id"] = run_id if r.get("valid") else None
                r["run_id"] = STATE["run_id"]
                r["log_id"] = RUNLOG.current_run_id() if RUNLOG else None
                return self._json(r)
            if p == "/api/transcribe":
                # browser recording -> the ML repo's Gemini transcription (ML worker)
                import urllib.request
                req = urllib.request.Request(
                    ML_WORKER + "transcribe", json.dumps(body).encode(),
                    {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    r = json.load(resp)
                for line in r.get("log", []):
                    log(line)
                return self._json(r, 200 if r.get("ok") else 502)
            if p == "/api/solve":
                STATE.update(plan_id=None, plan=None, solved=None, plan_q0=None)
                try:
                    r = solve_targets()
                except Exception as e:
                    _runlog("plan_done", None, f"{type(e).__name__}: {e}")
                    raise
                _runlog("plan_done", r)
                STATE["plan_id"] = uuid4().hex if r["all_reachable"] else None
                r["plan_id"] = STATE["plan_id"]
                return self._json(r)
            if p == "/api/execute":
                if STATE["plan_id"] is None or body.get("plan_id") != STATE["plan_id"]:
                    return self._json({"error": "solve again: this plan is no longer current"}, 409)
                STATE["plan_id"] = None
                try:
                    r = execute()
                except Exception as e:
                    _runlog("execute_done", None, f"{type(e).__name__}: {e}")
                    raise
                _runlog("execute_done", r)
                return self._json(r)
            if p == "/api/mark":
                if RUNLOG is None:
                    return self._json({"error": "run logger unavailable"}, 503)
                err = RUNLOG.mark(str(body.get("outcome", "")), str(body.get("note", "")))
                if err:
                    return self._json({"error": err}, 400)
                log(f"run {RUNLOG.current_run_id()} marked: grasp {body.get('outcome')}"
                    + (f" ({body.get('note')})" if body.get("note") else ""))
                return self._json({"run_id": RUNLOG.current_run_id(), "outcome": body.get("outcome")})
            if p == "/api/save_script":
                os.makedirs(SCRIPTS, exist_ok=True)
                fp = os.path.join(SCRIPTS, os.path.basename(body["name"]))
                # a stale browser tab must not strip the camera drift guard (04 Dec)
                if os.path.basename(fp) == "ml_semantic_grasp.py" and "check_camera(" not in body["text"]:
                    log("refused to save ml_semantic_grasp.py: the text has no camera drift guard "
                        "(press Ctrl+F5 to reload the page)")
                    return self._json({"error": "refused: ml_semantic_grasp.py must keep the camera "
                                                "drift guard; reload the page (Ctrl+F5)"}, 400)
                open(fp, "w").write(body["text"])
                log(f"saved {os.path.basename(fp)}")
                return self._json({"saved": os.path.basename(fp)})
            if p == "/api/home":
                r = go_home()
                return self._json(r, 200 if r.get("ok") else 503)
            if p == "/api/jog":
                return self._json(jog(str(body.get("joint", "")),
                                      float(body.get("delta_deg", 0.0))))
            if p == "/api/set_rest":
                cur = STATE["bridge"].joints()
                if cur is None:
                    return self._json({"error": "no joint states"}, 503)
                rd = [round(float(v), 2) for v in np.degrees(np.asarray(cur))]
                os.makedirs(WORK, exist_ok=True)
                g = STATE["bridge"].gripper_pos()
                rec = {"rest_deg": rd, "real_angles": True,
                       "gripper_rad": None if g is None else round(float(g), 4)}
                with open(REST_FILE, "w") as f:
                    json.dump(rec, f, indent=1)
                log(f"rest pose set from current arm position: {rd}"
                    + ("" if g is None else f", gripper {g:+.3f} rad"))
                return self._json(rec)
            if p == "/api/tool_axis":
                # The grasp IK always uses the real finger axis (Fixed_Gripper
                # -Y, IK.TOOL_AXIS); the selector is kept only for display.
                log(f"tool axis selector ignored ({[float(v) for v in body['axis']]}): "
                    f"grasp IK always uses the fingers, Fixed_Gripper -Y")
                return self._json({"tool_axis": STATE["tool_axis"]})
            return self._json({"error": "not found"}, 404)
        except Exception as e:
            traceback.print_exc()
            log(f"ERROR {type(e).__name__}: {e}")
            return self._json({"error": f"{type(e).__name__}: {e}"}, 400)
        finally:
            if stateful:
                STATE["busy"] = False
                OPERATION.release()

    def _stream(self):
        try:
            import cv2
        except ImportError:
            return self._json({"error": "cv2 required for the video stream"}, 500)
        # HTTP/1.1 is keep-alive by default. A multipart stream has no
        # Content-Length, so without an explicit close the browser waits
        # forever for a length that never arrives and paints nothing.
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type",
                         "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        import numpy as np
        blank = None
        try:
            while True:
                try:
                    img = STATE["bridge"].frame()
                except Exception:
                    img = None
                if img is None:
                    if blank is None:
                        blank = np.zeros((360, 640, 3), np.uint8)
                        cv2.putText(blank, "waiting for camera frames",
                                    (120, 185), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.8, (90, 90, 90), 2)
                    img = blank
                img = np.ascontiguousarray(img)
                ok, jpg = cv2.imencode(".jpg", img,
                                       [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if not ok:
                    time.sleep(0.2)
                    continue
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                 b"Content-Length: " + str(len(jpg)).encode()
                                 + b"\r\n\r\n" + jpg.tobytes() + b"\r\n")
                self.wfile.flush()
                time.sleep(0.07)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--urdf", default=DEFAULT_URDF)
    ap.add_argument("--no-ros", action="store_true")
    a = ap.parse_args()

    os.makedirs(WORK, exist_ok=True)
    os.makedirs(SCRIPTS, exist_ok=True)
    STATE["bridge"] = (ros_bridge.DummyBridge() if a.no_ros
                       else ros_bridge.connect())
    log(f"bridge: {STATE['bridge'].kind}")
    try:
        load_chain(a.urdf)
    except Exception as e:
        log(f"URDF NOT loaded ({e}) - IK disabled until --urdf is correct")
    load_calibration()
    load_joint_offsets()

    srv = ThreadingHTTPServer(("0.0.0.0", a.port), Handler)
    print(f"\n  LangGrasp interface -> http://localhost:{a.port}\n")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down")
    finally:
        STATE["bridge"].shutdown()


if __name__ == "__main__":
    main()
