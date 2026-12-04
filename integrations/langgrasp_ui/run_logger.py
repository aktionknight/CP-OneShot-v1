"""Per-run logging for the LangGrasp interface (server.py), standard library only.

Every Capture & Run starts a run. The run keeps a folder of its own and one
entry in a JSON index, both updated at each stage, so a run that fails half
way still leaves a complete record of how far it got:

    <LOG_ROOT>/index.json                       one summary entry per run
    <LOG_ROOT>/runs/<run_id>/record.json        everything known about the run
    <LOG_ROOT>/runs/<run_id>/server_log.txt     every server log line of the run
    <LOG_ROOT>/runs/<run_id>/script_stdout.txt / script_stderr.txt
    <LOG_ROOT>/runs/<run_id>/rgb.png, depth.npy, meta.json     the captured scene
    <LOG_ROOT>/runs/<run_id>/targets.json, ml_result.json      what the script wrote

Stages: script -> plan (Solve IK) -> execute -> mark (a person's verdict on
the grasp). LOG_ROOT defaults to the ML repo's logs/ folder on E:.
Nothing in here may stop the robot server: every public call catches its own
errors and reports them through the server's log.
"""
import datetime
import hashlib
import json
import os
import re
import shutil
import threading
import uuid

LOG_ROOT = os.environ.get("LANGGRASP_LOG_DIR", "/mnt/e/code/Github/CP-OneShot-v1/logs")
HANDEYE = os.path.expanduser("~/.ros/so_arm_handeye.json")
SCENE_FILES = ("rgb.png", "depth.npy", "meta.json")
SCHEMA = "langgrasp-run/1"

_lock = threading.Lock()
_current = {"record": None, "dir": None}


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _read_json(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _write_json(path, obj):
    tmp = f"{path}.tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=str)
    os.replace(tmp, path)


def _mean(values):
    values = [v for v in values if isinstance(v, (int, float))]
    return round(sum(values) / len(values), 2) if values else None


def calibration_info(path=None):
    """Which hand-eye calibration a run used (hash, so changes are visible)."""
    path = path or HANDEYE
    try:
        raw = open(path, "rb").read()
    except OSError:
        return {"file": path, "present": False}
    data = json.loads(raw)
    stat = os.stat(path)
    return {"file": path, "present": True, "sha256_12": hashlib.sha256(raw).hexdigest()[:12],
            "modified_utc": datetime.datetime.fromtimestamp(stat.st_mtime, datetime.timezone.utc)
            .isoformat(timespec="seconds"),
            "method": data.get("method"), "n_samples": data.get("n_samples"),
            "heldout_marker_mm_median": data.get("heldout_marker_mm_median"),
            "joint_offsets_deg": data.get("joint_offsets_deg")}


def parse_drift(stdout):
    """The camera drift guard's verdict, as printed by ml_semantic_grasp.py."""
    lines = [l.split("[camera] ", 1)[1] for l in stdout.splitlines() if "[camera] " in l]
    if not lines:
        return {"checked": False}
    text = "\n".join(lines)
    shift = re.search(r'"max_shift_px":\s*([-\d.eE]+)', text)
    rot = re.search(r'"rotation_deg":\s*([-\d.eE]+)', text)
    moved = "CAMERA MOVED" in text or "camera moved" in stdout
    return {"checked": moved or any(line.startswith("OK:") for line in lines),
            "camera_moved": moved,
            "max_shift_px": float(shift.group(1)) if shift else None,
            "rotation_deg": float(rot.group(1)) if rot else None,
            "verdict": next((l for l in lines if not l.strip().startswith(("{", "}", '"', "[", "]"))),
                            None)}


# ----------------------------------------------------------------- summary
def summarize(rec):
    """Flat, report-friendly view of one run (the index entry)."""
    ml = rec.get("ml_result") or {}
    tg = rec.get("targets") or {}
    task = ml.get("task") or {}
    det = ml.get("detection") or {}
    obj = tg.get("object") or {}
    wps = tg.get("targets") or []
    grasp = wps[0] if wps else {}
    close = next((w for w in wps if w.get("name") == "close"), {})
    plan = rec.get("plan") or {}
    exe = rec.get("execute") or {}
    script = rec.get("script") or {}
    plan_wps = plan.get("waypoints") or []
    exe_wps = exe.get("waypoints") or []
    decision = ml.get("decision") or {}
    return {
        "run_id": rec["run_id"], "started_utc": rec["started_utc"], "script": rec.get("script_name"),
        "status": rec.get("status"), "failure_reason": rec.get("failure_reason"),
        "grasp_outcome": (rec.get("mark") or {}).get("outcome"),
        "grasp_note": (rec.get("mark") or {}).get("note"),
        "prompt": rec.get("instruction"),
        "parse": {k: task.get(k) for k in ("target_object", "action", "target_part",
                                            "avoid_part", "constraints")} if task else None,
        "ml_decision": {"accepted": decision.get("accepted"), "reason": decision.get("reason"),
                        "confidence": decision.get("confidence"),
                        "n_candidates_raw": decision.get("n_candidates_raw"),
                        "n_candidates_feasible": decision.get("n_candidates_feasible")}
        if decision else None,
        "detection": {"label": det.get("label"), "score": det.get("score"), "box_px": det.get("box")}
        if det else None,
        "object": {"centre_base_m": obj.get("centre_base"), "width_mm":
                   None if tg.get("object_width_m") is None else round(tg["object_width_m"] * 1000, 1),
                   "top_z_m": obj.get("top_z_base"), "table_z_m": tg.get("table_z_base"),
                   "centre_from": obj.get("centre_from"), "detected_by": obj.get("detected_by")}
        if tg else None,
        "grasp": {"tip_base_m": grasp.get("position_base"), "approach": grasp.get("approach_base"),
                  "jaw_axis": grasp.get("jaw_axis_base"),
                  "open_mm": None if grasp.get("gripper_width_m") is None
                  else round(grasp["gripper_width_m"] * 1000, 1),
                  "close_mm": None if close.get("gripper_width_m") is None
                  else round(close["gripper_width_m"] * 1000, 1),
                  "notes": (tg.get("ml") or {}).get("notes")} if grasp else None,
        "drift_guard": rec.get("drift"),
        "plan": {"all_reachable": plan.get("all_reachable"), "table_z_m": plan.get("table_z_base"),
                 "waypoints": [{k: w.get(k) for k in ("name", "reachable", "pos_err_mm",
                                                      "min_clear_mm", "tilt_deg", "q_deg", "reason")}
                               for w in plan_wps]} if plan else None,
        "execution": {"complete": exe.get("complete"), "error": exe.get("error"),
                      "waypoints": [dict({k: w.get(k) for k in ("name", "ok", "status", "err_mm")},
                                         attempts=len(w.get("attempts") or []) or None)
                                    for w in exe_wps]} if exe else None,
        "accuracy": {
            "plan_mean_err_mm": _mean([w.get("pos_err_mm") for w in plan_wps]),
            "plan_min_table_clearance_mm": min([w["min_clear_mm"] for w in plan_wps
                                                if isinstance(w.get("min_clear_mm"), (int, float))],
                                               default=None),
            "exec_mean_err_mm": _mean([w.get("err_mm") for w in exe_wps]),
            "exec_max_err_mm": max([w["err_mm"] for w in exe_wps
                                    if isinstance(w.get("err_mm"), (int, float))], default=None),
            "exec_waypoints_reached": f"{sum(1 for w in exe_wps if w.get('ok'))}/{len(exe_wps)}"
            if exe_wps else None},
        "timings": {"script_s": script.get("seconds"), "ml_ms": decision.get("timings_ms")},
        "calibration": {k: (rec.get("calibration") or {}).get(k)
                        for k in ("sha256_12", "modified_utc", "heldout_marker_mm_median")},
        "files": {"dir": os.path.relpath(rec["_dir"], LOG_ROOT),
                  **{name: name for name in rec.get("files", [])}},
    }


def _status(rec):
    """Furthest stage reached, and the reason a run stopped there."""
    script, plan, exe, mark = rec.get("script"), rec.get("plan"), rec.get("execute"), rec.get("mark")
    if mark:
        return f"grasp_{mark['outcome']}", mark.get("note") or rec.get("failure_reason")
    if script and not (script.get("returncode") == 0 and script.get("valid")) and (exe or plan):
        # this run wrote no targets, so a plan or execution came from an earlier run
        return "stale_plan", "planned or executed an earlier run's targets; this run wrote none"
    if exe:
        if exe.get("error"):
            return "execute_error", exe["error"]
        if exe.get("complete"):
            return "executed", None
        bad = next((w for w in exe.get("waypoints", []) if not w.get("ok")), {})
        return "execute_incomplete", f"{bad.get('name')}: {bad.get('status')}"
    if plan:
        if plan.get("error"):
            return "plan_error", plan["error"]
        if plan.get("all_reachable"):
            return "planned", None
        bad = next((w for w in plan.get("waypoints", []) if not w.get("reachable")), {})
        return "plan_failed", f"{bad.get('name')}: {bad.get('reason')}"
    if script:
        if script.get("returncode") == 0 and script.get("valid"):
            return "targets_written", None
        err = (script.get("stderr") or script.get("error") or "").strip().splitlines()
        no_targets = [l for l in (script.get("stdout") or "").splitlines() if "no targets" in l]
        reason = (no_targets[-1].strip() if no_targets else (err[-1] if err else
                  script.get("validation")))
        # no detection -> the run is not attempted (Mannat, 04 Dec)
        return ("nothing_detected" if reason and "nothing detected" in reason else "no_targets"), reason
    return "started", None


def _save(rec):
    rec["status"], rec["failure_reason"] = _status(rec)
    rec["updated_utc"] = _now()
    _write_json(os.path.join(rec["_dir"], "record.json"), rec)
    index_path = os.path.join(LOG_ROOT, "index.json")
    index = _read_json(index_path) or {"schema": SCHEMA, "runs": []}
    entry = summarize(rec)
    index["runs"] = [r for r in index["runs"] if r.get("run_id") != rec["run_id"]] + [entry]
    index["updated_utc"] = rec["updated_utc"]
    _write_json(index_path, index)


def _guard(fn):
    def wrapped(*args, **kwargs):
        try:
            with _lock:
                return fn(*args, **kwargs)
        except Exception as exc:          # logging must never stop the robot server
            return f"run log error: {type(exc).__name__}: {exc}"
    return wrapped


# ------------------------------------------------------------- server hooks
@_guard
def start(script_name, instruction, scene_dir):
    stamp = datetime.datetime.now(datetime.timezone.utc)
    run_id = stamp.strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:4]
    run_dir = os.path.join(LOG_ROOT, "runs", run_id)
    os.makedirs(run_dir)
    files = []
    for name in SCENE_FILES:
        src = os.path.join(scene_dir, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(run_dir, name))
            files.append(name)
    rec = {"schema": SCHEMA, "run_id": run_id, "started_utc": stamp.isoformat(timespec="seconds"),
           "script_name": script_name, "instruction": instruction or None,
           "scene_meta": _read_json(os.path.join(scene_dir, "meta.json")),
           "calibration": calibration_info(), "files": files, "_dir": run_dir}
    _current["record"], _current["dir"] = rec, run_dir
    _save(rec)
    return None


@_guard
def line(text):
    if _current["dir"]:
        with open(os.path.join(_current["dir"], "server_log.txt"), "a") as fh:
            fh.write(text + "\n")


@_guard
def script_done(result, targets_path, ml_result_path):
    rec = _current["record"]
    if rec is None:
        return None
    rec["script"] = {k: result.get(k) for k in ("returncode", "seconds", "valid", "validation",
                                                "error", "stdout", "stderr")}
    for name, text in (("script_stdout.txt", result.get("stdout")),
                       ("script_stderr.txt", result.get("stderr"))):
        if text:
            open(os.path.join(rec["_dir"], name), "w").write(text)
            rec["files"].append(name)
    rec["drift"] = parse_drift(result.get("stdout") or "")
    targets = result.get("targets")
    if targets is not None:
        rec["targets"] = targets
        _write_json(os.path.join(rec["_dir"], "targets.json"), targets)
        rec["files"].append("targets.json")
    ml = _read_json(ml_result_path) if ml_result_path else None
    if ml is not None and (ml.get("instruction") or "").strip() == (rec.get("instruction") or "").strip():
        rec["ml_result"] = ml       # only this run's result, never a stale one
        shutil.copy2(ml_result_path, os.path.join(rec["_dir"], "ml_result.json"))
        rec["files"].append("ml_result.json")
    _save(rec)
    return None


@_guard
def plan_done(result=None, error=None):
    rec = _current["record"]
    if rec is None:
        return None
    rec["plan"] = dict(result or {}, error=error, planned_utc=_now())
    rec.pop("execute", None)          # a new plan supersedes an earlier execution record
    _save(rec)
    return None


@_guard
def execute_done(result=None, error=None):
    rec = _current["record"]
    if rec is None:
        return None
    rec.setdefault("executions", []).append(dict(result or {}, error=error, executed_utc=_now()))
    rec["execute"] = rec["executions"][-1]
    _save(rec)
    return None


@_guard
def mark(outcome, note=""):
    rec = _current["record"]
    if rec is None:
        return "no run to mark yet"
    if outcome not in ("success", "failed"):
        return f"unknown outcome {outcome!r}"
    rec["mark"] = {"outcome": outcome, "note": (note or "").strip() or None, "marked_utc": _now()}
    _save(rec)
    return None


def current_run_id():
    rec = _current["record"]
    return None if rec is None else rec["run_id"]
