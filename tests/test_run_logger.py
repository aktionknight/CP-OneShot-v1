import importlib.util
import json
import pathlib
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture
def runlog(tmp_path, monkeypatch):
    monkeypatch.setenv("LANGGRASP_LOG_DIR", str(tmp_path / "logs"))
    spec = importlib.util.spec_from_file_location(
        "run_logger", REPO / "integrations" / "langgrasp_ui" / "run_logger.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.HANDEYE = str(tmp_path / "handeye.json")
    (tmp_path / "handeye.json").write_text(json.dumps({"method": "x", "n_samples": 41,
                                                       "heldout_marker_mm_median": 2.1}))
    scene = tmp_path / "scene"
    scene.mkdir()
    (scene / "rgb.png").write_bytes(b"png")
    (scene / "meta.json").write_text(json.dumps({"stamp": 1.0, "joints": {"Elbow": 0.1}}))
    return module, scene, tmp_path / "logs"


TARGETS = {"instruction": "pick up the red cube", "table_z_base": -0.003, "object_width_m": 0.043,
           "object": {"centre_base": [0.006, -0.246, 0.007], "top_z_base": 0.04,
                      "centre_from": "top surface"},
           "ml": {"notes": ["square or round object: jaws close sideways"]},
           "targets": [{"name": "grasp", "position_base": [0.006, -0.246, 0.007],
                        "approach_base": [0, 0, -1], "jaw_axis_base": [1, 0, 0], "gripper_width_m": 0.068},
                       {"name": "close", "position_base": [0.006, -0.246, 0.007], "gripper_width_m": 0.008},
                       {"name": "lift", "position_base": [0.006, -0.246, 0.062], "gripper_width_m": 0.008}]}
ML = {"instruction": "pick up the red cube",
      "task": {"target_object": "red cube", "action": "pick", "target_part": None,
               "avoid_part": None, "constraints": []},
      "detection": {"label": "red cube", "score": 0.81, "box": [670, 372, 751, 461]},
      "decision": {"accepted": False, "reason": "Missing calibrated score threshold",
                   "confidence": 0.6, "timings_ms": {"detect": 650}}}


def test_full_run_is_indexed_at_every_stage(runlog, tmp_path):
    rl, scene, logs = runlog
    assert rl.start("ml_semantic_grasp.py", "pick up the red cube", str(scene)) is None
    rl.line("00:00:01  running ml_semantic_grasp.py")
    ml_path = tmp_path / "ml_result.json"
    ml_path.write_text(json.dumps(ML))
    stdout = ('[camera] {\n[camera]  "max_shift_px": 1.2,\n[camera]  "rotation_deg": 0.01\n'
              '[camera] }\n[camera] OK: camera has not moved\n[ml] wrote 3 waypoints\n')
    rl.script_done({"returncode": 0, "valid": True, "seconds": 10.5, "stdout": stdout,
                    "targets": TARGETS}, "unused", str(ml_path))
    entry = json.loads((logs / "index.json").read_text())["runs"][0]
    assert entry["status"] == "targets_written" and entry["prompt"] == "pick up the red cube"
    assert entry["parse"]["target_object"] == "red cube"
    assert entry["detection"]["score"] == 0.81
    assert entry["object"]["width_mm"] == 43.0
    assert entry["grasp"]["open_mm"] == 68.0 and entry["grasp"]["close_mm"] == 8.0
    assert entry["drift_guard"]["max_shift_px"] == 1.2 and not entry["drift_guard"]["camera_moved"]
    assert entry["calibration"]["heldout_marker_mm_median"] == 2.1

    rl.plan_done({"all_reachable": True, "table_z_base": -0.003, "waypoints": [
        {"name": "grasp", "reachable": True, "pos_err_mm": 0.8, "min_clear_mm": 12.0, "q_deg": [1, 2]},
        {"name": "close", "reachable": True, "pos_err_mm": 0.0, "min_clear_mm": 12.0},
        {"name": "lift", "reachable": True, "pos_err_mm": 1.0, "min_clear_mm": 20.0}]})
    rl.execute_done({"complete": False, "waypoints": [
        {"name": "grasp", "ok": True, "status": "reached", "err_mm": 3.0},
        {"name": "close", "ok": False, "status": "contact", "err_mm": 9.0}]})
    entry = json.loads((logs / "index.json").read_text())["runs"][0]
    assert entry["status"] == "execute_incomplete" and entry["failure_reason"] == "close: contact"
    assert entry["accuracy"] == {"plan_mean_err_mm": 0.6, "plan_min_table_clearance_mm": 12.0,
                                 "exec_mean_err_mm": 6.0, "exec_max_err_mm": 9.0,
                                 "exec_waypoints_reached": "1/2"}
    assert rl.mark("failed", "jaw hit the edge") is None
    index = json.loads((logs / "index.json").read_text())
    assert len(index["runs"]) == 1
    entry = index["runs"][0]
    assert entry["status"] == "grasp_failed" and entry["grasp_outcome"] == "failed"
    run_dir = logs / entry["files"]["dir"]
    for name in ("record.json", "server_log.txt", "rgb.png", "meta.json", "targets.json",
                 "ml_result.json", "script_stdout.txt"):
        assert (run_dir / name).exists(), name
    record = json.loads((run_dir / "record.json").read_text())
    assert record["calibration"]["n_samples"] == 41 and record["scene_meta"]["stamp"] == 1.0


def test_failed_script_and_stale_ml_result(runlog, tmp_path):
    rl, scene, logs = runlog
    rl.start("ml_semantic_grasp.py", "pick up the wheel", str(scene))
    ml_path = tmp_path / "ml_result.json"
    ml_path.write_text(json.dumps(ML))              # from an earlier instruction
    rl.script_done({"returncode": 1, "seconds": 1.4, "targets": None,
                    "stdout": "[ml] no targets: no grasp: Unsupported pick action: identify\n",
                    "stderr": "ML pipeline wrote no targets (exit 2)\n"}, "unused", str(ml_path))
    entry = json.loads((logs / "index.json").read_text())["runs"][0]
    assert entry["status"] == "no_targets"
    assert "Unsupported pick action" in entry["failure_reason"]
    assert entry["parse"] is None and entry["grasp"] is None    # stale result not attached
    assert rl.mark("maybe") == "unknown outcome 'maybe'"


def test_logging_errors_never_raise(runlog, monkeypatch):
    rl, scene, logs = runlog
    monkeypatch.setattr(rl, "LOG_ROOT", "/nonexistent/\0bad")
    assert rl.start("x.py", "y", str(scene)).startswith("run log error")
    assert rl.mark("success") == "no run to mark yet"


def test_summary_script(runlog, tmp_path):
    rl, scene, logs = runlog
    rl.start("ml_semantic_grasp.py", "pick up the red cube", str(scene))
    rl.script_done({"returncode": 0, "valid": True, "stdout": "", "targets": TARGETS}, "", None)
    rl.mark("success")
    index = logs / "index.json"
    out = subprocess.run([sys.executable, str(REPO / "logs" / "summarize.py"), "--index", str(index)],
                         capture_output=True, text=True, check=True).stdout
    assert "Grasp success (marked by a person): 1/1 (100%)" in out


def test_nothing_detected_and_stale_plan(runlog, tmp_path):
    rl, scene, logs = runlog
    rl.start("ml_semantic_grasp.py", "pick up the object left of the marker", str(scene))
    rl.script_done({"returncode": 1, "targets": None,
                    "stdout": "[ml] no targets: nothing detected: No target object detected\n"}, "", None)
    entry = json.loads((logs / "index.json").read_text())["runs"][0]
    assert entry["status"] == "nothing_detected"
    rl.execute_done({"complete": False, "waypoints": [{"name": "grasp", "ok": False, "status": "blocked"}]})
    entry = json.loads((logs / "index.json").read_text())["runs"][0]
    assert entry["status"] == "stale_plan"
