import io
import json
from pathlib import Path

import pytest

from integrations.langgrasp_ui import server


@pytest.fixture
def post(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "WORK", str(tmp_path))
    monkeypatch.setattr(server, "RUNLOG", None)
    monkeypatch.setattr(server, "STATE", dict(server.STATE))
    monkeypatch.setattr(server, "capture_scene", lambda scene: Path(scene).mkdir(parents=True))

    def request(path, **data):
        body = json.dumps(data).encode()
        handler = server.Handler.__new__(server.Handler)
        handler.path = path
        handler.headers = {"Content-Length": str(len(body))}
        handler.rfile = io.BytesIO(body)
        handler._json = lambda obj, code=200: (code, obj)
        return handler.do_POST()

    return request


def test_run_artifacts_and_one_use_plan(post, monkeypatch):
    outputs = []

    def run_script(path, *, scene, targets_path, instruction):
        outputs.append(Path(targets_path))
        assert Path(scene).parent == outputs[-1].parent
        return {"valid": True}

    monkeypatch.setattr(server, "run_script", run_script)
    monkeypatch.setattr(server, "solve_targets", lambda: {"all_reachable": True})
    first = post("/api/run")[1]["run_id"]
    old_plan = post("/api/solve", run_id=first)[1]["plan_id"]
    second = post("/api/run")[1]["run_id"]
    assert first != second and outputs[0].parent != outputs[1].parent
    assert post("/api/execute", run_id=first, plan_id=old_plan)[0] == 409
    replaced = post("/api/solve", run_id=second)[1]["plan_id"]
    plan = post("/api/solve", run_id=second)[1]["plan_id"]
    assert post("/api/execute", run_id=second, plan_id=replaced)[0] == 409

    def execute():
        raise RuntimeError("motion interrupted")

    monkeypatch.setattr(server, "execute", execute)
    assert post("/api/execute", run_id=second, plan_id=plan)[0] == 400
    assert post("/api/execute", run_id=second, plan_id=plan)[0] == 409


def test_failed_capture_invalidates_previous_run_and_never_releases_other_lock(post, monkeypatch):
    server.STATE.update(run_id="old", plan_id="plan", plan=["move"])
    with server.OPERATION:
        assert post("/api/solve", run_id="old")[0] == 409
        assert server.OPERATION.locked()

    def fail(scene):
        raise RuntimeError("missing aligned depth")

    monkeypatch.setattr(server, "capture_scene", fail)
    assert post("/api/run")[0] == 400
    assert server.STATE["plan"] is None
    assert post("/api/execute", run_id="old", plan_id="plan")[0] == 409

def test_contact_check_requires_midpoint_and_both_axes(monkeypatch):
    import numpy as np

    rotation = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    width = 0.04
    centre = np.array([0.01, -0.22, 0.06])
    tcp = centre + server.IK.grasp_offset(rotation, width)
    monkeypatch.setattr(server.IK, "tcp_pose", lambda chain, q: (tcp, rotation))
    approach = rotation @ server.IK.TOOL_AXIS
    jaw = rotation @ server.IK.JAW_AXIS
    q = np.zeros(5)
    assert server._matches_contact_pose(q, centre, approach, -jaw, width)
    assert not server._matches_contact_pose(q, centre + [0, 0, 0.01], approach, jaw, width)
    assert not server._matches_contact_pose(q, centre, -approach, jaw, width)
    assert not server._matches_contact_pose(q, centre, approach, [0, 1, 0], width)
