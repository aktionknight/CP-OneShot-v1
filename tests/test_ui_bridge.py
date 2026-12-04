import json

import numpy as np
import pytest

from ml_pipeline import ui_bridge
from ml_pipeline.ui_bridge import TargetSettings, build_targets, circle_fit, measure_object


def can_cloud(centre=(0.0, -0.22), radius=0.033, table=0.037, height=0.115, visible=True):
    """Points on the camera-facing half of a standing can, plus its top disc."""
    angles = np.linspace(-np.pi / 2, np.pi / 2, 60) if visible else np.linspace(0, 2 * np.pi, 120)
    zs = np.linspace(table + 0.003, table + height, 40)
    side = np.array([[centre[0] + radius * np.cos(a + np.pi / 2), centre[1] + radius * np.sin(a + np.pi / 2), z]
                     for a in angles for z in zs])
    gx, gy = np.meshgrid(np.arange(-radius, radius, 0.0015), np.arange(-radius, radius, 0.0015))
    inside = np.hypot(gx, gy) <= radius                  # top disc, sampled like a depth image
    top = np.column_stack((centre[0] + gx[inside], centre[1] + gy[inside],
                           np.full(inside.sum(), table + height)))
    return np.vstack((side, top))


def table_cloud(table=0.037):
    x, y = np.meshgrid(np.linspace(-0.12, 0.12, 30), np.linspace(-0.34, -0.10, 30))
    return np.column_stack((x.ravel(), y.ravel(), np.full(x.size, table)))


def decision(position=(0.0, -0.19, 0.09), width=0.05, roll=0.0, accepted=False,
             reason=ui_bridge.UNCALIBRATED_REASON):
    approach = np.array(position, float)
    approach[2] = 0
    approach /= np.linalg.norm(approach)
    return {"accepted": accepted, "reason": reason, "confidence": 0.6,
            "best": {"position_base": list(position), "approach_base": approach.tolist(),
                     "width_m": width, "roll_rad": roll, "score": 0.6}}


def test_circle_fit_recovers_axis_from_half_visible_can():
    pts = can_cloud()
    fit = circle_fit(pts[pts[:, 2] < 0.12][:, :2])
    assert fit["centre"] == pytest.approx([0.0, -0.22], abs=1e-3)
    assert fit["radius"] == pytest.approx(0.033, abs=1e-3)


def test_standing_can_targets_follow_server_contract():
    obj = measure_object(can_cloud(), table_cloud())
    targets = build_targets(decision(), obj, "pick up the red can")
    names = [w["name"] for w in targets["targets"]]
    assert names == ["grasp", "close", "lift"]
    grasp, close, lift = targets["targets"]
    # object-axis centre, not the visible surface the ML grasp sat on
    assert grasp["position_base"][:2] == pytest.approx([0.0, -0.22], abs=2e-3)
    assert targets["object"]["centre_from"] == "top surface"
    # width and top are sent so the server can offset the fixed jaw and clear the top
    assert targets["object_width_m"] == pytest.approx(0.066, abs=3e-3)
    assert targets["object"]["width_m"] == targets["object_width_m"]
    assert targets["object"]["top_z_base"] == pytest.approx(0.152, abs=3e-3)
    assert targets["table_z_base"] == pytest.approx(0.037, abs=1e-3)
    # every pick comes from above with horizontal jaws
    for w in targets["targets"]:
        assert w["approach_base"] == [0.0, 0.0, -1.0]
        assert w["jaw_axis_base"][2] == 0.0
        assert np.linalg.norm(w["jaw_axis_base"]) == pytest.approx(1.0)
    # fingertips 10 mm above the table, close at the same point, lift straight up
    assert grasp["position_base"][2] == pytest.approx(0.037 + 0.010, abs=1e-3)
    assert close["position_base"] == grasp["position_base"]
    assert np.subtract(lift["position_base"], close["position_base"]) == pytest.approx([0, 0, 0.055])
    assert grasp["gripper_width_m"] > targets["object_width_m"] > close["gripper_width_m"]
    assert lift["gripper_width_m"] == close["gripper_width_m"]
    json.dumps(targets)        # serialisable as targets.json


def test_grasp_tip_is_10_mm_above_table_for_any_height():
    flat = can_cloud(height=0.02)
    targets = build_targets(decision(position=(0.0, -0.19, 0.045)), measure_object(flat, table_cloud()), "x")
    assert targets["targets"][0]["position_base"][2] == pytest.approx(0.037 + 0.010)


def can(**kw):
    return measure_object(can_cloud(**kw), table_cloud())


def test_vertical_ml_jaws_replaced_by_horizontal():
    targets = build_targets(decision(roll=np.pi / 2), can(), "x")
    jaw = np.array(targets["targets"][0]["jaw_axis_base"])
    assert jaw[2] == 0 and any("near vertical" in n for n in targets["ml"]["notes"])


def test_refuses_unreachable_too_wide_and_rejected():
    with pytest.raises(ValueError, match="from the base"):
        build_targets(decision(position=(0.0, -0.40, 0.09)), can(centre=(0.0, -0.40)), "x")
    with pytest.raises(ValueError, match="jaws open only"):
        build_targets(decision(width=0.13), can(radius=0.07), "x")
    with pytest.raises(ValueError, match="rejected"):
        build_targets(decision(reason="Grasp scored below threshold"), can(), "x")
    with pytest.raises(ValueError, match="rejected"):
        build_targets(decision(), can(), "x", TargetSettings(allow_uncalibrated=False))
    nothing = decision()
    nothing["best"] = None
    with pytest.raises(ValueError, match="no grasp"):
        build_targets(nothing, can(), "x")


def test_nothing_detected_writes_no_targets():
    """Mannat (04 Dec): only attempt a run when something is detected."""
    with pytest.raises(ValueError, match="nothing detected: No target object detected"):
        build_targets(decision(reason="No target object detected"), None, "x",
                      extra={"detection": None, "task": {}})
    with pytest.raises(ValueError, match="nothing detected"):       # detected, no depth
        build_targets(decision(), None, "x", extra={"detection": {"label": "can"}})
    with pytest.raises(ValueError, match="nothing detected"):
        build_targets(decision(), {"points_xy": np.zeros((5, 2))}, "x")


def test_accepted_decision_has_no_uncalibrated_flag():
    targets = build_targets(decision(accepted=True, reason="score 0.6 >= threshold 0.5"), can(), "x")
    assert targets["ml"]["uncalibrated"] is False
    assert not any("calibrated" in n for n in targets["ml"]["notes"])


def test_grasp_alternatives_vary_the_jaw_and_fit_the_gripper():
    box = np.array([[x, y, z] for x in np.arange(-0.035, 0.0351, 0.0015)   # 70 x 20 mm box
                    for y in np.arange(-0.21, -0.1899, 0.0015) for z in (0.02, 0.04)])
    targets = build_targets(decision(position=(0.0, -0.2, 0.02)), measure_object(box, table_cloud(0.0)), "x")
    alts = targets["grasp_alternatives"]
    primary = np.array(targets["targets"][0]["jaw_axis_base"])
    assert len(alts) >= 6 and alts[0]["rotation_deg"] == 90
    assert alts[0]["object_width_m"] == pytest.approx(0.070, abs=0.004)   # the long side
    for a in alts:
        axis = np.array(a["jaw_axis_base"])
        assert axis[2] == 0 and np.linalg.norm(axis) == pytest.approx(1)
        assert abs(axis @ primary) < 0.999                                   # a real change
        assert a["open_width_m"] <= ui_bridge.GRIPPER_WIDTH_MAX_M
        assert a["close_width_m"] == pytest.approx(max(0, a["object_width_m"] - 0.035))


def test_table_estimate_falls_back_when_implausible():
    obj = measure_object(can_cloud(), table_cloud(table=0.15))
    assert obj["table_source"] == "default" and obj["table_z_base"] == 0.0


def test_scene_directory_end_to_end(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    k = np.array([[600.0, 0, 64], [0, 600.0, 48], [0, 0, 1]])
    depth = np.full((96, 128), 0.5, np.float32)
    depth[0, 0] = 28.0                          # D455 far outlier must not fail validation
    cv2.imwrite(str(tmp_path / "rgb.png"), np.zeros((96, 128, 3), np.uint8))
    np.save(tmp_path / "depth.npy", depth)
    (tmp_path / "meta.json").write_text(json.dumps({"K": k.tolist(), "dist": [0] * 5,
                                                    "T_base_cam": np.eye(4).tolist(), "stamp": 1.0}))
    scene = ui_bridge.load_ui_scene(tmp_path, "pick up the can")
    assert np.isnan(scene.depth[0, 0]) and scene.calibrated()

    class FakePipeline:
        def run(self, scene, config, task=None):
            from types import SimpleNamespace as NS
            from ml_pipeline.contracts import DecisionResult
            assert task.target_object == "red can" and config.threshold is None
            d = DecisionResult(False, ui_bridge.UNCALIBRATED_REASON, 0.6)
            d.best = NS(**decision()["best"])
            d.to_json = lambda: json.dumps(decision())
            return d, NS(detection=None, task=task, rejections=[], ranked=[])

    with pytest.raises(ValueError, match="nothing detected") as err:
        ui_bridge.run(tmp_path, "pick up the can", target="red can", pipeline=FakePipeline())
    assert err.value.ml_result["object"] is None and err.value.ml_result["detection"] is None


def test_geometry_only_fallback_when_side_filter_rejects_all():
    box = np.array([[x, y, z] for x in np.linspace(-0.04, 0.04, 20)      # 80 x 30 mm box
                    for y in np.linspace(-0.215, -0.185, 10) for z in (0.06, 0.08)])
    obj = measure_object(box, table_cloud())
    rejected = {"accepted": False, "reason": ui_bridge.NO_FEASIBLE_REASON, "confidence": 0.0, "best": None}
    targets = build_targets(rejected, obj, "x")
    jaw = np.array(targets["targets"][0]["jaw_axis_base"])
    assert abs(jaw[1]) == pytest.approx(1.0, abs=0.05)          # jaws close across the 30 mm side
    assert targets["object_width_m"] == pytest.approx(0.03, abs=0.005)
    assert any("mask only" in n for n in targets["ml"]["notes"])
    with pytest.raises(ValueError, match="no grasp"):             # part constraints need ML scoring
        build_targets(rejected, obj, "x", extra={"task": {"target_part": "handle"}})
    with pytest.raises(ValueError, match="no grasp"):
        build_targets(rejected, obj, "x", TargetSettings(allow_geometry_only=False))


def test_square_object_closes_sideways_with_depth_width():
    side, yaw, centre = 0.043, 0.0, np.array([0.0, -0.25])     # faces square to the arm
    u, v = np.meshgrid(np.linspace(-side / 2, side / 2, 25), np.linspace(-side / 2, side / 2, 25))
    rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    xy = np.column_stack((u.ravel(), v.ravel())) @ rot.T + centre
    cube = np.vstack([np.column_stack((xy, np.full(len(xy), z))) for z in np.linspace(0.005, 0.043, 8)])
    obj = measure_object(cube, table_cloud(table=0.0))
    targets = build_targets(decision(position=(0.0, -0.23, 0.02), width=0.055), obj, "x")
    assert targets["object_width_m"] == pytest.approx(side, abs=0.003)
    jaw = np.array(targets["targets"][0]["jaw_axis_base"][:2])
    assert abs(jaw @ (centre / np.linalg.norm(centre))) == pytest.approx(0.0, abs=1e-6)   # sideways
    assert targets["targets"][0]["position_base"][:2] == pytest.approx(centre, abs=0.002)
    assert targets["targets"][0]["position_base"][2] == pytest.approx(0.010, abs=0.002)


def test_elongated_object_closes_across_short_side():
    centre = np.array([0.0, -0.22])
    xy = np.array([[x, y] for x in np.arange(-0.05, 0.05, 0.0015) for y in np.arange(-0.012, 0.012, 0.0015)])
    rot = np.radians(60)
    xy = xy @ np.array([[np.cos(rot), np.sin(rot)], [-np.sin(rot), np.cos(rot)]]) + centre
    box = np.vstack([np.column_stack((xy, np.full(len(xy), z))) for z in (0.01, 0.02, 0.025)])
    targets = build_targets(decision(position=(0.0, -0.2, 0.02)), measure_object(box, table_cloud(0.0)), "x")
    jaw = np.array(targets["targets"][0]["jaw_axis_base"][:2])
    short = np.array([-np.sin(rot), np.cos(rot)])
    assert abs(jaw @ short) == pytest.approx(1.0, abs=0.01)
    assert targets["object_width_m"] == pytest.approx(0.024, abs=0.003)


def test_rotated_square_is_not_treated_as_elongated():
    yaw, centre = np.radians(35), np.array([0.02, -0.24])
    u, v = np.meshgrid(np.arange(-0.0215, 0.0215, 0.0015), np.arange(-0.0215, 0.0215, 0.0015))
    rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    xy = np.column_stack((u.ravel(), v.ravel())) @ rot.T + centre
    cube = np.vstack([np.column_stack((xy, np.full(len(xy), z))) for z in (0.01, 0.03, 0.043)])
    targets = build_targets(decision(position=(0.02, -0.22, 0.02)), measure_object(cube, table_cloud(0.0)), "x")
    jaw = np.array(targets["targets"][0]["jaw_axis_base"][:2])
    assert abs(jaw @ (centre / np.linalg.norm(centre))) < 0.01   # sideways, within the centre estimate
    assert any("sideways" in n for n in targets["ml"]["notes"])

def test_part_request_preserves_verified_grasp_and_blocks_fallback():
    selected = decision(position=(0.016, -0.22, 0.11), width=0.024, roll=0.3)
    tilt = np.radians(80)
    approach = [0, -np.cos(tilt), -np.sin(tilt)]
    selected["best"]["approach_base"] = approach
    extra = {"task": {"target_part": "handle"}}
    targets = build_targets(selected, can(), "pick by the handle", extra=extra)
    grasp = targets["targets"][0]
    assert targets["part_constrained"] and not targets["grasp_alternatives"]
    assert targets["object_width_m"] == 0.024
    assert grasp["position_base"] == [0.016, -0.22, 0.11]
    assert grasp["approach_base"] == pytest.approx(approach)
    assert grasp["jaw_axis_base"] == pytest.approx(ui_bridge.jaw_axis(approach, 0.3))
    selected.update(best=None, reason=ui_bridge.NO_FEASIBLE_REASON)
    with pytest.raises(ValueError, match="no grasp"):
        build_targets(selected, can(), "pick by the handle", extra=extra)

def test_steep_sample_respects_ui_and_legacy_platform_limits():
    from ml_pipeline.grasp.side_sampler import sample_side_grasps
    from ml_pipeline.robot_pipeline import filter_grasps

    proposals = sample_side_grasps(can_cloud(), elevation_deg=80)
    assert proposals
    assert filter_grasps(proposals)[0] == []
    feasible, _ = filter_grasps(proposals, platform_limits={"max_elevation_deg": 90})
    assert feasible
    assert all(g.elevation_deg() == pytest.approx(80) for g in feasible)
