import json
import sys
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

from ml_pipeline import integration
from ml_pipeline.calibration import fit_threshold
from ml_pipeline.contracts import GraspCandidate, SceneInput
from ml_pipeline.grasp.side_sampler import sample_side_grasps
from ml_pipeline.interfaces import ParsedTask
from ml_pipeline.robot_decision import preflight, read_decision
from ml_pipeline.robot_pipeline import DecisionConfig, RobotPipeline, project_pixel, reconstruct
from ml_pipeline.ros_camera import capture_ros, decode_scene
from ml_pipeline.scene_io import capture_realsense, load_scene, save_scene


@pytest.fixture
def scene():
    bgr = np.zeros((80, 80, 3), dtype=np.uint8)
    bgr[20:60, 20:60] = [17, 35, 101]
    depth = np.full((80, 80), np.nan, dtype=np.float32)
    depth[20:60, 20:60] = .75
    k = np.array([[900, 0, 40], [0, 900, 40], [0, 0, 1]], dtype=float)
    transform = np.array([[0, 0, 1, -.55], [1, 0, 0, 0],
                          [0, 1, 0, .05], [0, 0, 0, 1]], dtype=float)
    return SceneInput("pick the mug", bgr, depth, k, np.zeros(5),
                      transform, "colour_optical", 123.25)


def make_pipeline(part=None, **overrides):
    def detect(rgb, parsed):
        np.testing.assert_array_equal(rgb[40, 40], [101, 35, 17])
        assert parsed.target_object_description == "mug"
        return [{"bbox": [20, 20, 60, 60], "label": "mug", "confidence": .92}]

    def segment(rgb, boxes, depth):
        mask = np.zeros(depth.shape, dtype=bool)
        mask[20:60, 20:60] = True
        return [mask]

    plugins = {
        "parser": NS(parse=lambda _: ParsedTask("mug", "pick", target_part=part)),
        "detector": NS(detect=detect),
        "segmenter": NS(segment=segment),
        "clip": NS(encode_text=lambda text: text, encode_image=lambda _: None,
                   compute_similarity=lambda *_: 0.0),
    }
    return RobotPipeline(**(plugins | overrides))


def test_bundle_and_cli_entry_points(scene, tmp_path, monkeypatch):
    bundle = tmp_path / "bundle"
    monkeypatch.setattr(integration, "capture_realsense", lambda *_: scene)
    monkeypatch.setattr(integration, "RobotPipeline", make_pipeline)
    integration.main(["record", "--instruction", scene.instruction, str(bundle)])
    with pytest.raises(FileExistsError):
        save_scene(scene, bundle)
    restored = load_scene(bundle)
    np.testing.assert_array_equal(restored.rgb, scene.rgb)
    np.testing.assert_array_equal(restored.depth, scene.depth)
    np.testing.assert_array_equal(restored.T_base_cam, scene.T_base_cam)
    np.testing.assert_array_equal(restored.K, scene.K)
    np.testing.assert_array_equal(restored.dist, scene.dist)
    assert (restored.frame_id, restored.stamp) == (scene.frame_id, scene.stamp)
    replay, live = tmp_path / "replay.json", tmp_path / "live.json"
    integration.main(["replay", str(bundle), "--output", str(replay)])
    integration.main(["live", "--instruction", scene.instruction, "--output", str(live)])
    first, second = [json.loads(p.read_text()) for p in (replay, live)]
    assert first.pop("timings_ms") and second.pop("timings_ms")
    assert first == second
    assert first["best"]["width_m"] > 0 and first["n_candidates_feasible"] > 0
    assert not first["accepted"] and "threshold" in first["reason"]


def test_voice_instruction_reaches_capture_and_replay(scene, tmp_path, monkeypatch):
    bundle = tmp_path / "voice"
    monkeypatch.setattr(integration, "capture_instruction", lambda *_: "pick up the red mug")
    monkeypatch.setattr(integration, "capture_realsense", lambda instruction, _: replace(scene, instruction=instruction))
    integration.main(["record", str(bundle), "--voice", "3"])
    assert load_scene(bundle).instruction == "pick up the red mug"

    replayed = []
    monkeypatch.setattr(integration, "write_run", lambda current, _: replayed.append(current.instruction))
    monkeypatch.setattr(integration, "capture_instruction", lambda *_: "pick up the blue mug")
    integration.main(["replay", str(bundle), "--output", str(tmp_path / "decision.json"), "--voice", "2"])
    assert replayed == ["pick up the blue mug"]
    with pytest.raises(SystemExit, match="2"):
        integration.main(["record", str(bundle), "--voice", "nan"])
    with pytest.raises(SystemExit, match="2"):
        integration.main(["record", str(bundle), "--voice", "2", "--instruction", "pick the mug"])


def test_voice_transcribes_wave_and_rejects_no_speech(monkeypatch):
    import io
    import wave
    from unittest.mock import MagicMock

    from ml_pipeline.voice import capture_instruction

    def record(frames, **kwargs):
        assert frames == 8000
        assert kwargs == dict(samplerate=16000, channels=1, dtype="int16")
        return np.ones((frames, 1), dtype=np.int16)

    monkeypatch.setitem(sys.modules, "sounddevice", NS(rec=record, wait=lambda: None))
    monkeypatch.setenv("GEMINI_API_KEY", "unused-test-key")
    client = MagicMock()
    generate = client.__enter__.return_value.models.generate_content
    generate.side_effect = [NS(text="  Pick the mug.  "), NS(text="NO_SPEECH")]
    monkeypatch.setattr("google.genai.Client", lambda **kwargs: client)
    assert capture_instruction(.5, "test-model") == "Pick the mug."
    part = generate.call_args.kwargs["contents"][0]
    assert part.inline_data.mime_type == "audio/wav"
    with wave.open(io.BytesIO(part.inline_data.data), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) == (1, 2, 16000, 8000)
    with pytest.raises(RuntimeError, match="No intelligible instruction"):
        capture_instruction(.5, "test-model")


def test_voice_demo_displays_pipeline_fields(monkeypatch, capsys):
    from ml_pipeline import voice_demo

    transcript = "Pick the mug by the handle."
    monkeypatch.setattr(voice_demo, "capture_instruction", lambda *_: transcript)

    def parse(self, instruction):
        assert self.strict and instruction == transcript
        return ParsedTask("mug", "pick", target_part="handle")

    monkeypatch.setattr(voice_demo.InstructionParser, "parse", parse)
    voice_demo.main(["--seconds", "3"])
    first_line, payload = capsys.readouterr().out.split("\n", 1)
    assert first_line == f"Transcript: {transcript}"
    task = json.loads(payload)
    assert (task["action"], task["target_object_description"], task["target_part"]) == ("pick", "mug", "handle")


def test_calibrated_decision_and_no_motion_ik(scene, tmp_path):
    path = tmp_path / "decision.json"
    pipeline = make_pipeline()
    result, info = pipeline.run(scene, DecisionConfig(threshold=.5))
    result.to_json(path)
    assert read_decision(path).accepted
    assert result.confidence == result.best.score
    assert result.best.position_base[0] == pytest.approx(.2)
    np.testing.assert_allclose(result.best.approach_base[2], 0)
    assert result.best.g_semantic == .5
    assert len(info.ranked) == result.n_candidates_feasible
    assert set(result.timings_ms) == {
        "parse", "detect", "segment", "cloud", "pose", "generate", "filter", "score", "decide",
    }
    assert preflight(path, lambda p, a, r, w: (p[0], w))[0] == pytest.approx(.2)
    rejected, _ = pipeline.run(scene, DecisionConfig(threshold=1))
    assert not rejected.accepted and rejected.best
    rejected.to_json(path)
    assert preflight(path, lambda *_: pytest.fail("Rejected decision reached IK")) is None


def test_measured_robot_contract_handoff(scene, monkeypatch):
    from langgrasp_contract import contracts as spec, pipeline as handoff

    proposals = [
        GraspCandidate(np.array([.2, 0, .05]), np.array([1., 0, 0]), .12, g_geometric=.9),
        GraspCandidate(np.array([.2, 0, .05]), np.array([1., 0, 0]), .146),
        GraspCandidate(np.array([.2, 0, .05]), np.array([-1., 0, 0]), .12),
    ]
    engine = make_pipeline(
        parser=NS(parse=lambda _: pytest.fail("Already-parsed contract task was reparsed")),
        sampler=lambda _: proposals,
    )
    monkeypatch.setattr(handoff, "RobotPipeline", lambda: engine)
    observation = spec.SceneInput(scene.rgb, scene.depth, scene.K, scene.dist, stamp=scene.stamp)
    task = spec.ParsedTask(scene.instruction, "mug")
    assert not handoff.run(observation, task, threshold=.5).execute
    uncalibrated_score = handoff.run(observation, task, scene.T_base_cam)
    assert not uncalibrated_score.execute and "threshold" in uncalibrated_score.reason
    result = handoff.run(observation, task, scene.T_base_cam, threshold=.5)
    assert result.execute and result.n_raw == 3 and result.n_after_filter == 1
    assert result.best is result.ranked[0] and result.best.width_m == .12
    assert result.confidence == result.best.total_score
    assert spec.gripper_rad_for_width(result.best.width_m) == pytest.approx(0)
    from langgrasp_contract.robot_api import RobotClient

    robot = NS(set_gripper=lambda _: pytest.fail("Gripper commanded without IK"))
    with pytest.raises(NotImplementedError, match="IK"):
        RobotClient.execute_grasp(robot, result.best)

    def synchronized_capture(instruction, transform, *, timeout):
        assert transform is scene.T_base_cam and timeout == 2.5
        return scene

    monkeypatch.setattr("ml_pipeline.ros_camera.capture_ros", synchronized_capture)
    captured = RobotClient.capture(NS(T_base_cam=scene.T_base_cam), timeout=2.5)
    assert captured.rgb is scene.rgb and captured.stamp == scene.stamp


def test_record_loads_measured_handeye_json(scene, tmp_path, monkeypatch):
    calibration = tmp_path / "handeye.json"
    calibration.write_text(json.dumps({"base_frame": "base_link", "T_base_cam": scene.T_base_cam.tolist()}))
    monkeypatch.setattr(integration, "capture_realsense", lambda _, transform: replace(scene, T_base_cam=transform))
    bundle = tmp_path / "bundle"
    integration.main(["record", str(bundle), "--instruction", scene.instruction, "--handeye", str(calibration)])
    np.testing.assert_allclose(load_scene(bundle).T_base_cam, scene.T_base_cam)
    calibration.write_text(json.dumps({"base_frame": "wrong_frame", "T_base_cam": scene.T_base_cam.tolist()}))
    with pytest.raises(ValueError, match="base_link"):
        integration.main(["record", str(bundle), "--instruction", scene.instruction, "--handeye", str(calibration)])


def test_uncalibrated_missing_targets_and_invalid_depth(scene):
    pipeline = make_pipeline()
    result, info = pipeline.run(replace(scene, T_base_cam=None))
    assert not result.accepted and result.best is None
    assert not info.calibrated and len(info.camera_candidates) == result.n_candidates_raw
    assert "hand-eye" in result.reason and result.n_candidates_feasible == 0

    no_object = make_pipeline(detector=NS(detect=lambda *_: []))
    assert "No target object" in no_object.run(scene)[0].reason
    no_mask = make_pipeline(segmenter=NS(segment=lambda *_: [np.zeros(scene.depth.shape)]))
    assert "Empty" in no_mask.run(scene)[0].reason
    no_depth = replace(scene, depth=np.full_like(scene.depth, np.nan))
    assert "Too few valid" in pipeline.run(no_depth)[0].reason


def test_rank_only_surviving_candidates_with_part_patches(scene, monkeypatch):
    monkeypatch.setattr(RobotPipeline, "localize_part", lambda self, *args: None)
    monkeypatch.setattr("ml_pipeline.robot_pipeline.part_contact_matches", lambda *args: True)
    scene.rgb[:, 41:, 2] = 230
    minus = np.array([.2, -.01, 0])
    plus = np.array([.2, .01, 0])
    proposals = [
        GraspCandidate(np.array([.2, -.01, .05]), minus / np.linalg.norm(minus), .02,
                       g_geometric=.73),
        GraspCandidate(np.array([.2, .01, .05]), plus / np.linalg.norm(plus), .02,
                       g_geometric=.70),
        GraspCandidate(np.array([.9, 0, .05]), np.array([1., 0, 0]), .02),
        GraspCandidate(np.array([.2, 0, .05]), np.array([0., 0, 1]), .02),
        GraspCandidate(np.array([.2, 0, .05]), np.array([1., 0, 0]), .15),
        GraspCandidate(np.array([.2, 0, .05]), np.array([0., 1, 0]), .02),
    ]
    prompts, patches = [], []

    def encode_text(text):
        prompts.append(text)
        return -1 if "not the handle" in text else 1

    def encode_image(patch):
        patches.append(patch)
        return float(np.mean(patch[..., 0])) / 255

    clip = NS(encode_text=encode_text, encode_image=encode_image,
              compute_similarity=lambda feature, text: feature * text)
    pipeline = make_pipeline("handle", sampler=lambda _: proposals, clip=clip)
    result, info = pipeline.run(scene, DecisionConfig(threshold=.5))
    assert prompts == ["the handle of the mug", "the body of the mug, not the handle"]
    assert len(patches) == 2
    assert result.n_candidates_raw == 6 and result.n_candidates_feasible == 2
    assert len(info.rejections) == 4
    assert result.best is proposals[1]
    assert result.best.g_semantic > .5
    geometry, _ = pipeline.run(scene, DecisionConfig(1, 0, .5))
    assert geometry.best is proposals[0]
    assert len(patches) == 2

    scene.depth[37:44, 49:56] = np.nan
    supported, info = pipeline.run(scene, DecisionConfig(threshold=.5))
    assert supported.best is proposals[0]
    assert supported.n_candidates_feasible == 2 and len(info.ranked) == 1
    assert "consistent target depth" in info.rejections[-1]


def test_singleton_can_abstain_after_shortlist_validation(scene):
    target = {"bbox": [20, 20, 60, 60], "label": "mug", "confidence": .85}
    malformed = {"bbox": [1, 2], "confidence": .99}

    def verify(rgb, instruction, detections):
        assert len(detections) == 1
        return -1

    pipeline = make_pipeline(
        detector=NS(detect=lambda *_: [malformed] * 3 + [target, target]),
        parser=NS(parse=lambda _: ParsedTask("mug", "pick"), disambiguate=verify),
    )
    result, _ = pipeline.run(scene, DecisionConfig(threshold=.5))
    assert not result.accepted and "did not match" in result.reason


def test_avoid_part_is_mandatory_at_zero_semantic_weight(scene):
    grasp = GraspCandidate(np.array([.2, 0, .05]), np.array([1., 0, 0]), .02,
                           g_geometric=.9)
    queries = []

    def detect(rgb, task):
        queries.append(task.target_object_description)
        box = [49, 33, 56, 47] if "handle" in queries[-1] else [20, 20, 60, 60]
        return [{"bbox": box, "label": queries[-1], "confidence": .9}]

    def segment(rgb, boxes, depth):
        x0, y0, x1, y1 = map(int, boxes[0])
        mask = np.zeros(depth.shape, dtype=bool)
        mask[y0:y1, x0:x1] = True
        return [mask]

    pipeline = make_pipeline(
        sampler=lambda _: [grasp], detector=NS(detect=detect), segmenter=NS(segment=segment),
        parser=NS(parse=lambda _: ParsedTask("mug", "pick", avoid_part="handle")),
    )
    result, _ = pipeline.run(scene, DecisionConfig(1, 0, .5))
    assert queries == ["mug", "handle of a mug"]
    assert not result.accepted and "two supported contacts" in result.reason
    parent_mask = segment(scene.rgb, [[20, 20, 60, 60]], scene.depth)[0]
    pipeline.segmenter = NS(segment=lambda *_: [parent_mask])
    unresolved, _ = pipeline.run(scene, DecisionConfig(1, 0, .5))
    assert not unresolved.accepted and "Could not localize part" in unresolved.reason


def test_calibration_fit_uses_distinct_holdout_observations(tmp_path):
    rows = [
        dict(scene=name, split=split, score=score, good=good)
        for name, split, score, good in [
            ("a", "fit", .8, True), ("b", "fit", .4, False),
            ("c", "holdout", .7, True), ("d", "holdout", .3, False),
        ]
    ]
    threshold, metrics = fit_threshold(rows)
    assert .4 < threshold <= .8
    assert metrics["fit"] == {"tp": 1, "tn": 1, "fp": 0, "fn": 0}
    assert sum(metrics["holdout"].values()) == 2
    with pytest.raises(ValueError, match="independent"):
        fit_threshold(rows + [rows[0]])
    labels, config, plot = [tmp_path / name for name in ("labels.json", "config.json", "scores.png")]
    labels.write_text(json.dumps(rows))
    integration.main(["calibrate", str(labels), "--output", str(config), "--plot", str(plot)])
    assert integration.read_config(config).threshold == threshold
    assert plot.stat().st_size > 1000


def test_ros_decode_handles_endian_stride_and_metres():
    header = NS(frame_id="colour_optical", stamp=NS(sec=42, nanosec=250_000_000))
    colour = NS(encoding="rgb8", width=2, height=1, is_bigendian=False, step=8,
                data=bytes([11, 22, 33, 44, 55, 66, 0, 0]), header=header)
    depth = NS(encoding="16UC1", width=2, height=1, is_bigendian=True, step=6,
               data=np.array([750, 0, 0], dtype=">u2").tobytes(), header=header)
    info = NS(width=2, height=1, distortion_model="plumb_bob", header=header,
              d=[0.] * 5, k=[900., 0, 1, 0, 900., 0, 0, 0, 1])
    decoded = decode_scene("pick mug", None, colour, depth, info)
    np.testing.assert_array_equal(decoded.rgb, [[[33, 22, 11], [66, 55, 44]]])
    assert decoded.depth[0, 0] == pytest.approx(.75)
    assert np.isnan(decoded.depth[0, 1]) and decoded.stamp == 42.25


def test_realsense_aligns_and_closes_on_success_or_failure(scene, monkeypatch):
    enabled, stopped = [], []
    intrinsics = NS(fx=900., fy=900., ppx=40., ppy=40., model=0, coeffs=[0.] * 5)
    colour = NS(get_data=lambda: scene.rgb,
                profile=NS(as_video_stream_profile=lambda: NS(get_intrinsics=lambda: intrinsics)),
                get_timestamp=lambda: 1250)
    raw = np.full(scene.depth.shape, 1500, dtype=np.uint16)
    raw[0, 0] = 0
    frames = NS(get_color_frame=lambda: colour, get_depth_frame=lambda: NS(get_data=lambda: raw))
    device = NS(first_depth_sensor=lambda: NS(get_depth_scale=lambda: .0005))
    pipe = NS(start=lambda _: NS(get_device=lambda: device), wait_for_frames=lambda: frames,
              stop=lambda: stopped.append(True))
    sdk = NS(pipeline=lambda: pipe, config=lambda: NS(enable_stream=lambda *args: enabled.append(args)),
             stream=NS(color="color", depth="depth"), format=NS(bgr8="bgr8", z16="z16"),
             distortion=NS(none=0, brown_conrady=1, modified_brown_conrady=2),
             align=lambda stream: NS(process=lambda captured: captured if stream == "color" else None))
    monkeypatch.setitem(sys.modules, "pyrealsense2", sdk)
    captured = capture_realsense(scene.instruction, scene.T_base_cam)
    assert enabled[0] == ("color", 1280, 720, "bgr8", 30)
    np.testing.assert_array_equal(captured.rgb, scene.rgb)
    assert captured.depth[1, 1] == pytest.approx(.75)
    assert np.isnan(captured.depth[0, 0]) and captured.stamp == 1.25
    frames.get_depth_frame = lambda: None
    with pytest.raises(RuntimeError, match="aligned"):
        capture_realsense(scene.instruction)
    assert len(stopped) == 2


def test_distorted_depth_projection(scene):
    distorted = replace(scene, dist=np.array([.1, -.01, .001, -.002, 0]))
    points = reconstruct(distorted, scene.rgb, np.isfinite(scene.depth))
    uv = np.array([project_pixel(point, distorted) for point in points])
    np.testing.assert_allclose(uv, np.rint(uv), atol=1e-4)
    assert (uv >= 19.99).all() and (uv < 60).all()


def test_side_sampler_requires_vertical_support_and_is_order_independent():
    x, y = np.meshgrid(np.linspace(.19, .21, 17), np.linspace(-.01, .01, 17))
    flat = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, .03)))
    rng = np.random.default_rng(0)
    assert sample_side_grasps(rng.permutation(flat)) == []
    face = flat[:, [2, 1, 0]]
    face[:, 0] += .17
    first, second = (sample_side_grasps(points) for points in (face, rng.permutation(face)))
    assert first
    np.testing.assert_allclose([g.position_base for g in first], [g.position_base for g in second])
    np.testing.assert_allclose([g.width_m for g in first], [g.width_m for g in second])


def test_ros_capture_spins_its_private_context(monkeypatch):
    events = []
    context = object()
    node = NS(destroy_node=lambda: events.append("destroy"))
    rclpy = NS(
        init=lambda **kw: events.append(("init", kw["context"])),
        create_node=lambda name, **kw: node,
        try_shutdown=lambda **kw: events.append(("shutdown", kw["context"])),
    )

    class Synchronizer:
        def __init__(self, subscribers, queue_size, slop):
            assert len(subscribers) == 3

        def registerCallback(self, callback):
            self.callback = callback
            executors["callback"] = callback

    executors = {}

    def create_executor(*, context):
        events.append(("executor", context))
        return NS(
            add_node=lambda node: None,
            spin_once=lambda **kw: executors["callback"](1, 2, 3),
            shutdown=lambda: events.append("executor shutdown"),
        )

    modules = {
        "rclpy": rclpy,
        "rclpy.context": NS(Context=lambda: context),
        "rclpy.executors": NS(SingleThreadedExecutor=create_executor),
        "rclpy.qos": NS(qos_profile_sensor_data=object()),
        "message_filters": NS(ApproximateTimeSynchronizer=Synchronizer,
                              Subscriber=lambda *args, **kwargs: object()),
        "sensor_msgs.msg": NS(CameraInfo=object(), Image=object()),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr("ml_pipeline.ros_camera.decode_scene", lambda *args: args)
    assert capture_ros("pick mug") == ("pick mug", None, 1, 2, 3)
    assert events == [("init", context), ("executor", context),
                      "executor shutdown", "destroy", ("shutdown", context)]


def test_instruction_parser_gemini_strict_and_dotenv(tmp_path, monkeypatch):
    from ml_pipeline.perception.instruction_parser import InstructionParser

    calls = {}

    class FakeClient:
        def __init__(self, *, api_key, http_options):
            calls["api_key"] = api_key
            calls["timeout"] = http_options.timeout
            calls["retry"] = http_options.retry_options
            self.models = NS(generate_content=self._generate)

        def _generate(self, *, model, contents, config):
            calls["model"] = model
            calls["contents"] = contents
            calls["mime"] = config.response_mime_type
            calls["temp"] = config.temperature
            assert "target_part" in config.system_instruction
            return NS(text=json.dumps({
                "target_object_description": "white mug",
                "action": "pick",
                "target_part": "handle",
                "avoid_part": "rim",
                "constraints": ["upright"],
                "priority": 2,
            }))

    monkeypatch.setattr("google.genai.Client", FakeClient)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)

    env_file = tmp_path / ".env"
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        InstructionParser(strict=True, env_path=env_file).parse("pick up the white mug by the handle")

    fallback = InstructionParser(strict=False, env_path=env_file).parse("pick up the white mug")
    assert fallback.action == "grasp" and "fallback_parsing" in fallback.constraints

    env_file.write_text("GEMINI_API_KEY=test-key-from-env\n", encoding="utf-8")
    parsed = InstructionParser(strict=True, env_path=env_file).parse("pick up the white mug by the handle")
    assert calls["api_key"] == "test-key-from-env"
    assert calls["model"] == integration.MODEL_RECIPE["parser"] == "gemini-3.5-flash-lite"
    assert calls["timeout"] == 60000
    assert calls["retry"].attempts == 2 and 504 in calls["retry"].http_status_codes
    assert calls["mime"] == "application/json"
    assert calls["temp"] == 0.0
    assert parsed.target_object_description == "white mug"
    assert parsed.target_part == "handle"
    assert parsed.avoid_part == "rim"
    assert parsed.constraints == ["upright"]
    assert parsed.priority == 2


def test_disambiguate_constraints_and_collision_filtering(scene, monkeypatch):
    from ml_pipeline.perception.instruction_parser import InstructionParser
    from ml_pipeline.robot_pipeline import filter_grasps

    class FakeClient:
        def __init__(self, *, api_key, http_options):
            self.models = NS(generate_content=self._generate)

        def _generate(self, *, model, contents, config):
            return NS(text=json.dumps({"reasoning": "box 1 is on the right", "selected_index": 1}))

    monkeypatch.setattr("google.genai.Client", FakeClient)
    parser = InstructionParser(strict=True, api_key="dummy-key")
    detections = [
        {"bbox": [5, 5, 25, 25], "label": "mug", "confidence": 0.95},
        {"bbox": [20, 20, 60, 60], "label": "mug", "confidence": 0.80},
    ]
    assert parser.disambiguate(scene.rgb, "pick the mug on the right", detections) == 1

    # Verify RobotPipeline uses disambiguate + upright/fragile constraints
    proposals = [
        GraspCandidate(np.array([.2, 0, .05]), np.array([1., 0, 0]), .02, roll_rad=np.pi / 4, g_geometric=.9),
        GraspCandidate(np.array([.2, 0, .05]), np.array([1., 0, 0]), .02, roll_rad=0.0, g_geometric=.7),
    ]
    pipeline = make_pipeline(
        parser=NS(
            parse=lambda _: ParsedTask("mug", "pick", constraints=["upright", "fragile"]),
            disambiguate=lambda rgb, inst, dets: 1,
        ),
        detector=NS(detect=lambda *_: detections),
        sampler=lambda _: proposals,
    )
    result, info = pipeline.run(scene, DecisionConfig(threshold=.5))
    assert result.accepted
    assert len(info.candidate_detections) == 2
    assert info.detection.bbox_xyxy == (20.0, 20.0, 60.0, 60.0)
    assert result.best is proposals[1]
    assert "roll exceeds upright constraint" in info.rejections
    assert result.constraints == ["upright", "fragile"]
    assert result.grip_effort_scale == 0.5

    # Verify obstacle collision filtering rejects obstructed approach corridor
    clear_cand = GraspCandidate(np.array([.2, 0, .05]), np.array([1., 0, 0]), .02, g_geometric=.8)
    blocked_cand = GraspCandidate(np.array([.2, .05, .05]), np.array([.2, .05, 0]) / np.linalg.norm([.2, .05, 0]), .02, g_geometric=.9)
    obstacles = np.array([[.175, .044, .05]])  # 0.025m behind blocked_cand along approach
    feasible, rejections = filter_grasps([clear_cand, blocked_cand], obstacle_points_base=obstacles)
    assert feasible == [clear_cand]
    assert rejections == ["grasp collides with surrounding scene"]
