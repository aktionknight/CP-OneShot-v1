"""Capture and persist a single aligned observation independently of inference."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from ml_pipeline.contracts import SceneInput


def validate_scene(scene: SceneInput) -> None:
    if scene.rgb.dtype != np.uint8 or scene.rgb.ndim != 3 or scene.rgb.shape[2] != 3:
        raise ValueError("Expected H×W×3 uint8 BGR colour")
    if scene.depth.dtype != np.float32 or scene.depth.shape != scene.rgb.shape[:2]:
        raise ValueError("Expected aligned H×W float32 depth in metres")
    if not scene.depth.size or np.any(~np.isnan(scene.depth) & (
        ~np.isfinite(scene.depth) | (scene.depth <= 0)
    )):
        raise ValueError("Mark invalid depth as NaN")
    if np.any(scene.depth > 20):
        raise ValueError("Depth looks like millimetres; expected metres")
    if (scene.K.shape != (3, 3) or not np.isfinite(scene.K).all()
            or np.any(scene.K.diagonal()[:2] <= 0)
            or not np.allclose(scene.K[2], [0, 0, 1])
            or not np.allclose([scene.K[0, 1], scene.K[1, 0]], 0)):
        raise ValueError("Invalid camera intrinsics")
    if scene.dist.shape != (5,) or not np.isfinite(scene.dist).all():
        raise ValueError("Expected five finite distortion coefficients")
    if not scene.frame_id or not np.isfinite(scene.stamp):
        raise ValueError("Expected a frame ID and finite timestamp")
    t = scene.T_base_cam
    if t is not None:
        if t.shape != (4, 4) or not np.isfinite(t).all():
            raise ValueError("Expected a finite 4×4 camera-to-base transform")
        r = t[:3, :3]
        if (not np.allclose(t[3], [0, 0, 0, 1])
                or not np.allclose(r.T @ r, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(r), 1, atol=1e-5)):
            raise ValueError("Camera-to-base transform must be rigid")


def save_scene(scene: SceneInput, directory: Path) -> None:
    validate_scene(scene)
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "K": scene.K.tolist(), "dist": scene.dist.tolist(),
        "T_base_cam": scene.T_base_cam.tolist() if scene.calibrated() else None,
        "frame_id": scene.frame_id, "stamp": scene.stamp,
        "instruction": scene.instruction,
    }
    with TemporaryDirectory(dir=directory.parent) as scratch:
        bundle = Path(scratch) / "bundle"
        bundle.mkdir()
        Image.fromarray(scene.rgb[..., ::-1]).save(bundle / "rgb.png")
        np.save(bundle / "depth.npy", scene.depth, allow_pickle=False)
        (bundle / "K.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        bundle.rename(directory)


def load_scene(directory: Path, instruction: str | None = None) -> SceneInput:
    directory = Path(directory)
    metadata = json.loads((directory / "K.json").read_text(encoding="utf-8-sig"))
    with Image.open(directory / "rgb.png") as image:
        bgr = np.asarray(image.convert("RGB"))[..., ::-1].copy()
    transform = metadata.get("T_base_cam")
    scene = SceneInput(
        instruction if instruction is not None else metadata["instruction"],
        bgr, np.load(directory / "depth.npy", allow_pickle=False),
        np.asarray(metadata["K"], dtype=float), np.asarray(metadata["dist"], dtype=float),
        None if transform is None else np.asarray(transform, dtype=float),
        metadata["frame_id"], metadata["stamp"],
    )
    validate_scene(scene)
    return scene


def rectify_modified_brown(bgr, depth, k, dist):
    import cv2

    v, u = np.indices(depth.shape, dtype=np.float32)
    x, y = (u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1]
    r2 = x*x + y*y
    k1, k2, p1, p2, k3 = dist
    radial = 1 + r2 * (k1 + r2 * (k2 + r2*k3))
    # Librealsense's modified model applies tangential terms after radial scaling.
    x, y = x * radial, y * radial
    dx = x + 2*p1*x*y + p2*(r2 + 2*x*x)
    dy = y + 2*p2*x*y + p1*(r2 + 2*y*y)
    map_x = (dx * k[0, 0] + k[0, 2]).astype(np.float32)
    map_y = (dy * k[1, 1] + k[1, 2]).astype(np.float32)
    return (
        cv2.remap(bgr, map_x, map_y, cv2.INTER_LINEAR),
        cv2.remap(depth, map_x, map_y, cv2.INTER_NEAREST, borderValue=float("nan")),
    )


def capture_realsense(instruction: str, transform: np.ndarray | None = None) -> SceneInput:
    """Capture one D455 observation. The timestamp uses the camera clock domain."""
    import pyrealsense2 as rs

    pipe, config = rs.pipeline(), rs.config()
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)
    profile = pipe.start(config)
    try:
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        align = rs.align(rs.stream.color)
        for _ in range(15):
            frames = pipe.wait_for_frames()
        aligned = align.process(frames)
        colour, depth = aligned.get_color_frame(), aligned.get_depth_frame()
        if not colour or not depth:
            raise RuntimeError("RealSense did not return aligned colour and depth")
        intr = colour.profile.as_video_stream_profile().get_intrinsics()
        if intr.model not in (rs.distortion.none, rs.distortion.brown_conrady,
                              rs.distortion.modified_brown_conrady):
            raise ValueError(f"Unsupported colour lens distortion model: {intr.model}")
        k = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]])
        depth_m = np.asanyarray(depth.get_data()).astype(np.float32) * scale
        depth_m[depth_m == 0] = np.nan
        bgr = np.asanyarray(colour.get_data()).copy()
        dist = np.asarray(intr.coeffs, dtype=float)
        if intr.model == rs.distortion.modified_brown_conrady:
            if dist.any():
                bgr, depth_m = rectify_modified_brown(bgr, depth_m, k, dist)
            dist = np.zeros(5)
        elif intr.model == rs.distortion.none:
            dist = np.zeros(5)
        scene = SceneInput(
            instruction, bgr, depth_m, k, dist, transform,
            stamp=colour.get_timestamp() / 1000.0,
        )
        validate_scene(scene)
        return scene
    finally:
        pipe.stop()
