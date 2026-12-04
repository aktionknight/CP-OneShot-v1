"""Shared inference for calibrated capture and replay, independent of ROS."""

from dataclasses import dataclass, field, replace
from time import perf_counter

import numpy as np

from ml_pipeline.contracts import (
    DecisionResult, GraspCandidate, ObjectDetection, ParsedTask, SceneInput,
    decide, score_candidates,
)
from ml_pipeline.grasp.grasp_generator import generate_grasps
from ml_pipeline.grasp.side_sampler import sample_side_grasps
from ml_pipeline.interfaces import ParsedTask as DetectorTask
from ml_pipeline.perception.detector import GroundingDINODetector
from ml_pipeline.perception.instruction_parser import DEFAULT_GEMINI_MODEL, InstructionParser
from ml_pipeline.perception.sam2 import SAM2BoxSegmenter
from ml_pipeline.perception.vision_language_models import CLIPModel
from ml_pipeline.scene.pointcloud_utils import preprocess_pointcloud, rgbd_to_pointcloud
from ml_pipeline.scene.pose_estimator import estimate_pose
from ml_pipeline.scene_io import validate_scene


MODEL_RECIPE = {
    "parser": DEFAULT_GEMINI_MODEL,
    "detector": "IDEA-Research/grounding-dino-tiny",
    "segmenter": "facebook/sam2.1-hiera-tiny",
    "scorer": "openai/clip-vit-base-patch32",
    "geometry": "so-arm100-measured-2026-12-02",
    "grounding": "verified-instance-and-part-mask-contrastive-v2",
}


@dataclass(frozen=True)
class DecisionConfig:
    alpha: float = 0.5
    beta: float = 0.5
    threshold: float | None = None

    def __post_init__(self):
        if (not np.isfinite([self.alpha, self.beta]).all()
                or min(self.alpha, self.beta) < 0
                or not np.isclose(self.alpha + self.beta, 1)):
            raise ValueError("Expected nonnegative weights summing to one")
        if self.threshold is not None and not 0 <= self.threshold <= 1:
            raise ValueError("Expected a calibrated threshold in [0, 1]")


@dataclass
class SceneDiagnostics:
    frame_id: str
    stamp: float
    calibrated: bool
    task: ParsedTask | None = None
    detection: ObjectDetection | None = None
    candidate_detections: list[dict] = field(default_factory=list)
    camera_candidates: list[dict] = field(default_factory=list)
    ranked: list[GraspCandidate] = field(default_factory=list)
    rejections: list[str] = field(default_factory=list)


def reconstruct(scene, rgb, mask, voxel_size=0.003):
    mask = mask & (scene.depth > 0.05) & (scene.depth < 2.0)
    if not scene.dist.any():
        points, _ = rgbd_to_pointcloud(rgb, scene.depth, scene.K, mask)
    else:
        import cv2

        y, x = np.nonzero(mask)
        if not len(x):
            return np.empty((0, 3))
        pixels = np.column_stack((x, y)).astype(float)
        xy = cv2.undistortPoints(pixels, scene.K, scene.dist).reshape(-1, 2)
        points = np.column_stack((xy, np.ones(len(x)))) * scene.depth[y, x, None]
    return preprocess_pointcloud(points, voxel_size=voxel_size)


def project_pixel(point_cam, scene):
    if point_cam[2] <= 0:
        raise ValueError("Grasp contact projects behind the camera")
    if scene.dist.any():
        import cv2

        uv, _ = cv2.projectPoints(point_cam.reshape(1, 3), np.zeros(3), np.zeros(3),
                                  scene.K, scene.dist)
        return uv.reshape(2)
    homogeneous = scene.K @ point_cam
    return homogeneous[:2] / homogeneous[2]


def grasp_patch(grasp, scene, rgb, detection):
    x0, y0, x1, y1 = detection.bbox_xyxy
    half = max(4, round(max(x1 - x0, y1 - y0) * 0.18))
    height, width = rgb.shape[:2]
    rotation = scene.T_base_cam[:3, :3]
    offset = scene.T_base_cam[:3, 3]
    point_cam = rotation.T @ (grasp.position_base - offset)
    uv = project_pixel(point_cam, scene)
    x, y = np.rint(uv).astype(int)
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError("Projected grasp contact is outside the colour image")
    local = scene.depth[max(0, y-2):y+3, max(0, x-2):x+3]
    support = detection.mask[max(0, y-2):y+3, max(0, x-2):x+3]
    valid = local[np.isfinite(local) & support]
    if valid.size == 0 or abs(float(np.median(valid)) - point_cam[2]) > 0.03:
        raise ValueError("Projected grasp contact has no consistent target depth")
    return rgb[max(0, y-half):y+half+1, max(0, x-half):x+half+1], tuple(map(float, uv))


def rank_grasps(candidates, scene, rgb, task, detection, clip, config):
    for grasp in candidates:
        grasp.g_semantic_raw = 0.0
        grasp.patch_uv = None
    positive, negative = task.part_prompts()
    if not config.beta:
        return score_candidates(candidates, config.alpha, config.beta), []
    target, avoid = clip.encode_text(positive), clip.encode_text(negative)
    scorable, rejected = [], []
    for grasp in candidates:
        try:
            patch, uv = grasp_patch(grasp, scene, rgb, detection)
        except ValueError as exc:
            rejected.append(str(exc))
            continue
        features = clip.encode_image(patch)
        margin = clip.compute_similarity(features, target) - clip.compute_similarity(features, avoid)
        if not np.isfinite(margin):
            raise ValueError("CLIP produced a nonfinite similarity margin")
        grasp.g_semantic_raw = float(margin)
        grasp.patch_uv = uv
        scorable.append(grasp)
    return score_candidates(scorable, config.alpha, config.beta), rejected


def shortlist(detections, shape):
    height, width = shape[:2]
    valid = []
    for detection in detections:
        try:
            box = np.asarray(detection["bbox"], dtype=float)
            score = float(detection["confidence"])
        except (KeyError, TypeError, ValueError):
            continue
        if box.shape != (4,) or not np.isfinite(box).all() or not 0 <= score <= 1:
            continue
        x0, y0, x1, y1 = np.clip(box, 0, [width, height, width, height])
        if x0 < x1 and y0 < y1:
            valid.append({**detection, "bbox": tuple(map(float, (x0, y0, x1, y1))), "confidence": score})
    unique = []
    for detection in sorted(valid, key=lambda d: d["confidence"], reverse=True):
        box = np.array(detection["bbox"])
        area = np.prod(box[2:] - box[:2])
        for previous in unique:
            other = np.array(previous["bbox"])
            overlap = np.prod(np.maximum(0, np.minimum(box[2:], other[2:]) - np.maximum(box[:2], other[:2])))
            if overlap >= 0.8 * (area + np.prod(other[2:] - other[:2]) - overlap):
                break
        else:
            unique.append(detection)
        if len(unique) == 3:
            break
    return unique


def part_contact_matches(grasp, scene, object_mask, required, forbidden):
    up = np.array([0., 0., 1.])
    lateral = np.cross(up, grasp.approach_base)
    lateral /= np.linalg.norm(lateral)
    jaw = np.cos(grasp.roll_rad) * lateral + np.sin(grasp.roll_rad) * np.cross(grasp.approach_base, lateral)
    rotation = scene.T_base_cam[:3, :3]
    offset = scene.T_base_cam[:3, 3]
    height, width = object_mask.shape
    for sign in (-1, 1):
        contact = grasp.position_base + sign * grasp.width_m / 2 * jaw
        point = rotation.T @ (contact - offset)
        if point[2] <= 0:
            return False
        x, y = np.rint(project_pixel(point, scene)).astype(int)
        if not (0 <= x < width and 0 <= y < height and object_mask[y, x]):
            return False
        depth = scene.depth[y, x]
        if not np.isfinite(depth) or depth <= 0 or abs(depth - point[2]) > 0.015:
            return False
        if (required is not None and not required[y, x]) or (forbidden is not None and forbidden[y, x]):
            return False
    return True


def _has_keyword(constraints, keywords):
    joined = " ".join(str(c).lower() for c in constraints)
    return any(word in joined for word in keywords)


def _collides_with_scene(grasp, obstacle_points_base, clearance_m=0.018):
    if obstacle_points_base is None or len(obstacle_points_base) == 0:
        return False
    for step in (0.0, 0.025, 0.05):
        probe = grasp.position_base - step * grasp.approach_base
        dists_sq = np.sum((obstacle_points_base - probe) ** 2, axis=1)
        if np.any(dists_sq < clearance_m ** 2):
            return True
    return False


def filter_grasps(candidates, constraints=(), obstacle_points_base=None, *, platform_limits=None):
    upright = _has_keyword(constraints, ("upright", "level", "vertical"))
    max_upright_roll = np.deg2rad(20.0)
    feasible, rejected = [], []
    for grasp in candidates:
        values = np.r_[grasp.position_base, grasp.approach_base, grasp.width_m,
                       grasp.roll_rad, grasp.g_geometric]
        if (not np.isfinite(values).all()
                or not np.isclose(np.linalg.norm(grasp.approach_base), 1)
                or not 0 <= grasp.g_geometric <= 1):
            grasp.reachable, grasp.reject_reason = False, "invalid candidate geometry"
        else:
            grasp.reachable, grasp.reject_reason = grasp.platform_filter(**(platform_limits or {}))
            x, y = grasp.position_base[:2]
            ax, ay = grasp.approach_base[:2]
            if grasp.reachable and (not np.isclose(x * ay - y * ax, 0, atol=1e-5) or x * ax + y * ay <= 0):
                grasp.reachable, grasp.reject_reason = False, "approach leaves the shoulder plane"
            elif grasp.reachable and upright and abs(grasp.roll_rad) > max_upright_roll:
                grasp.reachable, grasp.reject_reason = False, "roll exceeds upright constraint"
            elif grasp.reachable and _collides_with_scene(grasp, obstacle_points_base):
                grasp.reachable, grasp.reject_reason = False, "grasp collides with surrounding scene"
        if grasp.reachable:
            feasible.append(grasp)
        else:
            rejected.append(grasp.reject_reason)
    return feasible, rejected


class RobotPipeline:
    def __init__(self, *, parser=None, detector=None, segmenter=None, clip=None,
                 sampler=sample_side_grasps, pose_estimator=estimate_pose, platform_limits=None):
        self.parser = parser if parser is not None else InstructionParser(MODEL_RECIPE["parser"], strict=True)
        self.detector = detector if detector is not None else GroundingDINODetector(MODEL_RECIPE["detector"], strict=True)
        self.segmenter = segmenter if segmenter is not None else SAM2BoxSegmenter(MODEL_RECIPE["segmenter"])
        self.clip = clip if clip is not None else CLIPModel(MODEL_RECIPE["scorer"], strict=True)
        self.sampler = sampler
        self.platform_limits = platform_limits
        self.pose_estimator = pose_estimator

    def localize_part(self, scene, rgb, parsed, target, part):
        query = replace(parsed, target_object_description=f"{part} of a {parsed.target_object_description}")
        detections = shortlist(self.detector.detect(rgb, query), rgb.shape)
        for detection in detections:
            x0, y0, x1, y1 = detection["bbox"]
            region = np.s_[int(y0):int(np.ceil(y1)), int(x0):int(np.ceil(x1))]
            if not target.mask[region].any():
                continue
            masks = self.segmenter.segment(rgb, [list(detection["bbox"])], scene.depth)
            if not masks:
                continue
            mask = np.asarray(masks[0], dtype=bool)
            if mask.shape != target.mask.shape or not mask.any():
                continue
            inside = mask & target.mask
            if inside.sum() < 0.8 * mask.sum() or np.array_equal(inside, target.mask):
                continue
            localized = np.zeros_like(inside)
            localized[region] = inside[region]
            if localized.any():
                return localized
        raise ValueError(f"Could not localize part '{part}' on selected object")

    def run(self, scene: SceneInput, config: DecisionConfig = DecisionConfig(), *,
            task: ParsedTask | None = None):
        validate_scene(scene)
        rgb = scene.rgb[..., ::-1].copy()
        diagnostics = SceneDiagnostics(scene.frame_id, scene.stamp, scene.calibrated())
        timings = {}
        n_raw = 0
        threshold = config.threshold if config.threshold is not None else 1.0

        def stage(name, operation, *args, **kwargs):
            start = perf_counter()
            try:
                return operation(*args, **kwargs)
            finally:
                timings[name] = (perf_counter() - start) * 1000

        def finish(reason=None, ranked=None, feasible_count=0):
            result = stage("decide", decide, ranked or [], threshold, scene.instruction,
                           config.alpha, config.beta, n_raw)
            if reason is not None:
                result.accepted, result.reason = False, reason
            if diagnostics.task is not None:
                result.constraints = list(diagnostics.task.constraints)
                if _has_keyword(result.constraints, ("fragile", "careful", "gentle", "delicate")):
                    result.grip_effort_scale = 0.5
            result.n_candidates_feasible = feasible_count
            result.timings_ms = timings
            return result, diagnostics

        try:
            if task is None:
                parsed = stage("parse", self.parser.parse, scene.instruction)
                task = ParsedTask(scene.instruction, parsed.target_object_description, parsed.action,
                                  parsed.target_part, parsed.avoid_part, parsed.constraints)
            else:
                parsed = DetectorTask(task.target_object, task.action, task.constraints,
                                      target_part=task.target_part, avoid_part=task.avoid_part)
            diagnostics.task = task
            if task.action.lower().strip() not in {"pick", "grasp", "pick up"}:
                return finish(f"Unsupported pick action: {task.action}")
            detections = stage("detect", self.detector.detect, rgb, parsed)
            if not detections:
                return finish("No target object detected")
            valid_detections = shortlist(detections, rgb.shape)
            if not valid_detections:
                return finish("Invalid target bounding box")
            diagnostics.candidate_detections = valid_detections
            selected = valid_detections[0]
            if hasattr(self.parser, "disambiguate"):
                choice = stage("disambiguate", self.parser.disambiguate, rgb, scene.instruction, valid_detections)
                if choice == -1:
                    return finish("Target object did not match any detected candidate")
                selected = valid_detections[choice]
            box = selected["bbox"]
            target = ObjectDetection(selected["label"], box, float(selected["confidence"]))
            diagnostics.detection = target
            masks = stage("segment", self.segmenter.segment, rgb, [list(box)], scene.depth)
            if not masks:
                return finish("No target segmentation mask")
            target.mask = np.asarray(masks[0], dtype=bool)
            if target.mask.shape != scene.depth.shape or not target.mask.any():
                return finish("Empty or invalid target segmentation mask")
            valid_depth = target.mask & (scene.depth > 0.05) & (scene.depth < 2.0)
            if np.count_nonzero(valid_depth) < 50:
                return finish("Too few valid target depth pixels (minimum 50)")
            target.points_cam = stage("cloud", reconstruct, scene, rgb, target.mask)
            if len(target.points_cam) < 5:
                return finish("Too few valid target depth points")
            if self.pose_estimator is not None:
                target.pose_cam = stage("pose", self.pose_estimator, target.points_cam)

            if not scene.calibrated():
                camera = stage("generate_camera", generate_grasps, target.points_cam)
                n_raw = len(camera)
                diagnostics.camera_candidates = [
                    {"position_cam": list(map(float, g.grasp_pose[:3, 3])),
                     "approach_cam": list(map(float, g.grasp_pose[:3, 2])),
                     "width_m": g.gripper_width, "g_geometric": g.g_geometric}
                    for g in camera
                ]
                return finish("Missing camera-to-base hand-eye calibration")

            points_base = (target.points_cam @ scene.T_base_cam[:3, :3].T
                           + scene.T_base_cam[:3, 3])
            obstacle_cam = reconstruct(scene, rgb, ~target.mask, voxel_size=0.01)
            obstacle_base = (
                obstacle_cam @ scene.T_base_cam[:3, :3].T + scene.T_base_cam[:3, 3]
                if len(obstacle_cam) else None
            )
            proposals = stage("generate", self.sampler, points_base)
            n_raw = len(proposals)
            feasible, diagnostics.rejections = stage(
                "filter", filter_grasps, proposals, task.constraints, obstacle_base,
                platform_limits=self.platform_limits
            )
            if not feasible:
                return finish()
            if task.target_part or task.avoid_part:
                required = (stage("target_part", self.localize_part, scene, rgb, parsed, target, task.target_part)
                            if task.target_part else None)
                forbidden = (stage("avoid_part", self.localize_part, scene, rgb, parsed, target, task.avoid_part)
                             if task.avoid_part else None)
                compliant = [g for g in feasible if part_contact_matches(g, scene, target.mask, required, forbidden)]
                diagnostics.rejections.extend(["Unverified jaw contact or part constraint"] * (len(feasible) - len(compliant)))
                feasible = compliant
                if not feasible:
                    return finish("No grasp has two supported contacts satisfying part constraints")
        except Exception as exc:
            failed_stage = next(reversed(timings), "input")
            return finish(f"{failed_stage} failed: {exc}")

        try:
            diagnostics.ranked, unscorable = stage("score", rank_grasps, feasible, scene, rgb,
                                                   task, target, self.clip, config)
            diagnostics.rejections.extend(unscorable)
        except Exception as exc:
            return finish(f"score failed: {exc}", feasible_count=len(feasible))
        if not diagnostics.ranked:
            return finish("No feasible grasp has a scoreable target patch", feasible_count=len(feasible))
        if config.threshold is None:
            return finish("Missing calibrated score threshold", diagnostics.ranked, len(feasible))
        return finish(ranked=diagnostics.ranked, feasible_count=len(feasible))
