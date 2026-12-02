"""LangGrasp -- the interface between the perception/ML side and the robot.

Everything here is either (a) a measured property of the physical arm or
(b) a data structure both sides agree on. Nothing here does perception.

MEASURED 2026-12-02 on the actual hardware. Where a number was previously a
guess it now carries the measurement that replaced it, because two of those
guesses were wrong by enough to silently break the pipeline.

Frames
------
base_link   robot base. +x forward, +y left, +z up. All planning happens here.
camera      RealSense D455 colour optical frame. +z out of the lens.
            Fixed in space (eye-to-hand). Moving it voids the calibration.

The transform between them is T_base_cam, from hand-eye calibration:
    p_base = T_base_cam @ p_camera
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------
# PLATFORM CONSTANTS -- measured, not assumed
# --------------------------------------------------------------------------

REACH_MAX_M = 0.31          # furthest the gripper reaches from base origin
REACH_MIN_M = 0.08          # inside this the arm folds into itself

# The arm is 5-DoF with coplanar pitch joints. Consequences the ML side
# MUST respect, because no amount of good perception works around them:
#   * approach AZIMUTH is not selectable -- it is fixed by where the object
#     is. You cannot choose to come at a cup from its left.
#   * top-down grasping is impossible. Approaches are near-horizontal.
APPROACH_ELEVATION_MAX_DEG = 15.0

# Gripper, measured 2026-12-02. The jaw is a lever, so opening is NOT linear
# in joint angle -- interpolate through the table, never fit a line.
# PREVIOUS VALUE WAS 0.045 m, a guess, and it was wrong by 3x: the filter
# was rejecting most graspable objects on the table.
GRIPPER_CALIB_RAD = [-1.55, -1.00, -0.50, 0.00, 0.25, 0.50]
GRIPPER_CALIB_WIDTH = [0.000, 0.048, 0.090, 0.120, 0.130, 0.145]
GRIPPER_WIDTH_MIN_M = 0.000
GRIPPER_WIDTH_MAX_M = 0.145
GRIPPER_CLOSED_RAD = -1.55
GRIPPER_OPEN_RAD = 0.50

# Hand-eye calibration accuracy, measured end-to-end by recovering the
# marker-on-gripper offset from every sample independently.
CALIBRATION_ACCURACY_M = 0.0026     # 2.6 mm median, 4.7 mm worst case

# Leave the object this much clearance; below it the calibration error
# dominates and the grasp is a coin flip.
POSITION_TOLERANCE_M = 0.005

JOINT_NAMES = ["Shoulder_Rotation", "Shoulder_Pitch", "Elbow",
               "Wrist_Pitch", "Wrist_Roll"]
JOINT_LIMITS = {                      # radians, from the URDF
    "Shoulder_Rotation": (-1.96, 1.96),
    "Shoulder_Pitch": (-1.745, 1.745),
    "Elbow": (-1.5, 1.5),
    "Wrist_Pitch": (-1.658, 1.658),
    "Wrist_Roll": (-2.75, 2.75),
}

BASE_FRAME = "base_link"
CAMERA_FRAME = "camera_color_optical_frame"
HANDEYE_PATH = "~/.ros/so_arm_handeye.json"


# --------------------------------------------------------------------------
# CALIBRATION
# --------------------------------------------------------------------------

def load_handeye(path: str = HANDEYE_PATH) -> np.ndarray:
    """Return T_base_cam (4x4). Raises if absent -- never silently guess."""
    p = os.path.expanduser(path)
    if not os.path.exists(p):
        raise FileNotFoundError(
            f"No hand-eye calibration at {p}. Run calib_sweep.py on the robot. "
            "Do NOT substitute an approximate transform; a wrong one produces "
            "confident grasps at the wrong place.")
    with open(p, encoding="utf-8-sig") as stream:
        data = json.load(stream)
    if data.get("base_frame", BASE_FRAME) != BASE_FRAME:
        raise ValueError(f"Hand-eye calibration must use {BASE_FRAME}")
    T = np.array(data["T_base_cam"], dtype=float)
    if T.shape != (4, 4):
        raise ValueError(f"T_base_cam has shape {T.shape}, expected (4,4)")
    R = T[:3, :3]
    if (not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1])
            or not np.allclose(R @ R.T, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(R), 1, atol=1e-5)):
        raise ValueError("T_base_cam must be a finite rigid transform")
    return T


def camera_to_base(points_cam: np.ndarray, T_base_cam: np.ndarray) -> np.ndarray:
    """(N,3) camera-frame points -> (N,3) base-frame points."""
    p = np.atleast_2d(np.asarray(points_cam, dtype=float))
    if p.shape[1] != 3:
        raise ValueError(f"expected (N,3), got {p.shape}")
    h = np.hstack([p, np.ones((len(p), 1))])
    return (T_base_cam @ h.T).T[:, :3]


def deproject(u: float, v: float, z: float, K: np.ndarray) -> np.ndarray:
    """Pixel + depth -> 3D point in the CAMERA frame, metres."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    return np.array([(u - cx) * z / fx, (v - cy) * z / fy, z], dtype=float)


# --------------------------------------------------------------------------
# INPUTS
# --------------------------------------------------------------------------

@dataclass
class SceneInput:
    """One synchronised RGB-D observation. Built by the robot side."""
    rgb: np.ndarray                    # (H,W,3) uint8, BGR
    depth: np.ndarray                  # (H,W) float32, METRES, NaN where invalid
    K: np.ndarray                      # (3,3) colour intrinsics
    dist: np.ndarray                   # (5,) distortion
    T_base_cam: Optional[np.ndarray] = None   # 4x4; None until calibrated
    stamp: float = 0.0

    def validate(self) -> None:
        if self.rgb.ndim != 3 or self.rgb.shape[2] != 3:
            raise ValueError(f"rgb must be (H,W,3), got {self.rgb.shape}")
        if self.rgb.dtype != np.uint8:
            raise ValueError(f"rgb must be uint8, got {self.rgb.dtype}")
        if self.depth.shape != self.rgb.shape[:2]:
            raise ValueError(
                f"depth {self.depth.shape} does not match rgb {self.rgb.shape[:2]} "
                "-- use the ALIGNED depth topic, not the raw one")
        if np.nanmax(self.depth) > 20.0:
            raise ValueError(
                "depth looks like millimetres; this contract expects METRES")


@dataclass
class ParsedTask:
    """The language instruction, after parsing."""
    raw: str
    target_object: str                 # "mug"
    target_part: Optional[str] = None  # "handle", or None for whole-object
    constraints: List[str] = field(default_factory=list)
    avoid_part: Optional[str] = None

    def part_prompts(self) -> Tuple[str, str]:
        """A CONTRASTIVE pair for CLIP. Never score a single prompt in
        isolation -- raw CLIP similarities are not comparable across images,
        and the absolute value is meaningless. Score both and compare."""
        obj = self.target_object
        if self.avoid_part:
            positive = f"the {self.target_part} of the {obj}" if self.target_part else f"a {obj}"
            return positive, f"the {self.avoid_part} of the {obj}"
        if self.target_part:
            return (f"the {self.target_part} of the {obj}",
                    f"the body of the {obj}, not the {self.target_part}")
        return (f"a {obj}", f"not a {obj}")


@dataclass
class ObjectDetection:
    """One detected object. YOUR detector produces these."""
    label: str
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]
    mask: Optional[np.ndarray] = None       # (H,W) bool


# --------------------------------------------------------------------------
# OUTPUT
# --------------------------------------------------------------------------

@dataclass
class GraspCandidate:
    """A proposed grasp, in the ROBOT BASE frame.

    Deliberately NOT a quaternion. The arm is 5-DoF: you do not get to pick
    a full orientation, and expressing one invites proposals the arm cannot
    reach. Give the approach direction and the roll about it; the robot side
    resolves the rest.
    """
    position_base: np.ndarray          # (3,) grasp centre, base frame, metres
    approach_base: np.ndarray          # (3,) unit vector, gripper travel dir
    width_m: float                     # jaw opening to pre-set
    roll_rad: float = 0.0              # rotation about the approach axis
    geometric_score: float = 0.0       # 0..1, your grasp quality
    semantic_score: float = 0.0        # 0..1, AFTER normalise_semantic()
    total_score: float = 0.0           # filled by score_candidates()
    source: str = ""

    def reach_radius(self) -> float:
        return float(np.linalg.norm(self.position_base[:2]))

    def approach_elevation_deg(self) -> float:
        a = self.approach_base / (np.linalg.norm(self.approach_base) + 1e-12)
        return float(np.degrees(np.arcsin(np.clip(abs(a[2]), -1.0, 1.0))))

    def platform_filter(self) -> Tuple[bool, str]:
        """Reject what this arm physically cannot do. Call it BEFORE scoring;
        a brilliantly-scored unreachable grasp wastes the whole cycle."""
        r = self.reach_radius()
        if r > REACH_MAX_M:
            return False, f"out of reach: {r:.3f} m > {REACH_MAX_M} m"
        if r < REACH_MIN_M:
            return False, f"too close to base: {r:.3f} m < {REACH_MIN_M} m"
        el = self.approach_elevation_deg()
        if el > APPROACH_ELEVATION_MAX_DEG:
            return False, (f"approach {el:.1f} deg above horizontal; this arm "
                           f"cannot exceed {APPROACH_ELEVATION_MAX_DEG} deg "
                           "(no top-down grasps)")
        if not (GRIPPER_WIDTH_MIN_M <= self.width_m <= GRIPPER_WIDTH_MAX_M):
            return False, (f"width {self.width_m:.3f} m outside "
                           f"[{GRIPPER_WIDTH_MIN_M}, {GRIPPER_WIDTH_MAX_M}]")
        return True, "ok"


@dataclass
class DecisionResult:
    """What the pipeline hands back. `execute` False means DO NOT MOVE."""
    execute: bool
    reason: str
    best: Optional[GraspCandidate] = None
    ranked: List[GraspCandidate] = field(default_factory=list)
    n_raw: int = 0
    n_after_filter: int = 0
    confidence: float = 0.0


# --------------------------------------------------------------------------
# SCORING
# --------------------------------------------------------------------------

def normalise_semantic(values: Sequence[float]) -> np.ndarray:
    """Map raw CLIP similarities onto a usable 0..1 scale.

    THIS STEP IS NOT OPTIONAL. Raw CLIP cosine similarities for a candidate
    set typically span something like 0.21-0.27. Combined naively with a
    geometric score spanning 0.2-0.9, the semantic term cannot change the
    argmax -- the pipeline silently degrades to pure geometry and the
    language input does nothing at all.

    Standardise within the candidate set, then squash. Scale-free, so it
    works whatever range the model happens to produce.
    """
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return v
    if v.size == 1:
        return np.array([0.5])
    z = (v - v.mean()) / (v.std() + 1e-9)
    return 1.0 / (1.0 + np.exp(-z))


def score_candidates(candidates: List[GraspCandidate],
                     alpha: float = 0.5, beta: float = 0.5) -> List[GraspCandidate]:
    """total = alpha*geometric + beta*semantic, ranked best first.

    Assumes semantic_score has already been through normalise_semantic().
    """
    if not candidates:
        return []
    for c in candidates:
        c.total_score = alpha * c.geometric_score + beta * c.semantic_score
    return sorted(candidates, key=lambda c: c.total_score, reverse=True)


def decide(candidates: List[GraspCandidate],
           threshold: float,
           instruction: str = "",
           alpha: float = 0.5, beta: float = 0.5,
           n_raw: int = 0) -> DecisionResult:
    """Confidence gate. Refusing is a valid, often correct, outcome.

    `threshold` must come from YOUR measured score distribution on a held-out
    set -- pick the value separating grasps that succeeded from ones that did
    not. A number chosen by intuition is not a confidence gate.
    """
    if not candidates:
        return DecisionResult(False, "no candidates survived the platform filter",
                              n_raw=n_raw, n_after_filter=0)
    ranked = score_candidates(candidates, alpha, beta)
    best = ranked[0]
    if best.total_score < threshold:
        return DecisionResult(
            False,
            f"best score {best.total_score:.3f} below threshold {threshold:.3f}"
            + (f" for '{instruction}'" if instruction else ""),
            best=best, ranked=ranked, n_raw=n_raw,
            n_after_filter=len(candidates), confidence=best.total_score)
    margin = best.total_score - (ranked[1].total_score if len(ranked) > 1 else 0.0)
    return DecisionResult(True, f"accepted (margin {margin:.3f})",
                          best=best, ranked=ranked, n_raw=n_raw,
                          n_after_filter=len(candidates),
                          confidence=best.total_score)


# --------------------------------------------------------------------------
# GRIPPER
# --------------------------------------------------------------------------

def gripper_rad_for_width(width_m: float) -> float:
    """Joint command that opens the jaw to `width_m` metres."""
    w = float(np.clip(width_m, GRIPPER_WIDTH_MIN_M, GRIPPER_WIDTH_MAX_M))
    return float(np.interp(w, GRIPPER_CALIB_WIDTH, GRIPPER_CALIB_RAD))


def gripper_width_for_rad(rad: float) -> float:
    """Inverse: the opening produced by a joint command."""
    return float(np.interp(rad, GRIPPER_CALIB_RAD, GRIPPER_CALIB_WIDTH))


def grasp_preshape_rad(object_width_m: float, clearance_m: float = 0.015) -> float:
    """Open this much before approaching: object width plus clearance."""
    return gripper_rad_for_width(object_width_m + clearance_m)
