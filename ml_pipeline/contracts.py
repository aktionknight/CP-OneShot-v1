"""LangGrasp data contracts between the ML pipeline and the ROS 2 robot layer.

This file is the interface. The ML side imports it, fills these structures, and
writes DecisionResult as JSON. The robot side reads that JSON and executes.
Nothing else crosses the boundary, which is what lets the ML pipeline be
developed and tested with no robot attached.

Dependencies: numpy only. Deliberately no ROS, no torch, no OpenCV, so it can
be imported from either side.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SCHEMA_VERSION = "1.0"

# ===========================================================================
# PLATFORM LIMITS -- the ML side MUST filter against these before scoring.
# These are measured on the SO-ARM100, not guessed. See the report.
# ===========================================================================

REACH_MAX_M = 0.31            # measured: FK vs ruler, 31.2 cm model / 31.0 cm actual
REACH_MIN_M = 0.08            # inside this the arm folds into itself

# Achievable angle between the approach vector and the horizontal plane.
# Top-down (~90 deg) is UNREACHABLE ANYWHERE at working height. Measured by an
# exhaustive IK sweep: requesting top-down yields 87-95 deg from vertical, i.e.
# the gripper stays horizontal whatever you ask for.
APPROACH_ELEVATION_MAX_DEG = 15.0

# Gripper aperture: NOT YET MEASURED on hardware. Treat as unknown and refuse
# candidates wider than this until someone puts a caliper on it.
GRIPPER_WIDTH_MAX_M = 0.045   # PROVISIONAL -- verify before trusting
GRIPPER_WIDTH_MIN_M = 0.005

# Positional repeatability floor from backlash in printed links and hobby servos.
# There is no point in a grasp pose specified more precisely than this.
POSITION_TOLERANCE_M = 0.005


# ===========================================================================
# INPUT: what the robot layer hands the ML pipeline
# ===========================================================================

@dataclass
class SceneInput:
    """One RGB-D observation plus the instruction. Everything the pipeline gets."""

    instruction: str
    rgb: np.ndarray               # (H, W, 3) uint8, BGR (OpenCV convention)
    depth: np.ndarray             # (H, W) float32, METRES, NaN where invalid
    K: np.ndarray                 # (3, 3) float64 camera intrinsics
    dist: np.ndarray              # (5,) float64 distortion coefficients
    T_base_cam: Optional[np.ndarray] = None   # (4,4) camera -> robot base
    frame_id: str = "camera_color_optical_frame"
    stamp: float = 0.0

    def calibrated(self) -> bool:
        return self.T_base_cam is not None

    def to_base(self, p_cam: Sequence[float]) -> np.ndarray:
        """Camera-frame point (metres) -> robot base frame."""
        if self.T_base_cam is None:
            raise RuntimeError(
                "no hand-eye calibration loaded; a camera point cannot be "
                "expressed in base coordinates"
            )
        p = np.append(np.asarray(p_cam, dtype=np.float64).reshape(3), 1.0)
        return (self.T_base_cam @ p)[:3]


# ===========================================================================
# INTERMEDIATE: stages inside the pipeline
# ===========================================================================

@dataclass
class ParsedTask:
    """Agent 1 output. Note `target_part` -- the scorer needs it, see report."""

    raw_instruction: str
    target_object: str                       # "white mug"
    action: str = "pick"                     # pick | place | handover
    target_part: Optional[str] = None        # "handle"  <- drives the part prompt
    avoid_part: Optional[str] = None         # "blade"   <- the contrastive half
    constraints: List[str] = field(default_factory=list)   # upright, fragile, ...

    def part_prompts(self) -> Tuple[Optional[str], Optional[str]]:
        """The contrastive prompt pair for the semantic term.

        Returning (positive, negative) rather than the raw instruction is the
        single most important change to the scorer. See report section 5.
        """
        if self.target_part:
            pos = f"the {self.target_part} of a {self.target_object}"
            neg = (f"the {self.avoid_part} of a {self.target_object}"
                   if self.avoid_part else f"the body of a {self.target_object}")
            return pos, neg
        return None, None


@dataclass
class ObjectDetection:
    """Agent 2 output."""

    label: str
    bbox_xyxy: Tuple[float, float, float, float]
    detection_score: float
    mask: Optional[np.ndarray] = None            # (H, W) bool
    points_cam: Optional[np.ndarray] = None      # (N, 3) float64, camera frame
    pose_cam: Optional[np.ndarray] = None        # (4, 4), may be None


# ===========================================================================
# GRASP CANDIDATE -- note this is NOT a 6-DoF pose
# ===========================================================================

@dataclass
class GraspCandidate:
    """A grasp the 5-DoF arm can actually represent.

    A full 6-DoF pose is NOT executable: with five joints you get position,
    approach elevation and roll about the approach axis. The approach AZIMUTH
    is fixed by the target position (the three pitch joints are coplanar), so
    it is derived, never specified. Emitting a quaternion here would promise
    the robot layer something it cannot honour.
    """

    position_base: np.ndarray        # (3,) grasp centre, ROBOT BASE frame, metres
    approach_base: np.ndarray        # (3,) unit vector, direction of approach
    width_m: float                   # required jaw opening
    roll_rad: float = 0.0            # rotation about the approach axis

    g_geometric: float = 0.0         # from the grasp generator, [0, 1]
    g_semantic_raw: float = 0.0      # raw CLIP similarity or margin, UNNORMALISED
    g_semantic: float = 0.0          # normalised across the candidate set
    score: float = 0.0               # alpha*g_geometric + beta*g_semantic

    patch_uv: Optional[Tuple[float, float]] = None   # pixel the patch was cut at
    reachable: Optional[bool] = None
    reject_reason: Optional[str] = None

    def elevation_deg(self) -> float:
        """Angle of the approach above/below horizontal, degrees."""
        a = np.asarray(self.approach_base, dtype=np.float64)
        n = np.linalg.norm(a)
        if n < 1e-9:
            return 90.0
        return float(np.degrees(np.arcsin(abs(a[2]) / n)))

    def platform_filter(self) -> Tuple[bool, Optional[str]]:
        """Cheap checks every candidate must pass before scoring.

        This is not an optimisation. An unfiltered generator proposes grasps
        the arm cannot reach, and a semantic score computed over them is
        meaningless -- a low score would mean "unreachable", not "wrong part".
        """
        r = float(np.linalg.norm(self.position_base[:2]))
        if not (REACH_MIN_M <= r <= REACH_MAX_M):
            return False, f"radius {r:.3f} m outside [{REACH_MIN_M}, {REACH_MAX_M}]"
        el = self.elevation_deg()
        if el > APPROACH_ELEVATION_MAX_DEG:
            return False, (f"approach {el:.0f} deg from horizontal; this arm cannot "
                           f"exceed ~{APPROACH_ELEVATION_MAX_DEG:.0f} deg (no top-down)")
        if not (GRIPPER_WIDTH_MIN_M <= self.width_m <= GRIPPER_WIDTH_MAX_M):
            return False, f"width {self.width_m*1000:.0f} mm outside jaw range"
        return True, None


# ===========================================================================
# OUTPUT: the only thing the robot layer reads
# ===========================================================================

@dataclass
class DecisionResult:
    """Written as JSON. This is the deliverable."""

    accepted: bool
    reason: str
    confidence: float

    best: Optional[GraspCandidate] = None
    n_candidates_raw: int = 0            # before any filtering
    n_candidates_feasible: int = 0       # after platform_filter -- REPORT THIS
    score_spread: float = 0.0            # max-min of combined score

    instruction: str = ""
    constraints: List[str] = field(default_factory=list)
    grip_effort_scale: float = 1.0
    alpha: float = 0.5
    beta: float = 0.5
    threshold: float = 0.0
    schema_version: str = SCHEMA_VERSION
    timings_ms: Dict[str, float] = field(default_factory=dict)

    def to_json(self, path: Optional[str] = None) -> str:
        def enc(o):
            if isinstance(o, np.ndarray):
                return o.tolist()
            if isinstance(o, (np.floating, np.integer)):
                return o.item()
            return o
        payload = json.loads(json.dumps(asdict(self), default=enc))
        text = json.dumps(payload, indent=2)
        if path:
            with open(path, "w") as fh:
                fh.write(text)
        return text


# ===========================================================================
# SCORING -- the corrected formulation
# ===========================================================================

def normalise_semantic(values: Sequence[float]) -> np.ndarray:
    """Standardise the semantic term ACROSS THE CANDIDATE SET, then squash to [0,1].

    Why this exists: a geometric quality score spans most of (0, 1], while a raw
    CLIP cosine sits in a narrow band and varies by perhaps 0.01-0.05 between
    patches on the same object. Summed at equal weights, the semantic term
    cannot change the argmax -- the ranking is geometric in all but name. The
    remedy is not a larger beta (that just admits physically bad grasps) but
    normalisation, so the term expresses a RELATIVE preference among the
    candidates actually under consideration.
    """
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return v
    if v.size == 1 or np.allclose(v, v[0]):
        return np.full_like(v, 0.5)
    z = (v - v.mean()) / (v.std() + 1e-9)
    return 1.0 / (1.0 + np.exp(-z))          # logistic squash to (0, 1)


def score_candidates(
    candidates: List[GraspCandidate],
    alpha: float = 0.5,
    beta: float = 0.5,
) -> List[GraspCandidate]:
    """Fill g_semantic and score. Call AFTER platform_filter has culled the set."""
    if not candidates:
        return candidates
    norm = normalise_semantic([c.g_semantic_raw for c in candidates])
    for c, s in zip(candidates, norm):
        c.g_semantic = float(s)
        c.score = alpha * float(c.g_geometric) + beta * c.g_semantic
    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates


def decide(
    candidates: List[GraspCandidate],
    threshold: float,
    instruction: str = "",
    alpha: float = 0.5,
    beta: float = 0.5,
    n_raw: int = 0,
) -> DecisionResult:
    """Apply the confidence gate.

    `threshold` must come from a MEASURED distribution of scores on a calibration
    set, not chosen a priori. A threshold picked in advance can sit above the
    achievable maximum, in which case the gate rejects every grasp and the
    active-perception ablation has no manipulated variable. That is exactly what
    happened in the 18 Aug run: threshold 0.75, best achievable score 0.636.
    """
    if not candidates:
        return DecisionResult(
            accepted=False, reason="no feasible candidates after platform filtering",
            confidence=0.0, n_candidates_raw=n_raw, n_candidates_feasible=0,
            instruction=instruction, alpha=alpha, beta=beta, threshold=threshold,
        )

    best = candidates[0]
    scores = [c.score for c in candidates]
    spread = float(max(scores) - min(scores))
    confidence = float(best.score)
    ok = confidence >= threshold

    if ok:
        reason = f"score {confidence:.3f} >= threshold {threshold:.3f}"
    elif len(candidates) == 1:
        reason = (f"score {confidence:.3f} < threshold {threshold:.3f}; only one "
                  "feasible candidate, so the semantic term had nothing to choose between")
    else:
        reason = f"score {confidence:.3f} < threshold {threshold:.3f}"

    return DecisionResult(
        accepted=ok, reason=reason, confidence=confidence, best=best,
        n_candidates_raw=n_raw, n_candidates_feasible=len(candidates),
        score_spread=spread, instruction=instruction,
        alpha=alpha, beta=beta, threshold=threshold,
    )
