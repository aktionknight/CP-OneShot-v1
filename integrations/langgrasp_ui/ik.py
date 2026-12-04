"""Kinematics for the SO-ARM100, read from its own URDF.

Nothing about the arm's geometry is hard-coded. The chain is parsed from the
URDF at runtime, so if the model changes the solver follows.

The arm has 5 joints, so a full 6-DoF pose is not reachable. We solve the 5
constraints that are: tip POSITION (3) and the APPROACH DIRECTION (2). The
roll about the approach axis is whatever the arm gives you -- which is the
honest consequence of 5 DoF, not a limitation worth hiding.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


# ----------------------------------------------------------------- URDF
@dataclass
class Joint:
    name: str
    jtype: str
    parent: str
    child: str
    xyz: np.ndarray          # origin translation, parent frame
    rpy: np.ndarray          # origin rotation, parent frame
    axis: np.ndarray         # rotation axis, IN THE JOINT'S OWN FRAME
    lower: float
    upper: float

    @property
    def movable(self) -> bool:
        return self.jtype in ("revolute", "continuous", "prismatic")


def rpy_to_mat(rpy) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = (np.cos(r), np.sin(r), np.cos(p),
                              np.sin(p), np.cos(y), np.sin(y))
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr]])


def axis_angle_to_mat(axis: np.ndarray, theta: float) -> np.ndarray:
    a = axis / (np.linalg.norm(axis) + 1e-12)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def parse_urdf(path: str, base: str = "base_link",
               tip: str = "Fixed_Gripper") -> List[Joint]:
    """Return the ordered joint chain from `base` to `tip`."""
    root = ET.parse(path).getroot()
    joints = {}
    for j in root.findall("joint"):
        o = j.find("origin")
        a = j.find("axis")
        lim = j.find("limit")
        joints[j.get("name")] = Joint(
            name=j.get("name"),
            jtype=j.get("type"),
            parent=j.find("parent").get("link"),
            child=j.find("child").get("link"),
            xyz=np.array([float(v) for v in (o.get("xyz", "0 0 0").split())]) if o is not None else np.zeros(3),
            rpy=np.array([float(v) for v in (o.get("rpy", "0 0 0").split())]) if o is not None else np.zeros(3),
            axis=np.array([float(v) for v in (a.get("xyz", "0 0 1").split())]) if a is not None else np.array([0., 0., 1.]),
            lower=float(lim.get("lower")) if lim is not None and lim.get("lower") else -np.pi,
            upper=float(lim.get("upper")) if lim is not None and lim.get("upper") else np.pi)

    by_child = {j.child: j for j in joints.values()}
    chain, link = [], tip
    while link != base:
        if link not in by_child:
            raise ValueError(f"no path from {base!r} to {tip!r}; stuck at {link!r}")
        j = by_child[link]
        chain.append(j)
        link = j.parent
    chain.reverse()
    return chain


# ------------------------------------------------------------------- FK
def fk_all(chain: List[Joint], q: np.ndarray) -> List[np.ndarray]:
    """Cumulative transforms after each joint. Last entry is the tip pose."""
    T = np.eye(4)
    out, qi = [], 0
    for j in chain:
        A = np.eye(4)
        A[:3, :3] = rpy_to_mat(j.rpy)
        A[:3, 3] = j.xyz
        T = T @ A
        if j.movable:
            # The axis is expressed in the joint's own frame, which is the
            # frame AFTER the origin rpy is applied. Getting this wrong is
            # the single most common URDF kinematics bug.
            R = np.eye(4)
            if j.jtype == "prismatic":
                R[:3, 3] = j.axis * q[qi]
            else:
                R[:3, :3] = axis_angle_to_mat(j.axis, q[qi])
            T = T @ R
            qi += 1
        out.append(T.copy())
    return out


def fk(chain: List[Joint], q: np.ndarray) -> np.ndarray:
    return fk_all(chain, q)[-1]


def movable(chain: List[Joint]) -> List[Joint]:
    return [j for j in chain if j.movable]


def jacobian(chain: List[Joint], q: np.ndarray) -> np.ndarray:
    """Geometric Jacobian (6xN) of the tip, analytic."""
    Ts = fk_all(chain, q)
    p_tip = Ts[-1][:3, 3]
    cols, qi = [], 0
    for idx, j in enumerate(chain):
        if not j.movable:
            continue
        T_before = Ts[idx]            # includes this joint's rotation
        # axis in world = rotation of the frame the axis lives in
        axis_w = T_before[:3, :3] @ j.axis
        axis_w = axis_w / (np.linalg.norm(axis_w) + 1e-12)
        origin = T_before[:3, 3]
        if j.jtype == "prismatic":
            cols.append(np.concatenate([axis_w, np.zeros(3)]))
        else:
            cols.append(np.concatenate([np.cross(axis_w, p_tip - origin), axis_w]))
        qi += 1
    return np.array(cols).T


# ------------------------------------------------------------------- IK
@dataclass
class IKResult:
    ok: bool
    q: Optional[np.ndarray]
    pos_err_mm: float
    dir_err_deg: float
    iterations: int
    reason: str


def solve_ik(chain: List[Joint],
             target_pos: np.ndarray,
             target_dir: Optional[np.ndarray] = None,
             q0: Optional[np.ndarray] = None,
             tool_axis: np.ndarray = np.array([0., 0., 1.]),
             pos_tol_m: float = 0.0012,
             dir_tol_deg: float = 8.0,
             max_iter: int = 400,
             damping: float = 0.03,
             seed_tries: int = 12) -> IKResult:
    """Damped least squares with joint limits, restarted from several seeds.

    `target_dir` is the direction the tool axis should point (the approach).
    Pass None to solve position only, which uses the spare DoF to stay near
    the seed instead.
    """
    mj = movable(chain)
    n = len(mj)
    lo = np.array([j.lower for j in mj])
    hi = np.array([j.upper for j in mj])
    target_pos = np.asarray(target_pos, float)
    if target_dir is not None:
        target_dir = np.asarray(target_dir, float)
        target_dir = target_dir / (np.linalg.norm(target_dir) + 1e-12)

    rng = np.random.default_rng(0)
    seeds = []
    if q0 is not None:
        seeds.append(np.clip(np.asarray(q0, float), lo, hi))
    seeds.append((lo + hi) / 2.0)
    while len(seeds) < seed_tries:
        seeds.append(rng.uniform(lo, hi))

    best = None
    for seed in seeds:
        q = seed.copy()
        for it in range(max_iter):
            T = fk(chain, q)
            p = T[:3, 3]
            e_pos = target_pos - p
            if target_dir is not None:
                cur = T[:3, :3] @ tool_axis
                cur = cur / (np.linalg.norm(cur) + 1e-12)
                # rotation that takes cur onto target_dir, as a rotation vector
                v = np.cross(cur, target_dir)
                s = np.linalg.norm(v)
                c = float(np.dot(cur, target_dir))
                ang = np.arctan2(s, c)
                e_rot = (v / (s + 1e-12)) * ang if s > 1e-9 else np.zeros(3)
                err = np.concatenate([e_pos, e_rot])
                J = jacobian(chain, q)
            else:
                err = e_pos
                J = jacobian(chain, q)[:3, :]

            pos_err = float(np.linalg.norm(e_pos))
            dir_err = float(np.degrees(ang)) if target_dir is not None else 0.0
            if pos_err < pos_tol_m and dir_err < dir_tol_deg:
                return IKResult(True, q, pos_err * 1000, dir_err, it, "converged")

            JT = J.T
            lam2 = damping ** 2
            dq = JT @ np.linalg.solve(J @ JT + lam2 * np.eye(J.shape[0]), err)
            step = np.linalg.norm(dq)
            if step > 0.25:
                dq *= 0.25 / step
            q = np.clip(q + dq, lo, hi)

        T = fk(chain, q)
        pos_err = float(np.linalg.norm(target_pos - T[:3, 3]))
        if target_dir is not None:
            cur = T[:3, :3] @ tool_axis
            cur /= (np.linalg.norm(cur) + 1e-12)
            dir_err = float(np.degrees(np.arccos(np.clip(np.dot(cur, target_dir), -1, 1))))
        else:
            dir_err = 0.0
        score = pos_err + np.radians(dir_err) * 0.05
        if best is None or score < best[0]:
            best = (score, q.copy(), pos_err, dir_err)

    _, q, pos_err, dir_err = best
    # Say WHY it failed. "did not converge" is useless when the real cause is
    # a joint pinned at its limit or a target simply outside the workspace.
    at_limit = [mj[i].name for i in range(n)
                if q[i] <= lo[i] + 1e-3 or q[i] >= hi[i] - 1e-3]
    reach = float(np.linalg.norm(target_pos[:2]))
    bits = [f"{pos_err*1000:.1f} mm off"]
    if target_dir is not None and dir_err > dir_tol_deg:
        bits.append(f"approach {dir_err:.1f} deg off")
    if at_limit:
        bits.append("joints at limit: " + ", ".join(at_limit))
    if pos_err > 0.05:
        bits.append(f"target {reach:.3f} m from base -- likely outside the workspace")
    elif target_dir is not None and dir_err > dir_tol_deg and not at_limit:
        bits.append("5-DoF arm cannot achieve that approach at that position")
    return IKResult(False, q, pos_err * 1000, dir_err, max_iter, "; ".join(bits))


# ================================================== grasp IK (03 Dec 2026)
# Geometry read off the URDF and checked against the real arm:
#   * the fingers point along Fixed_Gripper -Y, which is ALSO the Wrist_Roll
#     axis (Wrist_Roll's child is Fixed_Gripper, axis 0 1 0);
#   * the gripper joint turns about Fixed_Gripper Z, so the jaws open and
#     close along Fixed_Gripper X (at Wrist_Roll = 0 they open up/down --
#     confirmed by Mannat on 03 Dec);
#   * the fingertip point (URDF End_Effector) is 9 cm out along -Y, on the
#     roll axis, so turning the wrist never moves the fingertips.
# Because roll cannot change where the fingers point, the position/approach
# solve runs on the other four joints, and roll is then set on its own to
# turn the jaws to the requested closing direction.
TOOL_AXIS = np.array([0.0, -1.0, 0.0])
JAW_AXIS = np.array([1.0, 0.0, 0.0])
# 4 Dec 2026: URDF End_Effector is (0,-0.09,0), but touch tests after the
# wide recalibration put the real fingertips 20-33 mm further out (marker
# touch: 20 mm; ruler at hover: 33 mm). Using +25 mm until a third check.
TCP_LEN_M = 0.115
TCP_OFFSET = np.array([0.0, -TCP_LEN_M, 0.0])
ROLL_JOINT = "Wrist_Roll"
# The gripper has ONE fixed jaw. Its inner (gripping) face is ~1 cm off the
# roll axis on +X (Fixed_Gripper.STL); the moving jaw closes onto it from -X.
# So a grasped object's centre is NOT on the roll axis: see grasp_offset().
FIXED_FACE_X = 0.010
FIXED_GAP_M = 0.005        # aim the object's near side this far off the fixed face


def grasp_offset(R, object_width_m):
    """Fingertip shift (base frame) that puts an object centred at the target
    between the jaws: its near side FIXED_GAP_M from the fixed jaw's face."""
    xw = R @ JAW_AXIS
    x_c = FIXED_FACE_X - object_width_m / 2 - FIXED_GAP_M   # object centre, gripper X
    return -xw * x_c


def _skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def tcp_pose(chain, q, tcp=TCP_OFFSET):
    """(fingertip position, Fixed_Gripper rotation) in the base frame."""
    T = fk(chain, np.asarray(q, float))
    return T[:3, 3] + T[:3, :3] @ tcp, T[:3, :3]


def down_deg(v) -> float:
    """Angle of a direction below horizontal (90 = straight down)."""
    v = np.asarray(v, float)
    v = v / (np.linalg.norm(v) + 1e-12)
    return float(np.degrees(np.arcsin(np.clip(-v[2], -1.0, 1.0))))


def gripper_points(chain, q, opening_m=0.0):
    """Points on the gripper and wrist, base frame, for table-clearance checks.

    A deliberately generous box around the gripper body and jaws (the jaws
    are widened by the commanded opening), plus the joint origins from the elbow out.
    """
    Ts = fk_all(chain, np.asarray(q, float))
    T = Ts[-1]
    R, p = T[:3, :3], T[:3, 3]
    # body: wrist servo + jaw roots
    local = [(x, y, z) for x in (-0.035, 0.025) for y in (0.0, -0.04)
             for z in (-0.022, 0.022)]
    # FIXED jaw: straight finger out to the fingertips (TCP, 9 cm; checked on
    # the camera image), inner face ~1 cm off the roll axis on +X
    for y in (-0.05, -0.07, -0.09, -0.105, -TCP_LEN_M - 0.005):
        for z in (-0.012, 0.012):
            local += [(FIXED_FACE_X - 0.002, y, z), (FIXED_FACE_X + 0.012, y, z)]
    # MOVING jaw: rotates about the Gripper joint (pivot x -0.0202, y -0.0244,
    # axis Z) away from the fixed jaw, i.e. towards -X; at full open it swings
    # past sideways (seen on the camera 03 Dec). Model it as a 7 cm bar at the
    # angle the commanded opening needs, plus 8 mm thickness.
    phi = float(np.interp(np.clip(opening_m, 0, 0.145),
                          [0.0, 0.048, 0.090, 0.120, 0.130, 0.145],
                          [-1.55, -1.00, -0.50, 0.00, 0.25, 0.50])) + 1.55
    piv = np.array([-0.0202, -0.0244])
    d0 = np.array([FIXED_FACE_X - 0.0 - piv[0], -(TCP_LEN_M + 0.002) - piv[1]])      # pivot -> closed tip
    c, s_ = np.cos(phi), np.sin(phi)
    d = np.array([d0[0] * c + d0[1] * s_, -d0[0] * s_ + d0[1] * c])
    nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    for f in np.linspace(0.3, 1.0, 5):
        for off in (-0.008, 0.008):
            xy = piv + d * f + nrm * off
            for z in (-0.012, 0.012):
                local.append((xy[0], xy[1], z))
    P = p + (R @ np.array(local, float).T).T
    # joint origins from the elbow out (the shoulder ones sit on the base,
    # whose origin is ~4 cm below the table top in base_link)
    return np.vstack([P, np.array([Ti[:3, 3] for Ti in Ts[2:]])])


def min_point_z(chain, q, opening_m=0.0) -> float:
    return float(np.min(gripper_points(chain, q, opening_m)[:, 2]))


def set_roll(chain, q, jaw_dir=None, roll_ref=None):
    """Turn Wrist_Roll so the jaws close along jaw_dir (projected square to
    the fingers). jaw_dir None = close sideways, square to the arm's plane.
    Of the equivalent solutions (jaws are symmetric) the one nearest
    roll_ref (default 0) inside the joint limits is used.
    """
    mj = movable(chain)
    names = [j.name for j in mj]
    if ROLL_JOINT not in names:
        return np.asarray(q, float)
    ir = names.index(ROLL_JOINT)
    q = np.asarray(q, float).copy()
    p, R = tcp_pose(chain, q)
    d = R @ TOOL_AXIS
    X = R @ JAW_AXIS
    if jaw_dir is None:
        r = np.array([p[0], p[1], 0.0])
        r = r / (np.linalg.norm(r) + 1e-12)
        c = np.array([-r[1], r[0], 0.0])
    else:
        c = np.asarray(jaw_dir, float)
    c = c - np.dot(c, d) * d
    if np.linalg.norm(c) < 1e-6:
        return q
    c /= np.linalg.norm(c)
    axis_w = R @ mj[ir].axis                     # roll axis in the world (= -d)
    theta = float(np.arctan2(np.dot(axis_w, np.cross(X, c)), np.dot(X, c)))
    ref = 0.0 if roll_ref is None else float(roll_ref)
    cands = [q[ir] + theta + k * np.pi for k in range(-3, 4)]
    cands = [v for v in cands if mj[ir].lower <= v <= mj[ir].upper]
    if cands:
        q[ir] = min(cands, key=lambda v: abs(v - ref))
    return q


def jaw_error_deg(chain, q, jaw_dir=None) -> float:
    """How far the jaw closing line is from the requested one (0..90 deg)."""
    p, R = tcp_pose(chain, q)
    d = R @ TOOL_AXIS
    X = R @ JAW_AXIS
    if jaw_dir is None:
        r = np.array([p[0], p[1], 0.0]); r /= (np.linalg.norm(r) + 1e-12)
        c = np.array([-r[1], r[0], 0.0])
    else:
        c = np.asarray(jaw_dir, float)
    c = c - np.dot(c, d) * d
    if np.linalg.norm(c) < 1e-6:
        return 0.0
    c /= np.linalg.norm(c)
    return float(np.degrees(np.arccos(np.clip(abs(np.dot(X, c)), 0, 1))))


def solve_grasp(chain, target_tcp, approach, jaw_dir=None, q0=None,
                tcp=TCP_OFFSET, pos_tol_m=0.002, dir_tol_deg=3.0,
                max_iter=300, damping=0.03, seed_tries=10,
                roll_ref=None) -> IKResult:
    """Put the FINGERTIPS at target_tcp with the fingers tilted down by the
    approach's angle below horizontal.

    Only the approach's elevation is used: its compass direction is whatever
    the arm's plane gives at that spot (5 DoF -- the arm can only point the
    fingers within its own vertical plane). Roll is then set by set_roll().
    """
    mj = movable(chain)
    n = len(mj)
    names = [j.name for j in mj]
    ir = names.index(ROLL_JOINT) if ROLL_JOINT in names else None
    act = [i for i in range(n) if i != ir]
    lo = np.array([j.lower for j in mj]); hi = np.array([j.upper for j in mj])
    target = np.asarray(target_tcp, float)
    dn = np.radians(down_deg(approach))
    radial = np.array([target[0], target[1], 0.0])
    radial = radial / (np.linalg.norm(radial) + 1e-12)

    def want_dir(d):
        h = np.array([d[0], d[1], 0.0])
        if np.linalg.norm(h) < 1e-6:
            h = radial
        h = h / np.linalg.norm(h)
        return np.cos(dn) * h + np.array([0.0, 0.0, -np.sin(dn)])

    def errors(q):
        p, R = tcp_pose(chain, q, tcp)
        d = R @ TOOL_AXIS
        w = want_dir(d)
        v = np.cross(d, w); s = np.linalg.norm(v)
        ang = float(np.arctan2(s, np.dot(d, w)))
        e_rot = (v / s) * ang if s > 1e-9 else np.zeros(3)
        return p, R, d, target - p, e_rot, ang

    rng = np.random.default_rng(0)
    seeds = []
    if q0 is not None:
        seeds.append(np.clip(np.asarray(q0, float), lo, hi))
    seeds.append((lo + hi) / 2.0)
    while len(seeds) < seed_tries:
        seeds.append(rng.uniform(lo, hi))

    best = None
    for seed in seeds:
        q = seed.copy()
        if ir is not None:
            q[ir] = np.clip(0.0 if roll_ref is None else roll_ref, lo[ir], hi[ir])
        it = 0
        for it in range(max_iter):
            p, R, d, e_pos, e_rot, ang = errors(q)
            if np.linalg.norm(e_pos) < pos_tol_m and np.degrees(ang) < dir_tol_deg:
                break
            J = jacobian(chain, q)
            p_fg = fk(chain, q)[:3, 3]
            Jv = J[:3] - _skew(p - p_fg) @ J[3:]
            Ja = np.vstack([Jv, J[3:]])[:, act]
            err = np.concatenate([e_pos, e_rot * 0.1])   # 0.1 m per rad
            Ja = Ja * np.array([1, 1, 1, .1, .1, .1])[:, None]
            dq = Ja.T @ np.linalg.solve(Ja @ Ja.T + damping ** 2 * np.eye(6), err)
            step = np.linalg.norm(dq)
            if step > 0.25:
                dq *= 0.25 / step
            q[act] = np.clip(q[act] + dq, lo[act], hi[act])
        p, R, d, e_pos, e_rot, ang = errors(q)
        pe, de = float(np.linalg.norm(e_pos)), float(np.degrees(ang))
        outward = down_deg(d) > 80 or np.dot(d[:2], radial[:2]) > 0
        score = pe + np.radians(de) * 0.05 + (0 if outward else 1.0)
        if best is None or score < best[0]:
            best = (score, q.copy(), pe, de, outward, it)
        if pe < pos_tol_m and de < dir_tol_deg and outward:
            break

    _, q, pe, de, outward, it = best
    q = set_roll(chain, q, jaw_dir, roll_ref)
    ok = pe < pos_tol_m and de < dir_tol_deg and outward
    if ok:
        return IKResult(True, q, pe * 1000, de, it, "converged")
    at_limit = [mj[i].name for i in act if q[i] <= lo[i] + 1e-3 or q[i] >= hi[i] - 1e-3]
    bits = [f"{pe*1000:.1f} mm off"]
    if de > dir_tol_deg:
        bits.append(f"tilt {de:.1f} deg off")
    if not outward:
        bits.append("fingers would point back at the base")
    if at_limit:
        bits.append("joints at limit: " + ", ".join(at_limit))
    if pe > 0.05:
        bits.append(f"{np.linalg.norm(target[:2]):.3f} m from base -- outside the workspace")
    return IKResult(False, q, pe * 1000, de, it, "; ".join(bits))
