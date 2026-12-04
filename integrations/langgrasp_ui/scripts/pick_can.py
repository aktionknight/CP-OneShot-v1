#!/usr/bin/env python3
"""Pick up a red, roughly cylindrical object (a drinks can), from ABOVE.

Rewritten 03 Dec 2026 after the table-strike diagnosis. What it does now:

  1. TABLE. Fits the table plane from the depth image (in base_link it sits
     at z ~ +0.038 m, not 0) and writes it out as table_z_base so the server
     can refuse any pose that would put the gripper into it.
  2. CAN POSE. Uses the 3-D points of the largest red region, not one pixel
     pushed along the camera ray (that put the target 1-3 cm too low and
     ~2 cm short). It decides whether the can is LYING or STANDING from how
     high its top is above the table:
       lying    -> axis = long direction of the red points; the centre line
                   lies under the highest points (the top ridge); centre
                   height = table + radius.
       standing -> centre = middle of the visible arc pushed back by
                   2/pi * radius (the centroid of a half-cylinder surface).
  3. GRASP FROM ABOVE. grasp (jaws open) -> close -> lift (straight up).
     The server gets the fingertips ABOVE the grasp point first and then
     comes straight down (its HOVER_M), so no hover waypoint is needed here.
     The fingers point down; the jaws close ACROSS the can (square to its
     axis when lying). The server picks the steepest tilt the arm can hold
     along the whole descent line (90 deg if possible, else less).

Positions are FINGERTIP positions (the server's IK now aims the fingertips).
Edit OBJECT_DIAMETER_M / OBJECT_HEIGHT_M for other objects.
"""
import argparse
import json
import os
import sys

import numpy as np

OBJECT_DIAMETER_M = 0.066   # standard 330 ml can
OBJECT_HEIGHT_M = 0.115
OPEN_MARGIN_M = 0.025       # extra opening on approach (jaw clearance)
SQUEEZE_M = 0.035           # close well below the size so the servo grips hard (4 Dec: 15 mm was too loose)
GRIP_MAX_M = 0.145          # measured full opening
LIFT_M = 0.06
TIP_ABOVE_TABLE_M = 0.020   # lying can: fingertips stop this far above the table
TIP_BELOW_TOP_M = 0.040     # standing can: fingertips this far below its rim

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

meta = json.load(open(os.path.join(a.scene, "meta.json")))
K = np.array(meta["K"], float)
if meta.get("T_base_cam") is None:
    sys.exit("no hand-eye calibration in the scene")
T_base_cam = np.array(meta["T_base_cam"], float)
R_bc, t_bc = T_base_cam[:3, :3], T_base_cam[:3, 3]

import cv2
bgr = cv2.imread(os.path.join(a.scene, "rgb.png"))
depth = np.load(os.path.join(a.scene, "depth.npy"))
H, W = depth.shape
print(f"scene {W}x{H}, depth valid {100*np.mean(np.isfinite(depth)):.0f}%")

# every pixel -> base frame
v, u = np.mgrid[0:H, 0:W]
valid = np.isfinite(depth) & (depth > 0.1)
zc = np.where(valid, depth, 0.0)
cam = np.stack([(u - K[0, 2]) / K[0, 0] * zc, (v - K[1, 2]) / K[1, 1] * zc, zc], -1)
P = cam @ R_bc.T + t_bc                      # H x W x 3, base frame

# ---------------------------------------------------------------- detection
# hue-based: a dim red (R~100, G/B~50 in this room's light) still counts,
# where "R exceeds G and B by 60" did not
hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
mask = (((hh <= 8) | (hh >= 170)) & (ss >= 90) & (vv >= 50)).astype(np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
# white logo lettering splits a can into several red pieces; join them
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
n, lab, stats, cent = cv2.connectedComponentsWithStats(mask)
big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) if n > 1 else None
DETECTED_BY = "red colour"
if big is not None and stats[big, cv2.CC_STAT_AREA] >= 300:
    print(f"largest red region: {stats[big, cv2.CC_STAT_AREA]} px at pixel "
          f"({cent[big][0]:.0f}, {cent[big][1]:.0f}) ({n-2} smaller red region(s) ignored)")
else:
    # No red in view (e.g. a standing can seen from above shows only its
    # silver lid). Fall back to depth: the biggest thing standing on the
    # table inside the arm's reach that is not the arm itself.
    print("WARNING: NO RED OBJECT FOUND -- falling back to the largest object standing on the "
          "table in front of the arm. Check the overlay before executing!")
    DETECTED_BY = "height fallback (no red found)"
    rxy = np.hypot(P[..., 0], P[..., 1])
    zone = valid & (rxy > 0.08) & (rxy < 0.36)
    Z = P[zone][:, 2]
    hist, edges = np.histogram(Z, bins=np.arange(-0.05, 0.10, 0.004))
    z0 = edges[np.argmax(hist)] + 0.002
    Tq = P[zone & (np.abs(P[..., 2] - z0) < 0.008)]
    A = np.c_[Tq[:, 0], Tq[:, 1], np.ones(len(Tq))]
    cg, *_ = np.linalg.lstsq(A, Tq[:, 2], rcond=None)
    hgt = P[..., 2] - (P[..., 0] * cg[0] + P[..., 1] * cg[1] + cg[2])
    m2 = zone & (hgt > 0.02) & (hgt < 0.14)
    # keep the arm out: points near its links (FK of the joints at capture)
    try:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import ik as IK
        chain = IK.parse_urdf(os.path.expanduser(
            "~/ros2_ws/src/SO-100-arm/so_arm_100_description/urdf/so_arm_100_5dof.urdf"))
        jn = ["Shoulder_Rotation", "Shoulder_Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"]
        qj = np.array([meta["joints"][j] for j in jn])
        pts = IK.gripper_points(chain, qj, 0.10)
        Ts = IK.fk_all(chain, qj)
        segs = [T[:3, 3] for T in Ts] + [IK.tcp_pose(chain, qj)[0]]
        dense = np.vstack([pts] + [a_ + (b_ - a_) * s_ for a_, b_ in zip(segs[:-1], segs[1:])
                                   for s_ in np.linspace(0, 1, 8)])
        near_arm = np.zeros(m2.shape, bool)
        ys_, xs_ = np.nonzero(m2)
        Pm = P[ys_, xs_]
        dmin = np.min(np.linalg.norm(Pm[:, None, :] - dense[None, :, :], axis=2), axis=1)
        near_arm[ys_[dmin < 0.06], xs_[dmin < 0.06]] = True
        m2 &= ~near_arm
    except Exception as e:
        print(f"(could not mask out the arm: {e})")
    m2 = cv2.morphologyEx(m2.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m2)
    if n < 2:
        sys.exit("no red object and nothing standing on the table in reach")
    # candidates: in FRONT of the arm (base_link -y side, where the camera
    # and the work area are) and object-sized (footprint under 16 cm)
    best, big = 0, None
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < 300:
            continue
        Pk = P[lab == k]
        fx, fy = np.ptp(np.percentile(Pk[:, :2], [3, 97], axis=0), axis=0)
        print(f'  cand {k}: {stats[k, cv2.CC_STAT_AREA]} px at ({cent[k][0]:.0f},{cent[k][1]:.0f}) y {np.median(Pk[:, 1]):+.3f} footprint {fx*1000:.0f}x{fy*1000:.0f} mm h {np.median(hgt[lab == k])*1000:.0f}') if os.environ.get('PICK_DEBUG') else None
        if np.median(Pk[:, 1]) > -0.05 or max(fx, fy) > 0.16:
            continue
        if stats[k, cv2.CC_STAT_AREA] > best:
            best, big = stats[k, cv2.CC_STAT_AREA], k
    if big is None:
        sys.exit("no red object and nothing object-sized standing on the table in front of the arm")
    print(f"object by height: {stats[big, cv2.CC_STAT_AREA]} px at pixel "
          f"({cent[big][0]:.0f}, {cent[big][1]:.0f})")
blob = lab == big
obj = cv2.erode(blob.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & valid
O = P[obj]
if len(O) >= 50:                        # reject flying pixels at the silhouette
    med = np.median(O, 0)
    O = O[np.linalg.norm(O - med, axis=1) < 0.12]
depth_frac = len(O) / max(1, int(blob.sum()))
# Shiny cans closer than ~0.4 m to the D455 often have almost no depth.
# Below this fraction the object's own depth is not trusted; its pose then
# comes from the camera rays through its silhouette and the table plane.
USE_DEPTH = depth_frac >= 0.35 and len(O) >= 800
print(f"object depth: {len(O)} valid pts ({depth_frac*100:.0f}% of the blob) -> "
      + ("using object depth" if USE_DEPTH else "too sparse, using silhouette rays + table plane"))


def rays_to_plane(mask_px, z_plane):
    """Base-frame points where the camera rays through mask pixels meet z = z_plane."""
    vv_, uu_ = np.nonzero(mask_px)
    d = np.stack([(uu_ - K[0, 2]) / K[0, 0], (vv_ - K[1, 2]) / K[1, 1], np.ones(len(uu_))], -1) @ R_bc.T
    s = (z_plane - t_bc[2]) / d[:, 2]
    return t_bc + d * s[:, None]


# -------------------------------------------------------------------- table
vb, ub = np.nonzero(blob)
cxy = np.median(O[:, :2], 0) if USE_DEPTH else np.median(rays_to_plane(blob, 0.05)[:, :2], 0)
dist_xy = np.hypot(P[..., 0] - cxy[0], P[..., 1] - cxy[1])
ring = valid & ~(lab == big) & (dist_xy > 0.07) & (dist_xy < 0.20)
Q = P[ring]
if len(Q) < 200:
    sys.exit("cannot see enough table around the object to fit its plane")
hist, edges = np.histogram(Q[:, 2], bins=np.arange(Q[:, 2].min(), Q[:, 2].max() + 0.004, 0.004))
zt = edges[np.argmax(hist)] + 0.002          # the dominant flat layer
coef = np.array([0.0, 0.0, zt])
for _ in range(3):                           # robust plane fit around it
    pred = Q[:, 0] * coef[0] + Q[:, 1] * coef[1] + coef[2]
    Q = Q[np.abs(Q[:, 2] - pred) < 0.008]
    A = np.c_[Q[:, 0], Q[:, 1], np.ones(len(Q))]
    coef, *_ = np.linalg.lstsq(A, Q[:, 2], rcond=None)
table_z = float(coef[0] * cxy[0] + coef[1] * cxy[1] + coef[2])
tilt = np.degrees(np.arctan(np.hypot(coef[0], coef[1])))
print(f"table at z = {table_z:+.4f} m under the object (plane tilt {tilt:.1f} deg, {len(Q)} pts)")

# ----------------------------------------------------------------- can pose
radius = OBJECT_DIAMETER_M / 2
POSE = "auto"        # or force "lying" / "standing"
cam_xy = t_bc[:2]
if USE_DEPTH:
    top = float(np.percentile(O[:, 2], 98))
    rise = top - table_z
    lying = rise < (OBJECT_DIAMETER_M + OBJECT_HEIGHT_M) / 2
else:
    # project the silhouette onto the plane of a lying can's axis; a lying can
    # gives a ~can-length x diameter patch whose long side is NOT along the
    # camera's line of sight, a standing can smears ALONG the line of sight
    S = rays_to_plane(blob, table_z + radius)[:, :2]
    c0 = S.mean(0)
    w, V = np.linalg.eigh(np.cov((S - c0).T))
    view = c0 - cam_xy; view /= np.linalg.norm(view)
    along_view = abs(float(np.dot(V[:, 1], view)))
    lying = along_view < 0.9
    rise = OBJECT_DIAMETER_M if lying else OBJECT_HEIGHT_M
    print(f"silhouette: {np.sqrt(w[1])*4*1000:.0f} x {np.sqrt(w[0])*4*1000:.0f} mm, long side "
          f"{np.degrees(np.arccos(min(1, along_view))):.0f} deg from the line of sight")
if POSE in ("lying", "standing"):
    lying = POSE == "lying"
if lying:
    if USE_DEPTH:
        xy = O[:, :2] - cxy
        w, V = np.linalg.eigh(np.cov(xy.T))
        axis2 = V[:, 1]
        perp2 = np.array([-axis2[1], axis2[0]])
        ridge = O[O[:, 2] > top - 0.006]              # top line of the lying can
        s_perp = float(np.median((ridge[:, :2] - cxy) @ perp2))
        s_axis = (O[:, :2] - cxy) @ axis2
        s_mid = float((np.percentile(s_axis, 2) + np.percentile(s_axis, 98)) / 2)
        centre_xy = cxy + perp2 * s_perp + axis2 * s_mid
    else:
        axis2 = V[:, 1]
        perp2 = np.array([-axis2[1], axis2[0]])
        # the visible upper half projects (2r/pi)/tan(view elevation) too far
        # from the camera on average; pull it back by that much
        elev = np.arctan2(t_bc[2] - (table_z + radius), np.linalg.norm(c0 - cam_xy))
        centre_xy = c0 - view * (2 * radius / np.pi) / np.tan(elev)
    centre = np.array([centre_xy[0], centre_xy[1], table_z + radius])
    axis = np.array([axis2[0], axis2[1], 0.0])
    jaw = np.array([perp2[0], perp2[1], 0.0])     # close ACROSS the can
    tip_z = table_z + TIP_ABOVE_TABLE_M
    print(f"can LYING, axis ({axis[0]:+.2f}, {axis[1]:+.2f})")
else:
    if USE_DEPTH:
        lid = O[O[:, 2] > top - 0.008]
        if len(lid) >= 40 and np.ptp(lid[:, 0]) > 0.03 and np.ptp(lid[:, 1]) > 0.03:
            centre_xy = np.mean(lid[:, :2], 0)          # the top disk: its mean is the axis
            print(f"lid visible ({len(lid)} pts) -> centre from the lid")
        else:
            away = cxy - cam_xy; away /= np.linalg.norm(away)
            centre_xy = np.mean(O[:, :2], 0) + away * radius * 2 / np.pi
        top_z = table_z + min(rise, OBJECT_HEIGHT_M)
    else:
        # the silhouette's point nearest the camera is the can's base edge
        # (on the table); the centre is one radius beyond it
        Sb = rays_to_plane(blob, table_z)[:, :2]
        near = Sb[np.argsort(np.dot(Sb - cam_xy, view))[:max(5, len(Sb) // 50)]].mean(0)
        centre_xy = near + view * radius
        top_z = table_z + OBJECT_HEIGHT_M
    centre = np.array([centre_xy[0], centre_xy[1], (table_z + top_z) / 2])
    axis = np.array([0.0, 0.0, 1.0])
    jaw = None                                    # any horizontal closing line works
    tip_z = max(top_z - TIP_BELOW_TOP_M, table_z + TIP_ABOVE_TABLE_M)
    print(f"can STANDING, top at z {top_z:.3f}")
print(f"can centre {centre.round(3)} m, reach {np.hypot(*centre[:2]):.3f} m")
if USE_DEPTH and abs(rise - (OBJECT_DIAMETER_M if lying else OBJECT_HEIGHT_M)) > 0.02:
    print(f"WARNING: measured height {rise*1000:.0f} mm does not match the object size -- "
          f"check OBJECT_DIAMETER_M / OBJECT_HEIGHT_M or the detection")

# ---------------------------------------------------------------- waypoints
down = [0.0, 0.0, -1.0]                           # fingers straight down (server relaxes if needed)
# LYING can, GRIP_ENDS (Mannat 4 Dec): jaws close ALONG the can's axis and
# hold it by its two flat ends (115 mm long, fits the 145 mm opening);
# across-the-body grasps put both jaws on the near side.
GRIP_ENDS = lying and os.environ.get("GRIP_ENDS") is not None   # default: across the middle (Mannat 4 Dec)
span = OBJECT_HEIGHT_M if GRIP_ENDS else OBJECT_DIAMETER_M
if GRIP_ENDS:
    jaw = np.array([axis[0], axis[1], 0.0])
    tip_z = table_z + OBJECT_DIAMETER_M / 2 - 0.005    # just below the end faces' centres
open_w = min(GRIP_MAX_M - 0.003, span + OPEN_MARGIN_M)
close_w = max(0.0, span - SQUEEZE_M)
grasp = np.array([centre[0], centre[1], tip_z])
print(f"fingertips: grasp z {tip_z:.3f} "
      f"({(tip_z - table_z)*1000:.0f} mm above table); open {open_w*1000:.0f} mm, close {close_w*1000:.0f} mm")


def wp(name, p, w):
    d = {"name": name, "position_base": [float(x) for x in p],
         "approach_base": down, "gripper_width_m": float(w)}
    if jaw is not None:
        d["jaw_axis_base"] = [float(x) for x in jaw]
    return d


targets = {
    "instruction": "pick up the red can",
    "generated_by": os.path.basename(__file__),
    "table_z_base": table_z,
    "object": {"centre_base": centre.tolist(), "axis_base": axis.tolist(),
               "pose": "lying" if lying else "standing",
               "diameter_m": OBJECT_DIAMETER_M,
               "width_m": span,                  # across the jaws (server shifts for the fixed jaw)
               "top_z_base": float(table_z + (OBJECT_DIAMETER_M if lying else min(rise, OBJECT_HEIGHT_M))),
               "detected_by": DETECTED_BY},
    "targets": [
        wp("grasp", grasp, open_w),
        wp("close", grasp, close_w),
        wp("lift", grasp + [0, 0, LIFT_M], close_w),
    ],
}
json.dump(targets, open(a.out, "w"), indent=1)
print(f"wrote {len(targets['targets'])} waypoints to {a.out}")
