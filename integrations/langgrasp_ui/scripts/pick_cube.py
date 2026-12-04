#!/usr/bin/env python3
"""Pick a cube that shows a red surface (4 Dec 2026).

Red blob -> depth points (base frame) -> table plane around it -> cube centre
and edge directions (min-area rectangle of the footprint). The jaws close
across two opposite faces, fingertips as low as is safe (Mannat: just above
the table), then squeeze hard and lift.

CUBE_SIZE_M: set it, or leave None to measure the height from depth.
"""
import argparse, json, os
import numpy as np
import cv2

CUBE_SIZE_M = None
TIP_ABOVE_TABLE_M = 0.008     # fingertips just clear of the table
OPEN_MARGIN_M = 0.030
SQUEEZE_M = 0.035             # command well below the size so the servo grips hard
GRIP_MAX_M = 0.142
LIFT_M = 0.06

ap = argparse.ArgumentParser(); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
meta = json.load(open(os.path.join(a.scene, "meta.json")))
K = np.array(meta["K"], float); T = np.array(meta["T_base_cam"], float)
bgr = cv2.imread(os.path.join(a.scene, "rgb.png"))
depth = np.load(os.path.join(a.scene, "depth.npy"))

hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
mask = (((h <= 8) | (h >= 170)) & (s >= 90) & (v >= 50)).astype(np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
if n < 2:
    raise SystemExit("no red object found")
k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
blob = lab == k
print(f"red region: {stats[k, cv2.CC_STAT_AREA]} px")


def to_base(vv, uu):
    z = depth[vv, uu]
    ok = np.isfinite(z) & (z > 0.1)
    x = (uu[ok] - K[0, 2]) / K[0, 0] * z[ok]; y = (vv[ok] - K[1, 2]) / K[1, 1] * z[ok]
    return (T[:3, :3] @ np.vstack([x, y, z[ok]])).T + T[:3, 3]


vv, uu = np.nonzero(blob)
P = to_base(vv, uu)
if len(P) < 150:
    raise SystemExit(f"too few depth points on the red surface ({len(P)})")
c0 = np.median(P[:, :2], axis=0)
# table: depth points 6-18 cm around the object, not red
H, W = depth.shape
gv, gu = np.mgrid[0:H:3, 0:W:3]
keep = ~blob[gv, gu]
Q = to_base(gv[keep], gu[keep])
r = np.hypot(Q[:, 0] - c0[0], Q[:, 1] - c0[1])
ring = Q[(r > 0.06) & (r < 0.18)]
table_z = float(np.median(ring[:, 2])) if len(ring) > 200 else float(np.percentile(Q[:, 2], 30))
top = float(np.percentile(P[:, 2], 95))
size = CUBE_SIZE_M or float(np.clip(top - table_z, 0.015, 0.12))
# footprint: points of the object above the table (red face + any other faces seen)
near = Q[(r < 0.09) & (Q[:, 2] > table_z + 0.006) & (Q[:, 2] < table_z + size + 0.02)]
# the red face is normally the top: its outline gives the edges cleanly;
# fall back to everything above the table if it is too small
F = (P if len(P) > 300 else np.vstack([P, near]))[:, :2].astype(np.float32)
rect = cv2.minAreaRect(F)
(cx, cy), (rw, rh), ang = rect
centre_xy = np.array([cx, cy]) if max(rw, rh) < size * 1.8 else c0
t = np.radians(ang)
e1 = np.array([np.cos(t), np.sin(t), 0.0])
# close across the cube along the edge most square to the arm's reach line
radial = np.r_[centre_xy / (np.linalg.norm(centre_xy) + 1e-9), 0.0]
e2 = np.array([-e1[1], e1[0], 0.0])
jaw = e1 if abs(e1 @ radial) < abs(e2 @ radial) else e2
centre = np.array([centre_xy[0], centre_xy[1], table_z + size / 2])
tip_z = table_z + TIP_ABOVE_TABLE_M
open_w = min(GRIP_MAX_M, size + OPEN_MARGIN_M)
close_w = max(0.0, size - SQUEEZE_M)
print(f"table z {table_z:+.4f}; cube size {size*1000:.0f} mm ({'set' if CUBE_SIZE_M else 'measured'}); "
      f"centre {centre.round(3)} reach {np.hypot(*centre[:2]):.3f} m; footprint {rw*1000:.0f}x{rh*1000:.0f} mm")
print(f"fingertips z {tip_z:.3f}; open {open_w*1000:.0f} mm, close {close_w*1000:.0f} mm")
down = [0.0, 0.0, -1.0]


def wp(name, p, w):
    return {"name": name, "position_base": [float(x) for x in p], "approach_base": down,
            "gripper_width_m": float(w), "jaw_axis_base": [float(x) for x in jaw]}


g = np.array([centre[0], centre[1], tip_z])
json.dump({"instruction": "pick up the red cube", "generated_by": "pick_cube.py",
           "table_z_base": table_z,
           "object": {"centre_base": centre.tolist(), "axis_base": jaw.tolist(), "pose": "cube",
                      "width_m": size, "diameter_m": size, "top_z_base": table_z + size,
                      "detected_by": "red+depth"},
           "targets": [wp("grasp", g, open_w), wp("close", g, close_w),
                       wp("lift", g + [0, 0, LIFT_M], close_w)]},
          open(a.out, "w"), indent=1)
print("wrote 3 waypoints")
