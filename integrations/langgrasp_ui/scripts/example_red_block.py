#!/usr/bin/env python3
"""Worked example: find the reddest blob, write a three-waypoint grasp.

Replace the detection with your ML. The scene contract and the output
schema are what matter; everything between them is yours.

Called by the interface as:
    python3 -I example_red_block.py --scene <dir> --out <targets.json>

The scene directory holds:
    rgb.png      BGR image
    depth.npy    float32 METRES, NaN where the sensor returned nothing
    meta.json    K, dist, T_base_cam, joints, stamp
"""
import argparse
import json
import os
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

meta = json.load(open(os.path.join(a.scene, "meta.json")))
K = np.array(meta["K"], float)
if meta.get("T_base_cam") is None:
    sys.exit("no hand-eye calibration: camera coordinates cannot be turned "
             "into robot coordinates. Run calib_sweep.py on the robot.")
T_base_cam = np.array(meta["T_base_cam"], float)

try:
    import cv2
    bgr = cv2.imread(os.path.join(a.scene, "rgb.png"))
except ImportError:
    bgr = np.load(os.path.join(a.scene, "rgb.npy"))
depth = np.load(os.path.join(a.scene, "depth.npy"))
print(f"scene {bgr.shape[1]}x{bgr.shape[0]}, "
      f"depth valid {100*np.mean(np.isfinite(depth)):.0f}%")

# ---------------------------------------------------------------- detection
# YOUR ML GOES HERE. This stands in for it: redness = R - max(G,B).
b, g, r = bgr[:, :, 0].astype(int), bgr[:, :, 1].astype(int), bgr[:, :, 2].astype(int)
score = r - np.maximum(g, b)
mask = score > 60
if mask.sum() < 50:
    sys.exit(f"no red object found (largest redness {score.max()})")
ys, xs = np.nonzero(mask)
u, v = float(xs.mean()), float(ys.mean())
print(f"object at pixel ({u:.0f}, {v:.0f}), {mask.sum()} px")

# ------------------------------------------------------- pixel -> base frame
win = depth[max(0, int(v)-7):int(v)+8, max(0, int(u)-7):int(u)+8]
win = win[np.isfinite(win)]
if win.size == 0:
    sys.exit("no valid depth on the object (transparent, reflective, or too close)")
z = float(np.median(win))                  # median, not mean: depth has outliers
p_cam = np.array([(u - K[0, 2]) * z / K[0, 0],
                  (v - K[1, 2]) * z / K[1, 1], z, 1.0])
p_base = (T_base_cam @ p_cam)[:3]
print(f"camera {p_cam[:3].round(3)} m  ->  base {p_base.round(3)} m")

# ------------------------------------------------------------- the approach
# 5-DoF: the azimuth is NOT ours to choose. The arm must face the object, so
# the approach is the horizontal direction from the base out to it. And no
# top-down grasps -- keep the approach horizontal.
horiz = np.array([p_base[0], p_base[1], 0.0])
n = np.linalg.norm(horiz)
if n < 1e-6:
    sys.exit("object is directly above the base; no valid approach azimuth")
approach = horiz / n

WIDTH = 0.040          # your grasp width estimate, metres
STANDOFF = 0.06
LIFT = 0.05

targets = {
    "instruction": "pick up the red object",
    "generated_by": os.path.basename(__file__),
    "targets": [
        {"name": "pregrasp",
         "position_base": (p_base - approach * STANDOFF).tolist(),
         "approach_base": approach.tolist(),
         "gripper_width_m": WIDTH + 0.02},
        {"name": "grasp",
         "position_base": p_base.tolist(),
         "approach_base": approach.tolist(),
         "gripper_width_m": WIDTH + 0.02},
        {"name": "close",
         "position_base": p_base.tolist(),
         "approach_base": approach.tolist(),
         "gripper_width_m": 0.0},
        {"name": "lift",
         "position_base": (p_base + np.array([0, 0, LIFT])).tolist(),
         "approach_base": approach.tolist(),
         "gripper_width_m": 0.0},
    ],
}
json.dump(targets, open(a.out, "w"), indent=1)
print(f"wrote {len(targets['targets'])} waypoints to {a.out}")
