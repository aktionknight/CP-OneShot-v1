#!/usr/bin/env python3
"""Calibration check: put the FINGERTIPS 4 cm above the centre of the ArUco
marker lying on the table (DICT_4X4_50, any id except 20 = the gripper's).

The marker's position comes from the RGB image alone (PnP, 39.88 mm side),
so this checks the whole chain: hand-eye calibration + joint readings + URDF
+ fingertip offset. Afterwards the fingertip should sit right above the
marker's centre; measure the horizontal miss with a ruler.
"""
import argparse, json, os, sys
import numpy as np
import cv2

SIDE_M = 0.03988
HEIGHT_M = float(os.environ.get("TOUCH_HEIGHT_M", "0.02"))
ap = argparse.ArgumentParser(); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
meta = json.load(open(os.path.join(a.scene, "meta.json")))
K = np.array(meta["K"], float); dist = np.array(meta.get("dist") or [0] * 5, float)
T = np.array(meta["T_base_cam"], float)
gray = cv2.cvtColor(cv2.imread(os.path.join(a.scene, "rgb.png")), cv2.COLOR_BGR2GRAY)
d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
p = cv2.aruco.DetectorParameters_create()
corners, ids, _ = cv2.aruco.detectMarkers(gray, d, parameters=p)
if ids is None:
    sys.exit("no marker found")
s = SIDE_M
obj = np.array([[-s/2, s/2, 0], [s/2, s/2, 0], [s/2, -s/2, 0], [-s/2, -s/2, 0]], np.float32)
best = None
for c, i in zip(corners, ids.ravel()):
    if i == 20:
        continue
    ok, rv, tv = cv2.solvePnP(obj, c.reshape(4, 2), K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    pb = T[:3, :3] @ tv.ravel() + T[:3, 3]
    print(f"marker {i}: centre in base frame {pb.round(4)} m, reach {np.hypot(*pb[:2]):.3f} m")
    if best is None or np.hypot(*pb[:2]) < np.hypot(*best[:2]):
        best = pb
if best is None:
    sys.exit("only the gripper's marker is visible")
tgt = best + np.array([0, 0, HEIGHT_M])
json.dump({"instruction": "fingertips 4 cm above the table marker", "generated_by": "touch_marker.py",
           "table_z_base": float(best[2]), "object_width_m": 0,
           "targets": [{"name": "above_marker", "position_base": tgt.tolist(),
                        "approach_base": [0, 0, -1], "gripper_width_m": 0.0}]},
          open(a.out, "w"), indent=1)
print(f"target fingertips {tgt.round(4)}")
