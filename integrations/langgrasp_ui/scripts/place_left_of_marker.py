#!/usr/bin/env python3
"""Place the held object next to the table ArUco marker (any id except 20),
OFFSET_M along base -x ("left" as seen from the camera side), then open and
retreat straight up. Hover-then-descend is done by the server."""
import argparse, json, os, sys
import numpy as np
import cv2

OFFSET = np.array([float(os.environ.get("PLACE_DX", "-0.07")), 0.0])
TIP_ABOVE_TABLE_M = 0.012
HOLD_W, OPEN_W = 0.008, 0.075
ap = argparse.ArgumentParser(); ap.add_argument("--scene"); ap.add_argument("--out"); a = ap.parse_args()
meta = json.load(open(os.path.join(a.scene, "meta.json")))
K = np.array(meta["K"]); dist = np.array(meta.get("dist") or [0] * 5, float); T = np.array(meta["T_base_cam"])
gray = cv2.cvtColor(cv2.imread(os.path.join(a.scene, "rgb.png")), cv2.COLOR_BGR2GRAY)
c, ids, _ = cv2.aruco.detectMarkers(gray, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
                                    parameters=cv2.aruco.DetectorParameters_create())
s = 0.03988
obj = np.array([[-s/2, s/2, 0], [s/2, s/2, 0], [s/2, -s/2, 0], [-s/2, -s/2, 0]], np.float32)
m = None
for cc, i in zip(c or [], [] if ids is None else ids.ravel()):
    if i != 20:
        ok, rv, tv = cv2.solvePnP(obj, cc.reshape(4, 2), K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        m = T[:3, :3] @ tv.ravel() + T[:3, 3]
if m is None:
    sys.exit("table marker not visible")
p = np.array([m[0] + OFFSET[0], m[1] + OFFSET[1], m[2] + TIP_ABOVE_TABLE_M])
print(f"marker at {m.round(3)}; placing at {p.round(3)} (reach {np.hypot(*p[:2]):.3f} m)")
d = [0.0, 0.0, -1.0]
json.dump({"generated_by": "place_left_of_marker.py", "table_z_base": float(m[2]), "targets": [
    {"name": "place", "position_base": p.tolist(), "approach_base": d, "gripper_width_m": HOLD_W},
    {"name": "release", "position_base": p.tolist(), "approach_base": d, "gripper_width_m": OPEN_W},
    {"name": "retreat", "position_base": (p + [0, 0, 0.06]).tolist(), "approach_base": d, "gripper_width_m": OPEN_W}]},
    open(a.out, "w"), indent=1)
