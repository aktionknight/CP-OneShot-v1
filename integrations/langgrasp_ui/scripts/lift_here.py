#!/usr/bin/env python3
"""Test helper: fingertips straight up LIFT_M from where they are now
(by FK of the captured joints), same tilt; gripper unchanged."""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ik as IK
LIFT_M = 0.04
ap = argparse.ArgumentParser(); ap.add_argument("--scene"); ap.add_argument("--out"); a = ap.parse_args()
meta = json.load(open(os.path.join(a.scene, "meta.json")))
j = meta["joints"]; q = np.array(list(j.values()) if isinstance(j, dict) else j, float)
chain = IK.parse_urdf(os.path.expanduser("~/ros2_ws/src/SO-100-arm/so_arm_100_description/urdf/so_arm_100_5dof.urdf"))
p, R = IK.tcp_pose(chain, q)
json.dump({"generated_by": "lift_here.py", "targets": [{"name": "lift", "position_base": (p + [0, 0, LIFT_M]).tolist(),
           "approach_base": (R @ IK.TOOL_AXIS).tolist()}]}, open(a.out, "w"), indent=1)
print("fingertips now", p.round(4), "-> up", LIFT_M)
