#!/usr/bin/env python3
"""Close the gripper where the fingertips are now, then lift straight up."""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ik as IK
CLOSE_W, LIFT_M = float(os.environ.get("CLOSE_W", "0.008")), 0.06
ap = argparse.ArgumentParser(); ap.add_argument("--scene"); ap.add_argument("--out"); a = ap.parse_args()
meta = json.load(open(os.path.join(a.scene, "meta.json")))
q = np.array(list(meta["joints"].values()), float)
chain = IK.parse_urdf(os.path.expanduser("~/ros2_ws/src/SO-100-arm/so_arm_100_description/urdf/so_arm_100_5dof.urdf"))
p, R = IK.tcp_pose(chain, q); d = (R @ IK.TOOL_AXIS).tolist()
json.dump({"generated_by": "close_lift.py", "targets": [
    {"name": "close", "position_base": p.tolist(), "approach_base": d, "gripper_width_m": CLOSE_W},
    {"name": "lift", "position_base": (p + [0, 0, LIFT_M]).tolist(), "approach_base": d, "gripper_width_m": CLOSE_W}]},
    open(a.out, "w"), indent=1)
print("close at", p.round(4), "then lift", LIFT_M)
