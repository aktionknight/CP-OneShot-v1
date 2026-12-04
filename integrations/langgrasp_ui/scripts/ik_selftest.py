#!/usr/bin/env python3
"""Run this FIRST on the real arm, before trusting any grasp.

It reads the arm's CURRENT joint angles, computes where the gripper
therefore is, and emits that exact pose as the target. The arm is already
standing there, so IK must solve it -- by construction, with near-zero
error. If it does not, the URDF, the tool axis or the solver is wrong, and
every later target would be wrong too, silently.

It emits a second target 3 cm away, which must also solve.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ik as IK

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--urdf", default=os.path.expanduser(
    "~/ros2_ws/src/SO-100-arm/so_arm_100_description/urdf/so_arm_100_5dof.urdf"))
a = ap.parse_args()

meta = json.load(open(os.path.join(a.scene, "meta.json")))
if not meta.get("joints"):
    sys.exit("no joint state in the scene -- is the arm launch running?")

chain = IK.parse_urdf(a.urdf)
names = [j.name for j in IK.movable(chain)]
q = np.array([meta["joints"][n] for n in names], float)
print("current joints (deg):", np.degrees(q).round(1).tolist())

T = IK.fk(chain, q)
pos = T[:3, 3]
print(f"gripper is therefore at {pos.round(4).tolist()} m")
print(f"  reach radius {np.linalg.norm(pos[:2]):.3f} m, height {pos[2]:.3f} m")

print("\ntool axis candidates (direction the jaws point, in Fixed_Gripper):")
for nm, ax in (("+X", [1,0,0]), ("-X", [-1,0,0]), ("+Y", [0,1,0]),
               ("-Y", [0,-1,0]), ("+Z", [0,0,1]), ("-Z", [0,0,-1])):
    d = T[:3, :3] @ np.array(ax, float)
    el = np.degrees(np.arcsin(np.clip(abs(d[2]), -1, 1)))
    print(f"  {nm}: points {d.round(3).tolist()}  ({el:.0f} deg off horizontal)")
print("  -> pick the one that matches where the jaws physically point")

nudge = pos + np.array([0.0, 0.0, 0.03])
json.dump({
    "instruction": "IK self-test: the arm is already at target 0",
    "targets": [
        {"name": "current pose (must solve, ~0 mm)",
         "position_base": pos.tolist()},
        {"name": "3 cm higher",
         "position_base": nudge.tolist()},
    ]}, open(a.out, "w"), indent=1)
print(f"\nwrote 2 targets to {a.out}")
print("Expect waypoint 0 to solve with ~0 mm error. If it does not, the URDF")
print("path or the kinematics are wrong and nothing downstream can be trusted.")
