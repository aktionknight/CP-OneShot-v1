# LangGrasp Control Interface

Browser UI that connects to the camera and ROS 2, runs your ML script,
turns its JSON targets into joint angles with inverse kinematics, and —
**only after you click Execute** — moves the arm.

```
capture scene  →  run ML script  →  targets.json  →  IK  →  review  →  execute
```

Standard library only. Nothing to `pip install` into your ROS environment.

---

## Run it

```bash
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
python3 server.py
```

Open **http://localhost:8080** in Windows. WSL2 forwards localhost, so no
X server and no extra setup.

With the arm and camera already running:

```bash
ros2 launch so_arm_100_bringup hardware.launch.py serial_port:=/dev/ttyACM0
ros2 launch realsense2_camera rs_launch.py rgb_camera.color_profile:=1280x720x30
```

Without ROS it falls back to a synthetic camera so the whole UI still works:

```bash
python3 server.py --no-ros --urdf test_arm.urdf
```

Options: `--port 9000`, `--urdf /path/to/so_arm_100_5dof.urdf`.

---

## Writing an ML script

Put a `.py` in `scripts/`. The server calls it:

```bash
python3 -I your_script.py --scene <dir> --out <targets.json>
```

`--scene` contains a freshly captured observation:

| file | contents |
|---|---|
| `rgb.png` | BGR image |
| `depth.npy` | float32 **metres**, `NaN` where the sensor returned nothing |
| `meta.json` | `K`, `dist`, `T_base_cam`, current joints, timestamp |

Write this to `--out`:

```json
{
  "instruction": "pick up the red block",
  "targets": [
    {"name": "pregrasp",
     "position_base":  [0.185, 0.042, 0.118],
     "approach_base":  [0.97, 0.22, 0.0],
     "gripper_width_m": 0.060},
    {"name": "grasp",
     "position_base":  [0.215, 0.049, 0.118],
     "approach_base":  [0.97, 0.22, 0.0],
     "gripper_width_m": 0.060},
    {"name": "close", "position_base": [0.215, 0.049, 0.118],
     "approach_base": [0.97, 0.22, 0.0], "gripper_width_m": 0.0},
    {"name": "lift",  "position_base": [0.215, 0.049, 0.168],
     "approach_base": [0.97, 0.22, 0.0], "gripper_width_m": 0.0}
  ]
}
```

- `position_base` — **required**, metres in `base_link`
- `approach_base` — optional; the direction the gripper travels. Omit it and
  IK solves position only, using the spare DoF to stay near the current pose
- `gripper_width_m` — optional, 0 … 0.145. Set before the move
- `name` — optional, for the table

`scripts/example_red_block.py` is a complete working example: it finds the
reddest blob, deprojects it through depth, transforms camera → base, and
emits a four-waypoint grasp. Replace the detection with your model.

---

## What the arm can actually do

The IK enforces these; it will refuse rather than approximate.

- **5-DoF.** You get position (3) and approach direction (2). The roll about
  the approach axis is whatever the arm gives you.
- **No top-down grasps.** Approaches are near-horizontal.
- **Approach azimuth isn't yours to choose** — it's fixed by where the object
  is relative to the base. Point the approach outward from the base.
- Reach **0.08 – 0.31 m** from the base origin.
- Gripper **0 – 0.145 m**, non-linear in joint angle.

---

## The gripper axis selector

Next to **Solve IK**. It's the direction the jaws point, expressed in the
`Fixed_Gripper` frame, and the solver needs it to interpret `approach_base`.

**If every waypoint reports "cannot achieve that approach", try another
axis.** That is by far the commonest cause, and cycling the six options
takes seconds. Once you know which is right it does not change.

---

## Reading a failed solve

The reason is specific, not just "failed":

| message | meaning |
|---|---|
| `target 1.500 m from base — likely outside the workspace` | too far; the position is wrong, probably a frame error |
| `joints at limit: Shoulder_Rotation, Elbow` | in range but the arm can't fold that way |
| `5-DoF arm cannot achieve that approach at that position` | position fine, approach impossible — usually too close to top-down |

**Execute stays disabled unless every waypoint is reachable.** The arm will
not run a partial plan.

---

## Accuracy

| source | error |
|---|---|
| hand-eye calibration | 2.6 mm median, 4.7 mm worst |
| IK convergence | 0.8 mm median, 1.2 mm tolerance |
| **total** | **≈3.4 mm**, against a 5 mm grasp budget |

The calibration is valid only for the camera's current physical position.
**If the camera is bumped, it is void** — re-run `calib_sweep.py`.

---

## Files

| file | purpose |
|---|---|
| `server.py` | HTTP server, script runner, orchestration |
| `ik.py` | URDF parser, FK, analytic Jacobian, damped-least-squares IK |
| `ros_bridge.py` | ROS 2 connection, with offline fallback |
| `static/index.html` | the UI |
| `scripts/` | your ML scripts |
| `work/` | manual previews in `scene/` and isolated capture artifacts in `runs/<run-id>/` |

Nothing about the arm's geometry is hard-coded — `ik.py` parses the URDF at
startup, so if the model changes the solver follows.

---

## Known gaps

- **The gripper's URDF limits are stale**: the URDF says `-0.1792 … 1.5708`,
  the real range is `-1.55 … 0.50`. The interface commands the gripper
  directly so it works, but MoveIt would clamp.
- **No collision checking.** Waypoints are reached by joint interpolation;
  a path between two reachable points can still hit something.
- **Scripts run with a 180 s timeout** and are not sandboxed. They execute
  as you, with your filesystem access.

### Semantic grasp runs

Capture & Run checks fresh aligned RGB-D and runs the bundled camera drift guard
before ML inference. Save the reference image after hand-eye calibration with
`python3 scripts/camera_drift_guard.py ref <calibration-image>`. A missing
reference or inconclusive comparison stops the semantic run.

For a named required or forbidden part, Solve IK checks the selected approach,
jaw axis and contact midpoint with the arm's fixed-jaw compensation. The arm
closes only after feedback confirms that pose. Whole-object requests still use
depth geometry and keep the existing compatible approach options. The interface
consumes each plan on Execute. Solve again for another execution, or Capture &
Run again if the scene changed. A completed motion reports waypoint completion.
Use the outcome controls to record whether the object lifted and stayed held.
