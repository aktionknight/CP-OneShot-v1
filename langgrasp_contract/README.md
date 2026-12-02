# LangGrasp — ML ⇄ Robot Interface

Everything the perception/ML side needs to drive the SO-ARM100.
**All numbers measured on the physical arm, 2026-12-02.**

---

## Start here

```bash
pip install numpy
python3 langgrasp_contract/selftest.py  # run from the repository root
```

It should print `ALL CHECKS PASSED`. It also demonstrates, with numbers, the
two mistakes that make this kind of pipeline *appear* to work while being
broken.

---

## Files

| file | what it is |
|---|---|
| `contracts.py` | constants, data structures, scoring. **The agreement.** |
| `pipeline.py` | adapter to the current ML pipeline |
| `robot_api.py` | capture a scene / execute a grasp — already written |
| `selftest.py` | conformance tests, runnable with no hardware |
| `example_handeye.json` | shape of the calibration file (real one is on the robot) |

---

## Your job

```python
from langgrasp_contract import pipeline
from langgrasp_contract.contracts import SceneInput, ParsedTask, DecisionResult

result = pipeline.run(scene, task, T_base_cam, threshold=measured_threshold)
```

`run()` uses the existing Grounding DINO, Gemini, SAM2, side-grasp sampler
and CLIP stages. It accepts an already parsed task. An explicit
`T_base_cam` overrides the scene transform. Supply a measured threshold for
the current model recipe before expecting `execute=True`. The CLI also accepts
`--handeye` to load the robot's default calibration file, or
`--handeye PATH` to load an explicitly selected calibration.

---

## The two things that break this silently

### 1. `normalise_semantic()` is not optional

Raw CLIP similarities across a candidate set span roughly **0.21–0.27**.
Geometric scores span **0.2–0.9**. Add them naively and the semantic term
cannot move the argmax — the pipeline runs, reports success, and ignores
your language input completely. From `selftest.py`:

```
cand     geom  clip_raw    naive   normed   fixed
0       0.760     0.214    0.487    0.228   0.494
1       0.710     0.258    0.484    0.664   0.687
2       0.660     0.271    0.466    0.776   0.718   <- correct answer
3       0.610     0.226    0.418    0.331   0.471
```

Naive scoring picks candidate 0 — the best *geometric* grasp — every time.
Normalised scoring picks candidate 2, the one the language asked for.

Return raw similarities from `semantic_scores()`; `run()` normalises.

### 2. Filter before you score

The arm is **5-DoF with coplanar pitch joints**:

- **approach azimuth is not selectable** — it is fixed by where the object
  is. You cannot decide to come at a cup from its left.
- **top-down grasping is impossible.** Approaches are near-horizontal,
  within `APPROACH_ELEVATION_MAX_DEG = 15°`.

Call `candidate.platform_filter()` *before* scoring. Score first and your
best candidate is routinely one the arm cannot reach.

---

## Measured platform constants

| constant | value | note |
|---|---|---|
| `REACH_MAX_M` | 0.31 | from base origin |
| `REACH_MIN_M` | 0.08 | inside this the arm folds into itself |
| `APPROACH_ELEVATION_MAX_DEG` | 15.0 | no top-down grasps |
| `GRIPPER_WIDTH_MAX_M` | **0.145** | **measured — was 0.045, a guess** |
| `GRIPPER_WIDTH_MIN_M` | 0.000 | jaws touch |
| `POSITION_TOLERANCE_M` | 0.005 | |
| `CALIBRATION_ACCURACY_M` | 0.0026 | 2.6 mm median, 4.7 mm worst |

**The gripper number changed by 3×.** The old value would have rejected
every object wider than 45 mm — most of what's on the table. If your code
has `0.045` hard-coded anywhere, remove it.

Opening is **not linear** in joint angle (the jaw is a lever). Always go
through `gripper_rad_for_width()`:

```
  0 mm -> -1.550 rad        80 mm -> -0.619 rad
 20 mm -> -1.321 rad       120 mm -> +0.000 rad
 45 mm -> -1.034 rad       145 mm -> +0.500 rad
```

---

## Frames

```
base_link   robot base. +x forward, +y left, +z up. Plan here.
camera      D455 colour optical frame. +z out of the lens. FIXED in space.
```

```python
from contracts import load_handeye, camera_to_base
T_base_cam = load_handeye()                 # ~/.ros/so_arm_handeye.json
pts_base   = camera_to_base(pts_cam, T_base_cam)
```

`load_handeye()` raises if the file is missing. **Do not substitute an
approximate transform** — a wrong one produces confident grasps in the
wrong place, which is worse than refusing.

The calibration is valid only for the camera's current physical position.
If the camera is bumped, it is void and must be re-run.

---

## Depth

Use the **aligned** topic, `/camera/camera/aligned_depth_to_color/image_raw`.
The raw depth topic is in the depth sensor's frame and does not correspond
pixel-for-pixel with colour.

Depth arrives as 16-bit millimetres; `robot_api.depth_to_metres()` converts
to float32 metres and sets invalid pixels to **NaN**. Zero means *no
measurement*, not *a surface at zero distance* — treating 0 as real is a
reliable way to grasp at the camera. `SceneInput.validate()` catches the
millimetre mistake.

---

## Refusing is a valid answer

`decide()` returns `execute=False` when nothing clears the threshold. That
is a correct outcome, not a failure — the confidence gate is a feature of
the system, not an obstacle.

Pick `threshold` from **your measured score distribution** on a held-out
set: the value separating successful grasps from unsuccessful ones. A
threshold chosen by intuition is not a confidence gate.

---

## Testing without the robot

```python
from contracts import SceneInput
import numpy as np
scene = SceneInput(rgb=np.zeros((720,1280,3), np.uint8),
                   depth=np.full((720,1280), 0.4, np.float32),
                   K=np.array([[643.,0,642.],[0,642.,365.],[0,0,1.]]),
                   dist=np.zeros(5),
                   T_base_cam=np.eye(4))
scene.validate()
```

Everything except `robot_api.py` runs without ROS. Develop and test against
recorded frames; you only need the arm for end-to-end runs.

---

## On the robot

```bash
ros2 launch so_arm_100_bringup hardware.launch.py serial_port:=/dev/ttyACM0
ros2 launch realsense2_camera rs_launch.py rgb_camera.color_profile:=1280x720x30
```

```python
from robot_api import RobotClient
robot = RobotClient()
scene = robot.capture()
result = pipeline.run(scene, task, threshold=measured_threshold)
if result.execute:
    robot.execute_grasp(result.best)
else:
    print("refused:", result.reason)
```

`execute_grasp()` needs an IK solver wired in at the marked point — the arm
ships `so_arm_100_5dof_arm_ikfast_plugin`. Until then it raises rather than
moving the arm somewhere arbitrary.

---

## Known gaps

- **IK is not wired into `execute_grasp()`.** Marked in the code.
- **Gripper URDF limits are stale**: the URDF says `-0.1792 … 1.5708`, the
  real range is `-1.55 … 0.50`. Direct action calls work; MoveIt will clamp
  and refuse to close the jaw until the URDF is corrected.
- **`effort` from the gripper action is uninitialised memory** (`1.3e+213`).
  Do not use it for contact detection.
- **Closing on an object always reports failure** — the controller reads the
  stall as an error, which is exactly what gripping something feels like.
  `close_gripper()` treats stall-on-close as success.
