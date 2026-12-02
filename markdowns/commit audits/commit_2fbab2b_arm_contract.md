# SO-ARM100 contract integration audit

Base commit `2fbab2b`. The user asked to configure the current pipeline for the new specifications supplied in `langgrasp_contract/`.

| Objective | Acceptance check | Observed evidence | Result |
| --- | --- | --- | --- |
| Use the measured platform geometry | Apply the measured jaw range, reach and elevation before scoring. Reject approaches outside the radial shoulder plane. | The ML constants import the supplied measurements. The adapter regression accepts a 120 mm grasp and discards a 146 mm candidate and a backwards approach. The supplied self-test checks the gripper conversion and platform limits. | Pass |
| Integrate the typed Python handoff | Feed a pre-parsed task and RGB-D observation to the existing inference path and return the contract result with rankings and feasibility counts. | The integration regression exercises an explicit transform override and checks the accepted result, counts, ranking and score. Its parser stub fails if the task is parsed again. | Pass |
| Use measured hand-eye calibration and valid depth | Read the robot calibration JSON, refuse a mismatched base frame and require a transform for a robot decision. | The CLI regression records the supplied matrix and rejects a wrong frame. The adapter regression refuses an uncalibrated scene. Input validation requires aligned float32 metre depth and the pipeline checks valid target depth support. | Pass |
| Reuse synchronized capture | The robot client gets a synchronized RGB-D observation through the existing ROS capture path and preserves the source timestamp. | The robot client delegates to `capture_ros` and passes through the timeout and hand-eye transform. The new mocked capture assertions check the arguments and timestamp. | Pass |
| Preserve semantic ranking and refusal | Apply the semantic margin after platform and contact filtering, normalize before fusion and refuse execution when the score threshold is absent. | The ranking and part-contact regressions pass. The adapter regression refuses a missing measured score threshold. The model recipe was revised for the changed score distribution. | Pass |
| Prevent motion while IK is unavailable | Calling the robot execution stub issues no gripper command. | The adapter regression supplies a gripper stub that fails if called and confirms the expected IK error. | Pass |
| Deliver an importable adapter and scoped change | Package the contract alongside the ML pipeline and exclude earlier unrelated edits. | The contract package is included in setuptools discovery. The integrated tests import the adapter and robot API. The existing singleton edit in the instruction parser and generated artifacts are outside the candidate scope. | Pass |

Overall verdict is pass for the integration scope. The primary agent implemented the changes after a read-only Relay exploration. An independent final auditor reran `python -B -m pytest -q` with 19 passing tests, ran the supplied contract self-test successfully, and observed a clean whitespace check apart from line-ending notices.

The pipeline now supports the supplied typed handoff and measured platform limits. The ROS CLI source and RobotClient share approximate-time synchronization. Physical hand-eye calibration, live RGB-D synchronization on the robot, and robot motion and lift remain unverified. IK is still a guarded stub.
