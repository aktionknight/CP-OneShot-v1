"""The robot side of the contract: capture a scene, execute a grasp.

The ML side does not need to know any of this -- it needs two calls:

    scene  = robot.capture()                 # -> SceneInput, calibrated
    robot.execute_grasp(decision.best)       # -> bool

Everything else here is the implementation behind those two.

Requires the arm and camera to be running:
    ros2 launch so_arm_100_bringup hardware.launch.py serial_port:=/dev/ttyACM0
    ros2 launch realsense2_camera rs_launch.py rgb_camera.color_profile:=1280x720x30
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np

if __package__:
    from . import contracts
else:
    import contracts

SceneInput = contracts.SceneInput
GraspCandidate = contracts.GraspCandidate
JOINT_NAMES, JOINT_LIMITS = contracts.JOINT_NAMES, contracts.JOINT_LIMITS
load_handeye = contracts.load_handeye
GRIPPER_CLOSED_RAD, GRIPPER_OPEN_RAD = contracts.GRIPPER_CLOSED_RAD, contracts.GRIPPER_OPEN_RAD

COLOR_TOPIC = "/camera/camera/color/image_raw"
DEPTH_TOPIC = "/camera/camera/aligned_depth_to_color/image_raw"
INFO_TOPIC = "/camera/camera/color/camera_info"
ARM_TOPIC = "/arm_controller/joint_trajectory"
GRIPPER_ACTION = "/gripper_controller/gripper_cmd"
BASE_FRAME, HAND_FRAME = "base_link", "Fixed_Gripper"

DEPTH_SCALE_16U = 0.001      # the aligned depth topic publishes 16UC1 in mm


def image_to_bgr(msg) -> np.ndarray:
    """ROS Image -> BGR uint8, without cv_bridge (which is a packaging
    headache and does nothing we need here)."""
    import cv2
    buf = np.frombuffer(msg.data, np.uint8)
    h, w, enc = msg.height, msg.width, msg.encoding
    rows = buf.reshape(h, msg.step)
    if enc == "rgb8":
        return cv2.cvtColor(rows[:, :w * 3].reshape(h, w, 3).copy(), cv2.COLOR_RGB2BGR)
    if enc == "bgr8":
        return rows[:, :w * 3].reshape(h, w, 3).copy()
    raise ValueError(f"unhandled colour encoding {enc}")


def depth_to_metres(msg) -> np.ndarray:
    """ROS depth Image -> float32 metres, NaN where the sensor returned
    nothing. Zero means 'no measurement', NOT 'surface at zero distance' --
    treating 0 as a real reading is a classic way to grasp at the camera."""
    h, w, enc = msg.height, msg.width, msg.encoding
    buf = np.frombuffer(msg.data, np.uint8).reshape(h, msg.step)
    if enc in ("16UC1", "mono16"):
        d = buf[:, :w * 2].reshape(h, w, 2).view(np.uint16).reshape(h, w)
        out = d.astype(np.float32) * DEPTH_SCALE_16U
    elif enc == "32FC1":
        out = buf[:, :w * 4].reshape(h, w, 4).view(np.float32).reshape(h, w).copy()
    else:
        raise ValueError(f"unhandled depth encoding {enc}")
    out[out <= 0.0] = np.nan
    return out


class RobotClient:
    def __init__(self, require_calibration: bool = True):
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import JointState
        from trajectory_msgs.msg import JointTrajectory
        from tf2_ros import Buffer, TransformListener

        if not rclpy.ok():
            rclpy.init()
        self._rclpy = rclpy
        self.node = Node("langgrasp_robot_client")
        self._s = {}
        self.node.create_subscription(JointState, "/joint_states",
                                      lambda m: self._s.__setitem__("js", m), 10)
        self.arm_pub = self.node.create_publisher(JointTrajectory, ARM_TOPIC, 10)
        self.tf = Buffer()
        self._tfl = TransformListener(self.tf, self.node)
        self.T_base_cam = load_handeye() if require_calibration else None

    def _spin(self, seconds: float) -> None:
        end = time.time() + seconds
        while time.time() < end:
            self._rclpy.spin_once(self.node, timeout_sec=0.02)

    def _wait(self, key: str, timeout: float = 10.0) -> bool:
        end = time.time() + timeout
        while time.time() < end:
            self._rclpy.spin_once(self.node, timeout_sec=0.05)
            if key in self._s:
                return True
        return False

    # ---------------------------------------------------------------- input
    def capture(self, timeout: float = 10.0) -> SceneInput:
        """One synchronised, calibrated RGB-D observation."""
        from ml_pipeline.ros_camera import capture_ros

        observation = capture_ros("", self.T_base_cam, timeout=timeout)
        scene = SceneInput(
            rgb=observation.rgb, depth=observation.depth, K=observation.K,
            dist=observation.dist, T_base_cam=observation.T_base_cam,
            stamp=observation.stamp)
        scene.validate()
        return scene

    def joints(self) -> Optional[np.ndarray]:
        if not self._wait("js", 5.0):
            return None
        d = dict(zip(self._s["js"].name, self._s["js"].position))
        if not all(j in d for j in JOINT_NAMES):
            return None
        return np.array([d[j] for j in JOINT_NAMES])

    # --------------------------------------------------------------- output
    def move_joints(self, target: np.ndarray, seconds: float = 3.0) -> bool:
        """Publish a trajectory and wait for arrival. Clamps to URDF limits."""
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
        tgt = np.array([np.clip(v, *JOINT_LIMITS[n])
                        for v, n in zip(target, JOINT_NAMES)])
        traj = JointTrajectory()
        traj.joint_names = list(JOINT_NAMES)
        pt = JointTrajectoryPoint()
        pt.positions = [float(v) for v in tgt]
        pt.time_from_start.sec = int(seconds)
        pt.time_from_start.nanosec = int((seconds % 1) * 1e9)
        traj.points = [pt]
        # DDS discovery: a trajectory published before the controller has
        # subscribed is silently dropped, which looks exactly like the arm
        # ignoring every other command.
        t0 = time.time()
        while self.arm_pub.get_subscription_count() == 0 and time.time() - t0 < 5:
            self._rclpy.spin_once(self.node, timeout_sec=0.05)
        if self.arm_pub.get_subscription_count() == 0:
            return False
        self.arm_pub.publish(traj)
        end = time.time() + seconds + 4
        while time.time() < end:
            self._rclpy.spin_once(self.node, timeout_sec=0.05)
            cur = self.joints()
            if cur is not None and np.max(np.abs(cur - tgt)) < 0.06:
                return True
        return False

    def set_gripper(self, rad: float, timeout: float = 6.0) -> bool:
        from control_msgs.action import ParallelGripperCommand
        from rclpy.action import ActionClient
        from sensor_msgs.msg import JointState
        cli = ActionClient(self.node, ParallelGripperCommand, GRIPPER_ACTION)
        if not cli.wait_for_server(timeout_sec=5.0):
            return False
        goal = ParallelGripperCommand.Goal()
        goal.command = JointState()
        goal.command.name = ["Gripper"]
        goal.command.position = [float(rad)]
        fut = cli.send_goal_async(goal)
        self._rclpy.spin_until_future_complete(self.node, fut, timeout_sec=timeout)
        handle = fut.result()
        if handle is None or not handle.accepted:
            return False
        res = handle.get_result_async()
        self._rclpy.spin_until_future_complete(self.node, res, timeout_sec=timeout)
        return res.result() is not None

    def open_gripper(self) -> bool:
        return self.set_gripper(GRIPPER_OPEN_RAD)

    def close_gripper(self) -> bool:
        # Closing onto an object ALWAYS reports failure: the controller sees
        # a stall, which is exactly what gripping something feels like.
        # Treat stall-on-close as success, not as an error.
        self.set_gripper(GRIPPER_CLOSED_RAD)
        return True

    # ---------------------------------------------------------------- grasp
    def execute_grasp(self, g: GraspCandidate, standoff_m: float = 0.06,
                      lift_m: float = 0.05) -> bool:
        """Pre-shape, approach along -approach, close, lift.

        Needs an IK solver to turn a Cartesian pose into joint angles. The
        arm ships one (so_arm_100_5dof_arm_ikfast_plugin); wire it in at the
        marked point. Until then this raises before sending any command.
        """
        ok, why = g.platform_filter()
        if not ok:
            raise ValueError(f"grasp rejected by platform filter: {why}")

        # --- IK goes here -------------------------------------------------
        # a = g.approach_base / np.linalg.norm(g.approach_base)
        # pre = g.position_base - a * standoff_m
        # q_pre    = solve_ik(pre,                a, g.roll_rad)
        # q_grasp  = solve_ik(g.position_base,    a, g.roll_rad)
        # q_lift   = solve_ik(g.position_base + np.array([0,0,lift_m]), a, g.roll_rad)
        # if any(q is None for q in (q_pre, q_grasp, q_lift)): return False
        # if not self.set_gripper(contracts.grasp_preshape_rad(g.width_m)): return False
        # self.move_joints(q_pre,   3.0)
        # self.move_joints(q_grasp, 2.0)
        # self.close_gripper()
        # self.move_joints(q_lift,  2.0)
        # return True
        raise NotImplementedError(
            "wire in the IK solver at the marked point in execute_grasp()")

    def shutdown(self) -> None:
        self.node.destroy_node()
        if self._rclpy.ok():
            self._rclpy.shutdown()
