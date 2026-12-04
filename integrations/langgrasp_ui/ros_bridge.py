"""ROS 2 connection for the interface. Degrades to a dummy if ROS is absent,
so the UI can be developed and demonstrated without the robot."""
from __future__ import annotations

import threading
import time
from typing import Optional

import numpy as np

COLOR_TOPIC = "/camera/camera/color/image_raw"
DEPTH_TOPIC = "/camera/camera/aligned_depth_to_color/image_raw"
INFO_TOPIC = "/camera/camera/color/camera_info"
ARM_TOPIC = "/arm_controller/joint_trajectory"
GRIPPER_ACTION = "/gripper_controller/gripper_cmd"
JOINT_NAMES = ["Shoulder_Rotation", "Shoulder_Pitch", "Elbow",
               "Wrist_Pitch", "Wrist_Roll"]


def _bgr(msg):
    import cv2
    buf = np.frombuffer(msg.data, np.uint8)
    h, w, enc = msg.height, msg.width, msg.encoding
    rows = buf.reshape(h, msg.step)
    if enc == "rgb8":
        return cv2.cvtColor(rows[:, :w*3].reshape(h, w, 3).copy(), cv2.COLOR_RGB2BGR)
    if enc == "bgr8":
        return rows[:, :w*3].reshape(h, w, 3).copy()
    raise ValueError(f"unhandled colour encoding {enc}")


def _depth_m(msg):
    h, w, enc = msg.height, msg.width, msg.encoding
    buf = np.frombuffer(msg.data, np.uint8).reshape(h, msg.step)
    if enc in ("16UC1", "mono16"):
        d = buf[:, :w*2].reshape(h, w, 2).view(np.uint16).reshape(h, w)
        out = d.astype(np.float32) * 0.001
    elif enc == "32FC1":
        out = buf[:, :w*4].reshape(h, w, 4).view(np.float32).reshape(h, w).copy()
    else:
        raise ValueError(f"unhandled depth encoding {enc}")
    out[out <= 0.0] = np.nan      # 0 means NO MEASUREMENT, not zero distance
    return out


class DummyBridge:
    """No ROS. Synthetic camera so the UI is fully usable offline."""
    kind = "dummy"

    def __init__(self):
        self.t0 = time.time()
        self._q = np.zeros(5)
        self._g = 0.0

    def status(self):
        return {"kind": "dummy", "ros": False, "camera": True,
                "joints": {n: float(v) for n, v in zip(JOINT_NAMES, self._q)},
                "gripper": self._g,
                "calibrated": False, "fps": 10.0,
                "note": "ROS not connected - synthetic camera, arm commands ignored"}

    def frame(self):
        t = time.time() - self.t0
        img = np.full((480, 640, 3), 40, np.uint8)
        img[:, :, 0] = (np.linspace(0, 255, 640)[None, :]).astype(np.uint8)
        cx = int(320 + 180 * np.sin(t * 0.7))
        cy = int(240 + 90 * np.cos(t * 0.5))
        img[max(0, cy-28):cy+28, max(0, cx-28):cx+28] = (60, 60, 230)
        return img

    def capture_rgbd(self):
        return self.frame(), self.depth()

    def depth(self):
        return np.full((480, 640), 0.40, np.float32)

    def intrinsics(self):
        return (np.array([[643., 0, 320.], [0, 642., 240.], [0, 0, 1.]]), np.zeros(5))

    def joints(self):
        return self._q.copy()

    def move(self, q, seconds=3.0):
        # Same contract as RosBridge.move: return the joints actually reached.
        self._q = np.asarray(q, float).copy()
        time.sleep(min(seconds, 0.4))
        return self._q.copy()

    def send(self, q, seconds=0.5):
        self._q = np.asarray(q, float).copy()
        return True

    def gripper_pos(self):
        return self._g

    def gripper(self, rad, wait=True):
        self._g = float(rad)
        return True

    def shutdown(self):
        pass


class RosBridge:
    """Real ROS 2 connection, spun on a background thread."""
    kind = "ros"

    def __init__(self):
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image, CameraInfo, JointState
        from trajectory_msgs.msg import JointTrajectory
        self._rclpy = rclpy
        if not rclpy.ok():
            rclpy.init()
        self.node = Node("langgrasp_ui")
        self._s, self._lock = {}, threading.Lock()
        self._fps_t, self._fps = [], 0.0

        def on_rgb(m):
            with self._lock:
                self._s["rgb"] = m
                self._s["rgb_received"] = time.monotonic()
            now = time.time()
            self._fps_t.append(now)
            self._fps_t[:] = [t for t in self._fps_t if now - t < 2.0]
            self._fps = len(self._fps_t) / 2.0

        def on_depth(m):
            with self._lock:
                self._s["depth"] = m
                self._s["depth_received"] = time.monotonic()

        def on_joints(m):
            with self._lock:
                self._s["js"] = m
                self._s["js_received"] = time.monotonic()

        self.node.create_subscription(Image, COLOR_TOPIC, on_rgb, qos_profile_sensor_data)
        self.node.create_subscription(Image, DEPTH_TOPIC,
                                      on_depth,
                                      qos_profile_sensor_data)
        self.node.create_subscription(CameraInfo, INFO_TOPIC,
                                      lambda m: self._s.__setitem__("info", m),
                                      qos_profile_sensor_data)
        self.node.create_subscription(JointState, "/joint_states",
                                      on_joints, 10)
        self.arm_pub = self.node.create_publisher(JointTrajectory, ARM_TOPIC, 10)

        self._stop = False
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()

    def _spin(self):
        while not self._stop and self._rclpy.ok():
            self._rclpy.spin_once(self.node, timeout_sec=0.05)

    def status(self):
        q = self.joints()
        return {"kind": "ros", "ros": True,
                "camera": "rgb" in self._s,
                "depth": "depth" in self._s,
                "joints": ({n: float(v) for n, v in zip(JOINT_NAMES, q)}
                           if q is not None else None),
                "gripper": self.gripper_pos(),
                "arm_connected": q is not None,
                "subscribers": self.arm_pub.get_subscription_count(),
                "fps": round(self._fps, 1)}

    def frame(self):
        with self._lock:
            m = self._s.get("rgb")
        return _bgr(m) if m is not None else None

    def capture_rgbd(self):
        with self._lock:
            rgb = self._s.get("rgb")
            depth = self._s.get("depth")
            now = time.monotonic()
            if (rgb is None or depth is None
                    or now - min(self._s["rgb_received"], self._s["depth_received"]) > 1.0):
                raise RuntimeError("no recent RGB-D frames")
            colour_stamp, depth_stamp = rgb.header.stamp, depth.header.stamp
            skew = ((colour_stamp.sec - depth_stamp.sec)
                    + (colour_stamp.nanosec - depth_stamp.nanosec) * 1e-9)
            if abs(skew) > 0.05:
                raise RuntimeError("RGB and aligned depth timestamps differ by more than 50 ms")
        return _bgr(rgb), _depth_m(depth)

    def depth(self):
        m = self._s.get("depth")
        return _depth_m(m) if m is not None else None

    def intrinsics(self):
        m = self._s.get("info")
        if m is None:
            return None, None
        return (np.array(m.k, float).reshape(3, 3),
                np.array(m.d, float) if len(m.d) else np.zeros(5))

    def joints(self):
        with self._lock:
            m = self._s.get("js")
            if m is None or time.monotonic() - self._s["js_received"] > 1.0:
                return None
        d = dict(zip(m.name, m.position))
        if not all(j in d for j in JOINT_NAMES):
            return None
        return np.array([d[j] for j in JOINT_NAMES])

    def gripper_pos(self):
        m = self._s.get("js")
        if m is None:
            return None
        d = dict(zip(m.name, m.position))
        return float(d["Gripper"]) if "Gripper" in d else None

    def efforts(self):
        """Servo load per arm joint, % of max (from /joint_states effort)."""
        m = self._s.get("js")
        if m is None or not len(m.effort):
            return None
        d = dict(zip(m.name, m.effort))
        return np.array([float(d.get(j, 0.0)) for j in JOINT_NAMES])

    def send(self, q, seconds=0.5):
        """Fire-and-forget trajectory, for jogging. No settle wait."""
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
        if self.arm_pub.get_subscription_count() == 0:
            return False
        traj = JointTrajectory()
        traj.joint_names = list(JOINT_NAMES)
        pt = JointTrajectoryPoint()
        pt.positions = [float(v) for v in q]
        pt.time_from_start.sec = int(seconds)
        pt.time_from_start.nanosec = int((seconds % 1) * 1e9)
        traj.points = [pt]
        self.arm_pub.publish(traj)
        return True

    def move(self, q, seconds=3.0):
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
        traj = JointTrajectory()
        traj.joint_names = list(JOINT_NAMES)
        pt = JointTrajectoryPoint()
        pt.positions = [float(v) for v in q]
        pt.time_from_start.sec = int(seconds)
        pt.time_from_start.nanosec = int((seconds % 1) * 1e9)
        traj.points = [pt]
        # DDS discovery: publishing before the controller subscribes is a
        # silent no-op, which looks exactly like the arm ignoring commands.
        t0 = time.time()
        while self.arm_pub.get_subscription_count() == 0 and time.time() - t0 < 5:
            time.sleep(0.05)
        if self.arm_pub.get_subscription_count() == 0:
            return False
        self.arm_pub.publish(traj)
        goal = np.asarray(q, float)
        t_pub = time.time()
        end = t_pub + seconds + 6.0
        last, t_prev, still = None, t_pub, 0.0
        while time.time() < end:
            time.sleep(0.05)
            cur = self.joints()
            if cur is None:
                continue
            now = time.time()
            if np.max(np.abs(cur - goal)) < 0.02:
                return cur                      # converged tightly, done
            # These servos stop a little short under load. Once motion has
            # ceased, waiting longer changes nothing -- report where the arm
            # actually is and let the caller judge it in millimetres.
            if last is not None and np.max(np.abs(cur - last)) < 0.0035:
                still += now - t_prev
            else:
                still = 0.0
            last, t_prev = cur, now
            if still > 0.6 and now - t_pub > seconds:
                return cur
        return last if last is not None else self.joints()

    def gripper(self, rad, wait=True):
        from control_msgs.action import ParallelGripperCommand
        from rclpy.action import ActionClient
        from sensor_msgs.msg import JointState
        # One client for the node's lifetime; a new one per jog click leaks.
        if getattr(self, "_gcli", None) is None:
            self._gcli = ActionClient(self.node, ParallelGripperCommand,
                                      GRIPPER_ACTION)
        cli = self._gcli
        if not cli.wait_for_server(timeout_sec=4.0):
            return False
        goal = ParallelGripperCommand.Goal()
        goal.command = JointState()
        goal.command.name = ["Gripper"]
        goal.command.position = [float(rad)]
        cli.send_goal_async(goal)
        if wait:
            time.sleep(2.0)  # closing on an object always reports failure
        return True

    def shutdown(self):
        # Stop the spin thread BEFORE destroying the node; destroying it under
        # a running spin_once is what aborted with a core dump on Ctrl-C.
        self._stop = True
        try:
            self._thread.join(timeout=1.0)
        except Exception:
            pass
        try:
            self.node.destroy_node()
        except Exception:
            pass
        try:
            if self._rclpy.ok():
                self._rclpy.shutdown()
        except Exception:
            pass


def connect() -> object:
    try:
        return RosBridge()
    except Exception as e:
        print(f"[bridge] ROS unavailable ({type(e).__name__}: {e}) -- dummy mode")
        return DummyBridge()
