"""One-shot subscriber for an existing ROS 2 aligned RGB-D camera stream."""

import os
from time import monotonic

import numpy as np

from ml_pipeline.contracts import SceneInput
from ml_pipeline.scene_io import validate_scene


def image_array(message, dtype, channels=1):
    dtype = np.dtype(dtype).newbyteorder(">" if message.is_bigendian else "<")
    packed_width = message.width * channels * dtype.itemsize
    if (message.width <= 0 or message.height <= 0 or message.step < packed_width
            or len(message.data) != message.height * message.step):
        raise ValueError("Malformed ROS image dimensions or stride")
    return np.ndarray((message.height, message.width, channels), dtype=dtype,
                      buffer=bytes(message.data), strides=(message.step, channels * dtype.itemsize,
                                                           dtype.itemsize))


def decode_scene(instruction, transform, colour, depth, info):
    if colour.encoding not in {"rgb8", "bgr8"}:
        raise ValueError(f"Unsupported ROS colour encoding: {colour.encoding}")
    bgr = image_array(colour, "u1", 3)
    if colour.encoding == "rgb8":
        bgr = bgr[..., ::-1]
    if depth.encoding == "16UC1":
        metres = image_array(depth, "u2")[..., 0].astype(np.float32) * 0.001
    elif depth.encoding == "32FC1":
        metres = image_array(depth, "f4")[..., 0].astype(np.float32)
    else:
        raise ValueError(f"Unsupported ROS depth encoding: {depth.encoding}")
    metres[~np.isfinite(metres) | (metres <= 0)] = np.nan
    header = colour.header
    if (info.width != colour.width or info.height != colour.height
            or header.frame_id != info.header.frame_id
            or header.frame_id != depth.header.frame_id):
        raise ValueError("Expected depth and camera intrinsics aligned to the colour optical frame")
    if info.distortion_model not in {"plumb_bob", ""}:
        raise ValueError(f"Unsupported ROS lens distortion model: {info.distortion_model}")
    scene = SceneInput(
        instruction, bgr.copy(), metres, np.asarray(info.k, dtype=float).reshape(3, 3),
        np.asarray(info.d, dtype=float) if len(info.d) else np.zeros(5), transform,
        header.frame_id, header.stamp.sec + header.stamp.nanosec * 1e-9,
    )
    validate_scene(scene)
    return scene


def capture_ros(instruction, transform=None, *, timeout=10.0):
    import rclpy
    from message_filters import ApproximateTimeSynchronizer, Subscriber
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image

    topics = (
        (Image, os.environ.get("LANGGRASP_COLOR_TOPIC", "/camera/camera/color/image_raw")),
        (Image, os.environ.get("LANGGRASP_DEPTH_TOPIC", "/camera/camera/aligned_depth_to_color/image_raw")),
        (CameraInfo, os.environ.get("LANGGRASP_INFO_TOPIC", "/camera/camera/color/camera_info")),
    )
    context = Context()
    rclpy.init(context=context)
    try:
        node = rclpy.create_node("langgrasp_capture", context=context)
        try:
            frames = []
            subscribers = [Subscriber(node, msg, topic, qos_profile=qos_profile_sensor_data)
                           for msg, topic in topics]
            synchronizer = ApproximateTimeSynchronizer(subscribers, queue_size=10, slop=0.03)
            synchronizer.registerCallback(lambda *msgs: frames.append(msgs) if not frames else None)
            until = monotonic() + timeout
            executor = SingleThreadedExecutor(context=context)
            try:
                executor.add_node(node)
                while not frames and monotonic() < until:
                    executor.spin_once(timeout_sec=0.1)
            finally:
                executor.shutdown()
            if not frames:
                raise TimeoutError(f"No synchronized ROS colour, aligned depth and camera info in {timeout:g} seconds")
            return decode_scene(instruction, transform, *frames[0])
        finally:
            node.destroy_node()
    finally:
        rclpy.try_shutdown(context=context)
