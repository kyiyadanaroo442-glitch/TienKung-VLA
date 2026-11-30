#!/usr/bin/env python3
"""Read-only Orin1 ROS 2 head-camera -> ZMQ JPEG ImageServer for LeRobot ACT.

Uses the existing Orbbec ROS 2 camera publisher; DOES NOT open the physical
Orbbec device, change systemd services, or publish robot-control commands.

Output: single raw JPEG per ZMQ PUB message (no Unit_Test binary header),
640x360, max 15 fps, tcp://0.0.0.0:5558.  Intended for Python 3.10 with
ROS 2 Humble, cv2, numpy, and pyzmq already installed on Orin1.
"""
from __future__ import annotations

import argparse
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage
import zmq


class HeadCameraZMQServer(Node):
    def __init__(self, *, topic: str, port: int, fps: float, width: int, height: int):
        super().__init__('tienkung_head_camera_zmq_image_server')
        self.period = 1.0 / fps
        self.last_sent = 0.0
        self.frame_count = 0
        self.width = width
        self.height = height
        self.zmq_context = zmq.Context()
        self.socket = self.zmq_context.socket(zmq.PUB)
        self.socket.setsockopt(zmq.SNDHWM, 1)
        self.socket.setsockopt(zmq.LINGER, 0)
        try:
            self.socket.bind(f'tcp://0.0.0.0:{port}')
        except Exception:
            self.socket.close()
            self.zmq_context.term()
            raise
        self.subscription = self.create_subscription(
            CompressedImage, topic, self.on_image, qos_profile_sensor_data
        )
        self.get_logger().info(
            f'Subscribing to {topic}; publishing raw JPEGs at '
            f'tcp://0.0.0.0:{port}, {width}x{height}, up to {fps:g} fps'
        )

    def on_image(self, msg: CompressedImage) -> None:
        now = time.monotonic()
        if now - self.last_sent < self.period:
            return
        frame = cv2.imdecode(np.frombuffer(msg.data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            self.get_logger().warning('ROS 2 compressed frame could not be decoded')
            return
        frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        encoded, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not encoded:
            return
        try:
            self.socket.send(buffer.tobytes(), flags=zmq.NOBLOCK)
        except zmq.Again:
            return
        self.last_sent = now
        self.frame_count += 1
        if self.frame_count % 150 == 0:
            self.get_logger().info(f'Published {self.frame_count} frames')

    def close(self) -> None:
        self.socket.close()
        self.zmq_context.term()
        self.destroy_node()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--topic', default='/ob_camera_head/color/image_raw/compressed')
    parser.add_argument('--port', type=int, default=5558)
    parser.add_argument('--fps', type=float, default=15.0)
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=360)
    args = parser.parse_args()
    if args.fps <= 0 or args.width <= 0 or args.height <= 0:
        parser.error('fps, width and height must be positive')
    rclpy.init()
    node = None
    try:
        node = HeadCameraZMQServer(topic=args.topic, port=args.port, fps=args.fps,
                                   width=args.width, height=args.height)
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.close()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
