
#!/usr/bin/env python3

import argparse
import json
import math
import os
import subprocess
import time

import zmq
import rclpy

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from bodyctrl_msgs.msg import (
    MotorStatusMsg,
    CmdSetMotorPosition,
    SetMotorPosition,
)
from sensor_msgs.msg import JointState
from rosidl_runtime_py.utilities import get_message


STATE_PORT = 5560
ACTION_PORT = 5559
FPS = 15
DURATION = 40

ARM_IDS = list(range(21, 28))
HAND_IDS = [str(i) for i in range(1, 7)]


def vector(values, size):
    if len(values) != size:
        raise ValueError(f"Expected {size} values")

    values = [float(v) for v in values]

    if not all(math.isfinite(v) for v in values):
        raise ValueError("Non-finite joint values")

    return values


def load_config(path):
    with open(path) as f:
        cfg = json.load(f)

    for key in (
        "joint_min",
        "joint_max",
        "max_step",
        "max_tracking_error",
        "state_scale",
        "state_offset",
        "action_scale",
        "action_offset",
    ):
        cfg[key] = vector(cfg[key], 13)

    for key in ("arm_speed", "arm_current"):
        cfg[key] = vector(cfg[key], 7)

    for key in (
        "max_step",
        "max_tracking_error",
        "arm_speed",
        "arm_current",
    ):
        if any(v <= 0 for v in cfg[key]):
            raise ValueError(f"Invalid configuration: {key}")

    if any(
        lo >= hi
        for lo, hi in zip(cfg["joint_min"], cfg["joint_max"])
    ):
        raise ValueError("Invalid joint limits")

    if any(
        v == 0
        for v in cfg["state_scale"] + cfg["action_scale"]
    ):
        raise ValueError("Invalid calibration scale")

    for key in (
        "feedback_max_age_s",
        "fault_max_age_s",
        "watchdog_s",
        "procedure_timeout_s",
    ):
        cfg[key] = float(cfg[key])

        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"Invalid configuration: {key}")

    if cfg["hand_transform"] not in (
        "identity",
        "legacy_inspire",
    ):
        raise ValueError("Unknown hand transform")

    for key in ("stop_argv", "retreat_argv"):
        command = cfg.get(key)

        if key == "retreat_argv" and not command:
            continue

        if (
            not isinstance(command, list)
            or not command
            or not all(isinstance(v, str) for v in command)
            or not os.path.isabs(command[0])
            or not os.access(command[0], os.X_OK)
        ):
            raise ValueError(f"Invalid approved procedure: {key}")

    if not isinstance(cfg["allowed_other_hand_publishers"], list):
        raise ValueError("Invalid publisher allowlist")

    if not cfg["hand_error_field"]:
        raise ValueError("Missing hand error field")

    return cfg


class Pi05ROS2Bridge(Node):

    def __init__(self, cfg):
        super().__init__("pi05_ros2_bridge")

        self.cfg = cfg

        self.arm = {}
        self.hand = {}
        self.head = {}

        self.hand_errors = None
        self.timestamps = {}

        # -----------------------------
        # ROS2 subscribers
        # -----------------------------

        self.create_subscription(
            MotorStatusMsg,
            "/arm/status",
            self.arm_callback,
            qos_profile_sensor_data,
        )

        self.create_subscription(
            JointState,
            "/inspire_hand/state/right_hand",
            self.hand_callback,
            qos_profile_sensor_data,
        )

        self.create_subscription(
            MotorStatusMsg,
            "/head/status",
            self.head_callback,
            qos_profile_sensor_data,
        )

        # -----------------------------
        # ROS2 publishers
        # -----------------------------

        self.arm_pub = self.create_publisher(
            CmdSetMotorPosition,
            "/arm/cmd_pos",
            10,
        )

        self.hand_pub = self.create_publisher(
            JointState,
            "/inspire_hand/ctrl/right_hand",
            10,
        )

        self.setup_hand_error_subscription()

    def setup_hand_error_subscription(self):

        topic = "/inspire_hand/error/right_hand"
        deadline = time.monotonic() + 5

        while time.monotonic() < deadline:

            rclpy.spin_once(self, timeout_sec=0.05)

            topics = dict(self.get_topic_names_and_types())
            types = topics.get(topic, [])

            if len(types) == 1:
                self.create_subscription(
                    get_message(types[0]),
                    topic,
                    self.hand_error_callback,
                    qos_profile_sensor_data,
                )
                return

        raise RuntimeError("Hand error topic unavailable")

    # -----------------------------
    # Shared joint feedback
    # -----------------------------

    def arm_callback(self, msg):

        ids = [int(s.name) for s in msg.status]

        if len(ids) != len(set(ids)):
            self.arm = {}
            return

        self.arm = {
            int(s.name): s
            for s in msg.status
        }

        self.timestamps["arm"] = time.monotonic()

    def hand_callback(self, msg):

        if (
            len(msg.name) != len(msg.position)
            or len(msg.name) != len(set(msg.name))
        ):
            self.hand = {}
            return

        self.hand = dict(zip(msg.name, msg.position))

        self.timestamps["hand"] = time.monotonic()

    def head_callback(self, msg):

        self.head = {
            int(s.name): s
            for s in msg.status
        }

        self.timestamps["head"] = time.monotonic()

    def hand_error_callback(self, msg):

        self.hand_errors = list(
            getattr(msg, self.cfg["hand_error_field"])
        )

        self.timestamps["hand_error"] = time.monotonic()

    def age(self, key):
        return time.monotonic() - self.timestamps.get(key, 0)

    def feedback_packet(self):

        if not all(i in self.arm for i in ARM_IDS):
            return None

        if not all(i in self.hand for i in HAND_IDS):
            return None

        arm = vector(
            [self.arm[i].pos for i in ARM_IDS], 7
        )

        hand = vector(
            [self.hand[i] for i in HAND_IDS], 6
        )

        return {
            "right_arm": arm,
            "right_hand": hand,
            "motor_ids": ARM_IDS,
            "hand_names": HAND_IDS,
            "arm_age": self.age("arm"),
            "hand_age": self.age("hand"),
            "arm_faults": [
                {
                    "motor_id": i,
                    "error": int(s.error),
                }
                for i, s in self.arm.items()
                if s.error != 0
            ],
        }

    # -----------------------------
    # Physical command validation
    # -----------------------------

    def check_limits(self, values):

        for i, (value, lo, hi) in enumerate(
            zip(
                values,
                self.cfg["joint_min"],
                self.cfg["joint_max"],
            )
        ):
            if not lo <= value <= hi:
                raise RuntimeError(
                    f"Joint {i} outside approved limits"
                )

    def check_feedback(self):

        for key in ("arm", "hand"):

            if self.age(key) > self.cfg["feedback_max_age_s"]:
                raise RuntimeError(f"Stale {key} feedback")

        for key in ("head", "hand_error"):

            if self.age(key) > self.cfg["fault_max_age_s"]:
                raise RuntimeError(f"Stale {key} status")

        packet = self.feedback_packet()

        if packet is None:
            raise RuntimeError("Incomplete joint feedback")

        if packet["arm_faults"]:
            raise RuntimeError("Arm motor fault")

        if not all(i in self.head for i in (1, 2, 3)):
            raise RuntimeError("Incomplete head status")

        if any(s.error != 0 for s in self.head.values()):
            raise RuntimeError("Head motor fault")

        if (
            self.hand_errors is None
            or len(self.hand_errors) != 6
            or any(v != 0 for v in self.hand_errors)
        ):
            raise RuntimeError("Hand motor fault")

        measured = (
            packet["right_arm"] + packet["right_hand"]
        )

        self.check_limits(measured)

        return measured

    def check_publishers(self):

        if self.count_publishers("/arm/cmd_pos") != 1:
            raise RuntimeError("Conflicting arm publishers")

        allowed = set(
            self.cfg["allowed_other_hand_publishers"]
        )

        allowed.add("/pi05_ros2_bridge")

        for info in self.get_publishers_info_by_topic(
            "/inspire_hand/ctrl/right_hand"
        ):

            name = (
                info.node_namespace.rstrip("/")
                + "/"
                + info.node_name
            )

            if name not in allowed:
                raise RuntimeError(
                    f"Unexpected hand publisher: {name}"
                )

        if not self.arm_pub.get_subscription_count():
            raise RuntimeError("Arm controller unavailable")

        if not self.hand_pub.get_subscription_count():
            raise RuntimeError("Hand controller unavailable")

    def convert_action(self, action):

        targets = [
            value * scale + offset
            for value, scale, offset in zip(
                vector(action, 13),
                self.cfg["action_scale"],
                self.cfg["action_offset"],
            )
        ]

        if not all(0 <= v <= 1 for v in targets[7:]):
            raise RuntimeError("Invalid hand target")

        if self.cfg["hand_transform"] == "legacy_inspire":

            targets[7:] = [
                round(
                    max(0.0, v - 0.2) if v < 0.9 else v,
                    1,
                )
                for v in targets[7:]
            ]

        targets = vector(targets, 13)

        self.check_limits(targets)

        return targets

    # -----------------------------
    # Physical action execution
    # -----------------------------

    def execute_action(self, action, previous):

        measured = self.check_feedback()
        self.check_publishers()

        targets = self.convert_action(action)

        reference = measured if previous is None else previous

        for i, (target, old, actual) in enumerate(
            zip(targets, reference, measured)
        ):

            if abs(target - old) > self.cfg["max_step"][i]:
                raise RuntimeError(
                    f"Excessive command step: joint {i}"
                )

            if (
                abs(target - actual)
                > self.cfg["max_tracking_error"][i]
            ):
                raise RuntimeError(
                    f"Excessive tracking error: joint {i}"
                )

        arm_msg = CmdSetMotorPosition()

        arm_msg.header.stamp = (
            self.get_clock().now().to_msg()
        )

        arm_msg.cmds = [
            SetMotorPosition(
                name=motor_id,
                pos=float(position),
                spd=speed,
                cur=current,
            )
            for motor_id, position, speed, current in zip(
                ARM_IDS,
                targets[:7],
                self.cfg["arm_speed"],
                self.cfg["arm_current"],
            )
        ]

        hand_msg = JointState()

        hand_msg.header.stamp = (
            self.get_clock().now().to_msg()
        )

        hand_msg.name = HAND_IDS
        hand_msg.position = targets[7:]

        self.arm_pub.publish(arm_msg)
        self.hand_pub.publish(hand_msg)

        return targets

    def run_procedure(self, key):

        subprocess.run(
            self.cfg[key],
            check=True,
            timeout=self.cfg["procedure_timeout_s"],
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "approved_pi05.json"
        )
    )

    args = parser.parse_args()

    if os.environ.get("ROS_DOMAIN_ID") != "0":
        raise RuntimeError("Physical ROS_DOMAIN_ID=0 required")

    cfg = load_config(args.config)

    print("PI0.5 LIVE ROS2 BRIDGE")
    print("Confirm control ownership and physical E-stop.")

    if input("Type ARM to authorise one rollout: ") != "ARM":
        return

    rclpy.init()

    node = Pi05ROS2Bridge(cfg)

    ctx = zmq.Context()

    # Feedback publisher
    feedback_socket = ctx.socket(zmq.PUB)
    feedback_socket.setsockopt(zmq.LINGER, 0)
    feedback_socket.setsockopt(zmq.SNDHWM, 1)

    feedback_socket.bind(
        f"tcp://127.0.0.1:{STATE_PORT}"
    )

    # Action receiver
    action_socket = ctx.socket(zmq.REP)
    action_socket.setsockopt(zmq.LINGER, 0)
    action_socket.setsockopt(zmq.SNDTIMEO, 1000)

    action_socket.bind(
        f"tcp://127.0.0.1:{ACTION_PORT}"
    )

    print(f"Feedback server: port {STATE_PORT}")
    print(f"Action bridge: port {ACTION_PORT}")
    print("Waiting for workstation rollout")

    active = False
    pending_reply = False

    previous = None
    count = 0

    started = 0.0
    last_action = 0.0
    next_feedback = 0.0

    try:

        while rclpy.ok():

            rclpy.spin_once(node, timeout_sec=0.002)

            now = time.monotonic()

            # Publish shared joint observations at 15 Hz.
            if now >= next_feedback:

                packet = node.feedback_packet()

                if packet is not None:

                    try:
                        feedback_socket.send_json(
                            packet,
                            flags=zmq.NOBLOCK,
                        )
                    except zmq.Again:
                        pass

                next_feedback = now + 1 / FPS

            # Monitor the active physical rollout.
            if active:

                node.check_feedback()
                node.check_publishers()

                if now - last_action > cfg["watchdog_s"]:
                    raise RuntimeError("Action watchdog expired")

                if now - started > DURATION + cfg["watchdog_s"]:
                    raise RuntimeError("Rollout deadline exceeded")

            if not action_socket.poll(2):
                continue

            request = action_socket.recv_json()
            pending_reply = True

            op = request.get("op")

            if op == "describe":

                response = {
                    "status": "ready",
                    "state_scale": cfg["state_scale"],
                    "state_offset": cfg["state_offset"],
                    "retreat_available": bool(
                        cfg.get("retreat_argv")
                    ),
                    "procedure_timeout_s": cfg[
                        "procedure_timeout_s"
                    ],
                }

            elif op == "start" and not active:

                node.check_feedback()
                node.check_publishers()

                started = time.monotonic()
                last_action = started
                active = True

                response = {"status": "started"}

                print("Physical rollout started")

            elif op == "act" and active:

                if time.monotonic() - started >= DURATION:
                    raise RuntimeError("Rollout duration exceeded")

                if request["seq"] != count + 1:
                    raise RuntimeError("Invalid action sequence")

                previous = node.execute_action(
                    request["action"],
                    previous,
                )

                count += 1
                last_action = time.monotonic()

                response = {
                    "status": "published",
                    "count": count,
                    "targets": previous,
                }

                if count % 15 == 0:
                    print(f"Published {count} actions")

            elif op == "finish" and active:

                if request.get("retreat"):

                    if not cfg.get("retreat_argv"):
                        raise RuntimeError(
                            "Approved retreat unavailable"
                        )

                    node.check_feedback()
                    node.check_publishers()

                    node.run_procedure("retreat_argv")

                else:
                    node.run_procedure("stop_argv")

                active = False

                response = {
                    "status": "finished",
                    "count": count,
                }

                action_socket.send_json(response)
                pending_reply = False

                print(f"Rollout finished: {count} actions")
                break

            elif op == "abort" and active:

                node.run_procedure("stop_argv")

                active = False

                action_socket.send_json({
                    "status": "stopped"
                })

                pending_reply = False
                break

            else:

                raise RuntimeError(
                    f"Unexpected operation: {op}"
                )

            action_socket.send_json(response)
            pending_reply = False

    except (Exception, KeyboardInterrupt) as e:

        print("ABORT:", e)

        if active:

            try:
                node.run_procedure("stop_argv")
                active = False
            except Exception as stop_error:
                print("STOP FAILED:", stop_error)
                print("USE PHYSICAL EMERGENCY STOP")

        if pending_reply:

            try:
                action_socket.send_json({
                    "status": "error",
                    "message": str(e),
                })
            except zmq.ZMQError:
                pass

    finally:

        if active:

            try:
                node.run_procedure("stop_argv")
            except Exception as e:
                print("STOP FAILED:", e)
                print("USE PHYSICAL EMERGENCY STOP")

        feedback_socket.close()
        action_socket.close()

        ctx.term()

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
