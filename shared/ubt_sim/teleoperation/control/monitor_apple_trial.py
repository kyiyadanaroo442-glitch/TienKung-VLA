
#!/usr/bin/env python3

import os
os.environ["ROS_DOMAIN_ID"] = "146"

import time
import math
import argparse

import rclpy
from std_msgs.msg import Float32
from sensor_msgs.msg import JointState

# Keep the existing threshold
THRESHOLD = 0.01

# Require 5 consecutive valid completion messages
CONFIRM_MESSAGES = 5

# Gripper thresholds for Inspire hand
CLOSED_THRESHOLD = 0.55
OPEN_THRESHOLD = 0.75

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout", type=float, default=60)
    args = parser.parse_args()

    rclpy.init()
    node = rclpy.create_node("act_success_monitor")

    state = {
        "received": 0,
        "hand_received": 0,
        "ready": False,
        "grip_seen": False,
        "released": False,
        "consecutive": 0,
        "success": False,
        "last_value": None,
    }

    # 1. Monitor actual right-hand finger positions
    def hand_callback(msg):
        state["hand_received"] += 1

        # Prefer numbered joint names (1 to 5)
        joints = {
            str(name): float(pos)
            for name, pos in zip(msg.name, msg.position)
        }

        if all(str(i) in joints for i in range(1, 6)):
            fingers = [
                joints[str(i)] for i in range(1, 6)
            ]
        else:
            fingers = list(msg.position[:5])

        if len(fingers) < 5:
            return

        # Detect closed fingers
        closed_count = sum(
            value < CLOSED_THRESHOLD
            for value in fingers
        )

        # Detect open fingers
        open_count = sum(
            value > OPEN_THRESHOLD
            for value in fingers
        )

        if not state["grip_seen"] and closed_count >= 3:
            state["grip_seen"] = True
            print(
                "[HAND] Gripper closing detected",
                flush=True
            )

        # Opening must happen AFTER closing
        if (
            state["grip_seen"]
            and not state["released"]
            and open_count >= 4
        ):
            state["released"] = True
            print(
                "[HAND] Gripper release detected",
                flush=True
            )

    # 2. Monitor apple placement
    def task_callback(msg):
        value = float(msg.data)

        state["received"] += 1
        state["last_value"] = value

        if not math.isfinite(value) or value < 0:
            state["consecutive"] = 0
            return

        # Initial state: task not completed
        if value > THRESHOLD:
            state["ready"] = True
            state["consecutive"] = 0
            return

        # Only count successful readings AFTER release
        if state["ready"] and state["released"]:
            state["consecutive"] += 1

            if state["consecutive"] >= CONFIRM_MESSAGES:
                state["success"] = True
        else:
            state["consecutive"] = 0

    # 3. Subscribe to both ROS topics
    node.create_subscription(
        Float32,
        "/sim/task_completed",
        task_callback,
        10
    )

    node.create_subscription(
        JointState,
        "/inspire_hand/state/right_hand",
        hand_callback,
        10
    )

    print("\n================================")
    print(" ACT PICK-AND-PLACE MONITOR")
    print("================================")
    print("ROS Domain: 146")
    print(f"Timeout: {args.timeout} seconds")
    print("Success threshold: 0.01")
    print("Requires grip + release + placement")
    print("Start ACT in the other terminal.")
    print("================================\n", flush=True)

    start = time.monotonic()
    last_report = start
    interrupted = False

    try:
        while not state["success"]:
            now = time.monotonic()

            if now - start >= args.timeout:
                break

            rclpy.spin_once(node, timeout_sec=0.1)

            if now - last_report >= 5:
                print(
                    f"[{now-start:.0f}s] "
                    f"Distance={state['last_value']} | "
                    f"Grip={state['grip_seen']} | "
                    f"Released={state['released']} | "
                    f"Confirm={state['consecutive']}/5",
                    flush=True
                )
                last_report = now

    except KeyboardInterrupt:
        interrupted = True

    finally:
        elapsed = time.monotonic() - start

        print("\n================================")
        print("       ACT TEST RESULT")
        print("================================")

        if state["success"]:
            print("SUCCESS - Release and placement confirmed")

        elif interrupted:
            print("STOPPED - Monitor interrupted")

        elif state["received"] == 0:
            print("NO RESULT - No completion messages")

        elif state["hand_received"] == 0:
            print("NO RESULT - No right-hand feedback")

        elif not state["ready"]:
            print("INVALID - Check simulation reset")

        elif not state["grip_seen"]:
            print("FAIL / INCOMPLETE - No grip detected")

        elif not state["released"]:
            print("FAIL / INCOMPLETE - No release detected")

        else:
            print("FAIL / INCOMPLETE - Placement not confirmed")

        print(f"Elapsed time: {elapsed:.1f}s")
        print(f"Last task distance: {state['last_value']}")
        print(f"Task messages: {state['received']}")
        print(f"Hand messages: {state['hand_received']}")
        print(f"Grip detected: {state['grip_seen']}")
        print(f"Release detected: {state['released']}")
        print("================================")

        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()