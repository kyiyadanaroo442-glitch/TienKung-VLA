
import argparse
import csv
import json
import time
import zmq
import cv2
import torch
import numpy as np

import run_pi05_sim_rollout as sim

FPS = 15
DURATION = 40

CAMERA = "tcp://127.0.0.1:15558"
STATUS = "tcp://127.0.0.1:15560"
ACTION = "tcp://127.0.0.1:15559"

JOINTS = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_pitch_joint",
    "right_wrist_yaw_joint",
    "right_wrist_pitch_joint",
    "right_wrist_roll_joint",
    "right_little_finger_joint",
    "right_ring_finger_joint",
    "right_middle_finger_joint",
    "right_index_finger_joint",
    "right_thumb_bend_joint",
    "right_thumb_rotation_joint"
]


def subscriber(ctx, endpoint):
    sock = ctx.socket(zmq.SUB)
    sock.setsockopt(zmq.SUBSCRIBE, b"")
    sock.setsockopt(zmq.CONFLATE, 1)
    sock.setsockopt(zmq.RCVTIMEO, 1000)
    sock.setsockopt(zmq.LINGER, 0)
    sock.connect(endpoint)
    return sock


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--return-to-initial-position", action="store_true")
    args = parser.parse_args()

    if not args.execute:
        parser.error("Physical rollout requires --execute")

    features = json.loads(
        (sim.DATA / "meta/info.json").read_text())["features"]

    state_names = features["observation.state"]["names"]
    action_names = features["action"]["names"]

    state_order = [
        JOINTS.index(n) for n in sim.joint_keys(state_names, JOINTS)]
    action_order = [
        action_names.index(n) for n in sim.joint_keys(JOINTS, action_names)]

    print("Loading PI0.5 checkpoint...")
    predict, reset = sim.load_policy()
    reset()

    ctx = zmq.Context()
    camera = subscriber(ctx, CAMERA)
    feedback = subscriber(ctx, STATUS)

    command = ctx.socket(zmq.REQ)
    command.setsockopt(zmq.LINGER, 0)
    command.setsockopt(zmq.SNDTIMEO, 1000)
    command.setsockopt(zmq.RCVTIMEO, 2000)
    command.connect(ACTION)

    def request(data, expected):
        command.send_json(data)
        reply = command.recv_json()
        if reply.get("status") != expected:
            raise RuntimeError(f"Unexpected bridge response: {reply}")
        return reply

    def observe():
        frame = cv2.imdecode(
            np.frombuffer(camera.recv(), dtype=np.uint8),
            cv2.IMREAD_COLOR)

        if frame is None or frame.shape != (360, 640, 3):
            raise RuntimeError("Invalid camera frame")

        data = feedback.recv_json()

        if data["motor_ids"] != list(range(21, 28)):
            raise RuntimeError("Unexpected motor IDs")

        if data["arm_faults"]:
            raise RuntimeError("Arm motor fault")

        if max(data["arm_age"], data["hand_age"]) > 0.5:
            raise RuntimeError("Stale feedback at source")

        hand = dict(zip(data["hand_names"], data["right_hand"]))
        raw = data["right_arm"] + [hand[str(i)] for i in range(1, 7)]

        calibrated = [
            v * s + b for v, s, b in zip(
                raw, calibration["state_scale"],
                calibration["state_offset"])
        ]

        state = torch.tensor(
            [calibrated[i] for i in state_order],
            dtype=torch.float32)

        if not torch.isfinite(state).all():
            raise RuntimeError("Invalid joint state")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        observation = {
            sim.HEAD: torch.from_numpy(rgb).permute(
                2, 0, 1).float().div_(255),
            "observation.state": state
        }

        return observation, state.tolist()

    active = False
    steps = 0
    filename = f"real_rollout_{time.strftime('%Y%m%d_%H%M%S')}.csv"

    try:
        calibration = request({"op": "describe"}, "ready")

        if args.return_to_initial_position and not calibration["retreat_available"]:
            raise RuntimeError("Approved retreat procedure unavailable")

        print("Physical reset must already be completed.")
        print("Starting one physical PI0.5 rollout.")

        with open(filename, "w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(
                ["elapsed_s"] +
                [f"state_{n}" for n in state_names] +
                [f"action_{n}" for n in action_names] +
                [f"published_{n}" for n in JOINTS])

            start = time.monotonic()
            request({"op": "start"}, "started")
            active = True

            while time.monotonic() - start < DURATION:
                tick = time.monotonic()
                observation, state = observe()
                action = predict(observation)

                if time.monotonic() - start >= DURATION:
                    break

                ordered_action = [action[i] for i in action_order]

                reply = request({
                    "op": "act",
                    "seq": steps + 1,
                    "action": ordered_action
                }, "published")

                steps += 1
                writer.writerow(
                    [time.monotonic() - start] +
                    state + action + reply["targets"])
                out.flush()

                if steps % 15 == 0:
                    print(f"Published {steps} actions")

                time.sleep(max(0, 1 / FPS - (time.monotonic() - tick)))

            elapsed = time.monotonic() - start

            command.setsockopt(
                zmq.RCVTIMEO,
                int((calibration["procedure_timeout_s"] + 5) * 1000))

            request({
                "op": "finish",
                "retreat": args.return_to_initial_position
            }, "finished")

            active = False

            print("PHYSICAL ROLLOUT COMPLETED")
            print("Actions published:", steps)
            print("Duration:", round(elapsed, 2))
            print("Actual frequency:", round(steps / elapsed, 2))
            print("Results:", filename)

    except (Exception, KeyboardInterrupt) as e:
        print("ROLLOUT ABORTED:", e)

        if active:
            print("Robot-side watchdog must invoke approved stopping procedure.")
            print("Use the physical stop if required.")

        raise

    finally:
        camera.close()
        feedback.close()
        command.close()
        ctx.term()


if __name__ == "__main__":
    main()
