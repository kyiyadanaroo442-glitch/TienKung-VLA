"""One TienKung simulation trial. Launch on r04 in the tienkung-pi05 Conda environment."""
import argparse
import contextlib
import inspect
import json
import logging
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time


ROOT = Path("/home/rric/YadanarModel")
MODEL = ROOT / "tienkung_runs/pi05_apple_baseline/checkpoints/005000/pretrained_model"
DATA = ROOT / "TienKung-IL-LAB/ubt_IL/dataset/sim_pick_place_right13_pauseclean_15hz_pi05"
OUTPUT = ROOT / "tienkung_runs/pi05_apple_baseline/sim_trials"
SIM = "ubt-sim"
DRIVER = "lerobot-tienkung"
CONTROL = "/ubt_sim/teleoperation/control"
HEIGHT, WIDTH = 360, 640
FPS, DURATION = 15, 40
HEAD = "observation.images.head"
BASE_CAM = "observation.images.base_0_rgb"


def joint_keys(needed, available):
    """Resolve names in training order. Never infer an actuator from its index."""
    def label(name):
        name = name.lower().removesuffix(".pos").removesuffix(".position")
        return name.removesuffix("_target").removesuffix("_joint")

    keys = []
    for name in needed:
        matches = [key for key in available if label(key) == label(name)]
        if len(matches) != 1:
            raise ValueError(f"Cannot map {name!r} uniquely. Available keys: {list(available)}")
        keys.append(matches[0])
    if len(keys) != 13 or len(set(keys)) != 13:
        raise ValueError(f"Expected 13 distinct right-arm/hand keys, got {keys}")
    return keys


def docker_worker():
    """Runs only inside the existing LeRobot 0.5.2 container."""
    import os
    import sys
    import json
    import traceback
    wire = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # plugin and bridge output belongs in driver.log

    def reply(header, image=None):
        wire.write(json.dumps(header, allow_nan=False).encode() + b"\n")
        if image is not None:
            wire.write(image)
        wire.flush()

    robot = None
    try:
        import numpy as np
        import importlib
        import importlib.metadata as md
        from lerobot_robot_tienkung.config_tienkung import TienKungRobotConfig
        from lerobot_robot_tienkung.tienkung import TienKungRobot
        from lerobot.cameras import CameraConfig

        # Use the same registry imports that the installed rollout CLI provides.
        for entry in md.entry_points(group="console_scripts", name="lerobot-rollout"):
            entry.load()
        for module in ("lerobot_camera_image_server", "lerobot_camera_image_server.config_image_server",
                       "lerobot.cameras.image_server", "lerobot.cameras.image_server.configuration_image_server"):
            if "image_server" in CameraConfig.get_known_choices():
                break
            try:
                importlib.import_module(module)
            except ModuleNotFoundError as error:
                if error.name != module and not module.startswith(error.name + "."):
                    raise
        if "image_server" not in CameraConfig.get_known_choices():
            from lerobot.utils.import_utils import register_third_party_plugins
            register_third_party_plugins()
        camera_cls = CameraConfig.get_choice_class("image_server")
        camera = camera_cls(server_address="127.0.0.1", port=5558, offset_x=0, width=640,
                            height=360, fps=15, display=False)
        config = TienKungRobotConfig(joint_config="tienkung_13", bridge_enabled=True,
                                     cameras={"head": camera}, return_home_on_disconnect=False)
        robot = TienKungRobot(config)
        setup = json.loads(sys.stdin.buffer.readline())
        robot.connect()
        action_keys = joint_keys(setup["action_names"], robot.action_features)
        obs_keys = None
        reply({"status": "ready", "action_keys": action_keys})
        for line in sys.stdin.buffer:
            request = json.loads(line)
            if request["op"] == "close":
                break
            if request["op"] == "observe":
                obs = robot.get_observation()
                if obs_keys is None:
                    obs_keys = joint_keys(setup["state_names"], obs)
                image = np.asarray(obs["head"])
                if image.shape != (360, 640, 3) or image.dtype != np.uint8:
                    raise ValueError(f"Unexpected head image {image.shape} {image.dtype}")
                state = [float(obs[key]) for key in obs_keys]
                reply({"status": "frame", "state": state, "bytes": image.nbytes},
                      np.ascontiguousarray(image).tobytes())
            elif request["op"] == "act":
                values = np.asarray(request["action"], dtype=float)
                if values.shape != (13,) or not np.isfinite(values).all():
                    raise ValueError("Invalid action packet")
                robot.send_action(dict(zip(action_keys, values.tolist(), strict=True)))
                reply({"status": "sent"})
            else:
                raise ValueError("Unknown command")
    except Exception as error:
        traceback.print_exc()
        reply({"error": f"{type(error).__name__}: {error}"})
        raise SystemExit(1)
    finally:
        if robot is not None and robot.is_connected:
            robot.disconnect()
        wire.close()


def ros_command(container, command, interactive=False, driver_profile=None):
    docker = ["sudo", "docker", "exec"]
    if interactive:
        docker.append("-i")
    if container == DRIVER and driver_profile:
        docker.extend(["-e", f"FASTRTPS_DEFAULT_PROFILES_FILE={driver_profile}"])
    return docker + ["-e", "ROS_DOMAIN_ID=146", "-e", "RMW_IMPLEMENTATION=rmw_fastrtps_cpp",
                     container, "bash", "-c", 'source /opt/ros/humble/setup.bash >&2 && exec "$@"',
                     "_", *command]


@contextlib.contextmanager
def match_simulator_profile():
    """Give just this run's driver processes the simulator's Fast DDS profile."""
    source = subprocess.check_output(
        ros_command(SIM, ["sh", "-c", 'printf %s "${FASTRTPS_DEFAULT_PROFILES_FILE:-}"']),
        text=True,
    ).strip()
    if not source:
        yield None
        return
    xml = subprocess.check_output(ros_command(SIM, ["cat", "--", source]))
    if not xml.strip():
        raise ValueError(f"Empty Fast DDS profile in {SIM}: {source}")
    prefix = ["sudo", "docker", "exec"]
    dest = subprocess.check_output(
        [*prefix, DRIVER, "mktemp", "--suffix=.xml", "/tmp/tienkung-pi05-dds.XXXXXXXX"],
        text=True,
    ).strip()
    try:
        subprocess.run([*prefix, "-i", DRIVER, "sh", "-c", 'cat > "$1"', "_", dest],
                       input=xml, check=True)
        if subprocess.check_output([*prefix, DRIVER, "cat", "--", dest]) != xml:
            raise RuntimeError("The copied DDS profile differs from the simulator's profile.")
        logging.info("Fast DDS profile matched: %s:%s -> %s:%s", SIM, source, DRIVER, dest)
        yield dest
    finally:
        subprocess.run([*prefix, DRIVER, "rm", "-f", "--", dest], check=False)


class DriverConnection:
    def __init__(self, sock):
        self.sock = sock
        self.reader = sock.makefile("rb")

    def request(self, packet):
        self.sock.sendall(json.dumps(packet, allow_nan=False).encode() + b"\n")
        line = self.reader.readline(65536)
        if not line:
            raise RuntimeError("Docker driver closed the connection. Check driver.log.")
        header = json.loads(line)
        if "error" in header:
            raise RuntimeError(header["error"])
        return header

    def observe(self):
        import numpy as np
        import torch
        header = self.request({"op": "observe"})
        if header["status"] != "frame" or header["bytes"] != HEIGHT * WIDTH * 3:
            raise ValueError(f"Invalid camera frame header: {header}")
        raw = self.reader.read(header["bytes"])
        if len(raw) != header["bytes"]:
            raise EOFError("Camera frame interrupted")
        array = np.frombuffer(raw, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3).copy()
        state = torch.tensor(header["state"], dtype=torch.float32)
        if state.shape != (13,) or not torch.isfinite(state).all():
            raise ValueError("Expected 13 finite live joint positions")
        return {HEAD: torch.from_numpy(array).permute(2, 0, 1).float().div_(255), "observation.state": state}


@contextlib.contextmanager
def connect(state_names, action_names, logdir, driver_profile=None):
    # Docker forwards this local stream. No policy server, open port or ROS install in Conda.
    code = inspect.getsource(joint_keys) + "\n" + inspect.getsource(docker_worker) + "\ndocker_worker()\n"
    cmd = ros_command(DRIVER, ["/lerobot/.venv/bin/python", "-u", "-c", code],
                      interactive=True, driver_profile=driver_profile)
    with contextlib.ExitStack() as stack:
        host, child = socket.socketpair()
        stack.enter_context(host)
        stack.enter_context(child)
        logfile = stack.enter_context((logdir / "driver.log").open("wb"))
        proc = subprocess.Popen(cmd, stdin=child, stdout=child, stderr=logfile)
        child.close()
        host.settimeout(90)
        channel = DriverConnection(host)
        try:
            ready = channel.request({"state_names": state_names, "action_names": action_names})
            if ready.get("status") != "ready":
                raise RuntimeError(f"Unexpected driver message: {ready}")
            logging.info("TienKung action keys in checkpoint order: %s", ready["action_keys"])
            host.settimeout(12)
            yield channel
        finally:
            # EOF also reaches the container if the model or monitor raises an error.
            with contextlib.suppress(OSError):
                host.shutdown(socket.SHUT_WR)
            channel.reader.close()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=5)


def load_policy():
    import torch
    from importlib.metadata import version
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    import pandas as pd
    logging.info("Host LeRobot %s | checkpoint %s", version("lerobot"), MODEL)
    policy = PI05Policy.from_pretrained(str(MODEL)).to("cuda").eval()
    pre, post = make_pre_post_processors(policy.config, str(MODEL), preprocessor_overrides={
        "device_processor": {"device": "cuda"},
        "rename_observations_processor": {"rename_map": {HEAD: BASE_CAM}},
    })
    tasks = pd.read_parquet(DATA / "meta/tasks.parquet")
    if len(tasks) != 1:
        raise ValueError(f"Expected one apple task, found {len(tasks)}")
    task = tasks["task"].iloc[0] if "task" in tasks else tasks.index[0]
    if not isinstance(task, str) or not task.strip():
        raise ValueError("Missing training task text")
    logging.info("Task: %s", task)

    @torch.inference_mode()
    def predict(frame):
        batch = pre({**frame, "task": task})
        if BASE_CAM not in batch:
            raise KeyError(f"Missing trained camera {BASE_CAM}")
        action = post(policy.select_action(batch)).detach().float().cpu()
        if action.numel() != 13 or not torch.isfinite(action).all():
            raise ValueError(f"Expected 13 finite targets, got {action}")
        return action.reshape(13).tolist()

    def reset():
        policy.reset()
        for processor in (pre, post):
            if hasattr(processor, "reset"):
                processor.reset()
    return predict, reset


def check_sim(driver_profile):
    net = subprocess.check_output(["sudo", "docker", "inspect", "-f", "{{.HostConfig.NetworkMode}}", DRIVER], text=True)
    if net.strip() != "host":
        raise RuntimeError("The driver needs host networking for the simulation camera on 127.0.0.1:5558.")
    for container in (SIM, DRIVER):
        cmd = ros_command(container, ["timeout", "-k", "2", "15", "ros2", "topic", "echo",
                                     "--no-daemon", "/arm/status", "bodyctrl_msgs/msg/MotorStatusMsg", "--once"],
                          driver_profile=driver_profile)
        logging.info("Waiting up to 15 seconds for /arm/status in %s ...", container)
        status = subprocess.run(cmd, stdout=subprocess.DEVNULL).returncode
        if status:
            info = ros_command(container, ["timeout", "-k", "2", "10", "ros2", "topic", "info",
                                           "--no-daemon", "--spin-time", "4", "/arm/status", "--verbose"],
                               driver_profile=driver_profile)
            graph = subprocess.run(info, capture_output=True, text=True)
            logging.error("%s topic discovery: %s", container, (graph.stdout + graph.stderr).strip())
            raise RuntimeError(f"No fresh /arm/status in {container} on domain 146 (exit {status}).")
        logging.info("ARM FEEDBACK OK: %s", container)


def run_trial(driver, predict, reset, logs, state_names, action_names):
    prepare = ros_command(SIM, ["bash", f"{CONTROL}/prepare_apple_trial.sh"])
    with (logs / "prepare.log").open("w") as out:
        subprocess.run(prepare, stdout=out, stderr=subprocess.STDOUT, check=True, timeout=90)

    for line in (logs / "prepare.log").read_text(errors="replace").splitlines():
        if any(key in line.lower() for key in ("apple", "offset", "random", "x=", "y=")):
            print(line, flush=True)

    reset()  # Discard actions generated by the warm-up observation.
    # Save the initial joint positions after scene preparation.
    ordered_names = joint_keys(action_names, state_names)
    joint_indices = [state_names.index(name) for name in ordered_names]

    def read_joint_positions():
        state = driver.observe()["observation.state"].tolist()
        return [state[i] for i in joint_indices]

    initial_position = read_joint_positions()
    monitor_cmd = ros_command(SIM, ["/usr/bin/python3", "-u", f"{CONTROL}/monitor_apple_trial.py", "--timeout", str(DURATION + 25)])
    monitor_log = logs / "monitor.log"
    with monitor_log.open("w") as out:
        monitor = subprocess.Popen(monitor_cmd, stdout=out, stderr=subprocess.STDOUT)
        try:
            time.sleep(2)
            if monitor.poll() is not None:
                raise RuntimeError("Monitor exited before rollout. See monitor.log.")
            logging.info(f"Starting {DURATION}-second simulation trial at a target of {FPS} Hz.")
            start = time.monotonic()
            steps = 0
            while time.monotonic() - start < DURATION:
                tick = time.monotonic()
                action = predict(driver.observe())
                if time.monotonic() - start >= DURATION:
                    break
                if driver.request({"op": "act", "action": action})["status"] != "sent":
                    raise RuntimeError("Missing action acknowledgement")
                steps += 1
                time.sleep(max(0, 1 / FPS - (time.monotonic() - tick)))
            elapsed = time.monotonic() - start
            logging.info("Sent %d simulation actions in %.1f s (%.2f Hz).", steps, elapsed, steps / elapsed)
            if steps == 0:
                raise RuntimeError("No action reached the driver.")
            monitor.wait(timeout=35)
        finally:
            if monitor.poll() is None:
                monitor.terminate()
                monitor.wait(timeout=6)
    verdict = monitor_log.read_text(errors="replace")
    if "Traceback (most recent call last)" in verdict:
        return "INCONCLUSIVE (monitor error; see monitor.log)"
    if "SUCCESS - Release and placement confirmed" in verdict:
        logging.info("Placement confirmed. Returning to initial position...")

        current_position = read_joint_positions()

        retreat_duration = 3.0
        retreat_steps = int(retreat_duration * FPS)

        for i in range(1, retreat_steps + 1):
            tick = time.monotonic()
            alpha = i / retreat_steps

            # Smooth interpolation for gradual acceleration and deceleration.
            alpha = alpha * alpha * (3.0 - 2.0 * alpha)

            action = [
                current + alpha * (initial - current)
                for current, initial in zip(
                    current_position, initial_position
                )
            ]

            if driver.request({"op": "act", "action": action})["status"] != "sent":
                raise RuntimeError("Missing retreat action acknowledgement")

            time.sleep(max(0, 1 / FPS - (time.monotonic() - tick)))

        logging.info("Return-to-initial-position commands completed.")
        return "SUCCESS (release and placement confirmed)"
    if "FAIL" in verdict or "INCOMPLETE" in verdict:
        return "PLACEMENT NOT CONFIRMED (see monitor.log)"
    return "INCONCLUSIVE (monitor did not provide a recognised verdict)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Run one prediction on live input and send no policy targets.")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    logs = Path(tempfile.mkdtemp(prefix=time.strftime("split_%Y%m%d_%H%M%S_"), dir=OUTPUT))
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(logs / "trial.log")])
    logging.info("Logs: %s", logs)
    try:
        if not (MODEL / "config.json").is_file():
            raise FileNotFoundError(MODEL)
        features = json.loads((DATA / "meta/info.json").read_text())["features"]
        subprocess.run(["sudo", "-v"], check=True)
        with match_simulator_profile() as profile:
            check_sim(profile)
            predict, reset = load_policy()
            with connect(features["observation.state"]["names"], features["action"]["names"], logs, profile) as driver:
                targets = predict(driver.observe())
                logging.info("LIVE INPUT PASS: head camera + 13 joint positions produced %d finite targets.", len(targets))
                if args.check_only:
                    logging.info("Check-only complete. No policy targets sent.")
                else:
                    logging.info("RESULT: %s", run_trial(driver, predict, reset, logs, features["observation.state"]["names"], features["action"]["names"],))
        return 0
    except (Exception, KeyboardInterrupt):
        logging.exception("Run stopped. Inspect %s", logs)
        driver_log = logs / "driver.log"
        if driver_log.is_file():
            for line in driver_log.read_text(errors="replace").splitlines()[-12:]:
                logging.error("Driver: %s", line)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
