
import argparse
import csv
import json
import logging
import re
import subprocess
import tempfile
import time
from pathlib import Path
from collections import Counter

import run_pi05_sim_rollout as sim

ROOT = Path(__file__).resolve().parent
BATCH_ROOT = ROOT.parent / "tienkung_runs" / "pi05_apple_baseline" / "batch_trials"

FPS = 15
DURATION = 40
RETREAT_DURATION = 3.0
MONITOR_TIMEOUT = DURATION + 25

NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
APPLE = re.compile(rf"\bX\s*=\s*({NUM})\s*,?\s*Y\s*=\s*({NUM})", re.I)

FIELDS = [
    "trial", "apple_x", "apple_y", "outcome", "verdict",
    "actions", "duration_s", "actual_hz", "exit_code",
    "rollout_log_dir", "batch_log",
]


def run_trial(driver, predict, reset, logs, state_names, action_names, row):
    # Reset environment, robot and apple.
    logging.info("Resetting environment and robot, randomising apple...")
    prepare = sim.ros_command(sim.SIM, ["bash", f"{sim.CONTROL}/prepare_apple_trial.sh"])
    prepare_log = logs / "prepare.log"

    with prepare_log.open("w") as out:
        subprocess.run(prepare, stdout=out, stderr=subprocess.STDOUT, check=True, timeout=90)

    # Display random apple position.
    for line in prepare_log.read_text(errors="replace").splitlines():
        if any(key in line.lower() for key in ("apple", "offset", "random", "x=", "y=")):
            logging.info(line)
        if match := APPLE.search(line):
            row["apple_x"], row["apple_y"] = match.groups()

    # Clear previous policy actions.
    # This does NOT reload the model.
    reset()

    # Map observation positions to action order.
    ordered_names = sim.joint_keys(action_names, state_names)
    joint_indices = [state_names.index(name) for name in ordered_names]

    def read_joint_positions():
        state = driver.observe()["observation.state"].tolist()
        return [state[i] for i in joint_indices]

    # Save initial robot position for retreat.
    initial_position = read_joint_positions()

    # Start placement monitor.
    monitor_cmd = sim.ros_command(sim.SIM, [
        "/usr/bin/python3", "-u", f"{sim.CONTROL}/monitor_apple_trial.py",
        "--timeout", str(MONITOR_TIMEOUT),
    ])
    monitor_log = logs / "monitor.log"

    with monitor_log.open("w") as out:
        monitor = subprocess.Popen(monitor_cmd, stdout=out, stderr=subprocess.STDOUT)

        try:
            time.sleep(2)
            if monitor.poll() is not None:
                raise RuntimeError("Monitor exited before rollout.")

            logging.info("Starting %d-second simulation trial " "at a target of %d Hz.", DURATION, FPS)
            start = time.monotonic()
            steps = 0

            # Execute policy rollout.
            while time.monotonic() - start < DURATION:
                tick = time.monotonic()
                action = predict(driver.observe())

                if time.monotonic() - start >= DURATION:
                    break

                reply = driver.request({"op": "act", "action": action})
                if reply["status"] != "sent":
                    raise RuntimeError("Missing action acknowledgement")

                steps += 1
                time.sleep(max(0, 1 / FPS - (time.monotonic() - tick)))

            elapsed = time.monotonic() - start

            if steps == 0:
                raise RuntimeError("No actions sent.")

            actual_hz = steps / elapsed
            logging.info("Sent %d simulation actions " "in %.1f s (%.2f Hz).", steps, elapsed, actual_hz)
            row.update(actions=steps, duration_s=round(elapsed, 2), actual_hz=round(actual_hz, 2))

            # Briefly allow monitor to finalise its verdict.
            monitor.wait(timeout=MONITOR_TIMEOUT - DURATION + 10)

        finally:
            if monitor.poll() is None:
                monitor.terminate()
                try:
                    monitor.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    monitor.kill()
                    monitor.wait()

    # Evaluate placement BEFORE retreat.
    verdict = monitor_log.read_text(errors="replace")

    if "Traceback (most recent call last)" in verdict:
        row["outcome"] = "INCONCLUSIVE"
        row["verdict"] = "Monitor error"
        raise RuntimeError("Monitor error")
    elif "SUCCESS - Release and placement confirmed" in verdict:
        row["outcome"] = "SUCCESS"
        row["verdict"] = "Release and placement confirmed"
    elif "FAIL" in verdict or "INCOMPLETE" in verdict:
        row["outcome"] = "FAIL"
        row["verdict"] = "Placement not confirmed"
    else:
        row["outcome"] = "INCONCLUSIVE"
        row["verdict"] = "No recognised monitor verdict"
        raise RuntimeError("Missing monitor verdict")

    logging.info("RESULT: %s", row["outcome"])

    # Retreat smoothly to initial position.
    logging.info("Returning to initial position...")
    current_position = read_joint_positions()
    retreat_steps = int(RETREAT_DURATION * FPS)

    for i in range(1, retreat_steps + 1):
        tick = time.monotonic()
        alpha = i / retreat_steps

        # Smooth interpolation.
        alpha = alpha * alpha * (3.0 - 2.0 * alpha)

        action = [
            current + alpha * (initial - current)
            for current, initial in zip(current_position, initial_position)
        ]

        reply = driver.request({"op": "act", "action": action})
        if reply["status"] != "sent":
            raise RuntimeError("Missing retreat acknowledgement")

        time.sleep(max(0, 1 / FPS - (time.monotonic() - tick)))

    logging.info("Retreat commands completed.")


def show_summary(rows, requested, batch_dir):
    counts = Counter(row["outcome"] for row in rows)
    success = counts["SUCCESS"]
    fail = counts["FAIL"]
    attempted = len(rows)
    scored = success + fail

    print("\n" + "=" * 76)
    print("PI0.5 BATCH SUMMARY")
    print("=" * 76)
    print(f"{'Trial':>5} " f"{'Apple X':>10} " f"{'Apple Y':>10} " f"{'Result':<15} " f"{'Hz':>6}")

    for row in rows:
        print(
            f"{row['trial']:>5} " f"{row['apple_x'] or '-':>10} "
            f"{row['apple_y'] or '-':>10} " f"{row['outcome']:<15} "
            f"{row['actual_hz'] or '-':>6}"
        )

    print("-" * 76)
    print(f"Requested: {requested}")
    print(f"Attempted: {attempted}")
    print(f"Not run: {requested - attempted}")
    print(f"Success: {success}")
    print(f"Fail: {fail}")
    print(f"Inconclusive: {counts['INCONCLUSIVE']}")
    print(f"Errors: {counts['ERROR']}")
    print(f"Interrupted: {counts['INTERRUPTED']}")

    if attempted:
        print(f"Success / attempted: " f"{success}/{attempted} " f"({100 * success / attempted:.2f}%)")

    if scored:
        print(f"Success rate (scored trials): " f"{success}/{scored} " f"({100 * success / scored:.2f}%)")
    else:
        print("Success rate: N/A")

    print(f"Results CSV: {batch_dir / 'results.csv'}")
    print(f"Batch logs: {batch_dir}")
    print("=" * 76)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trials", nargs="?", type=int, default=5)
    args = parser.parse_args()

    if args.trials < 1:
        parser.error("Trials must be a positive integer.")

    BATCH_ROOT.mkdir(parents=True, exist_ok=True)
    batch_dir = Path(tempfile.mkdtemp(prefix=time.strftime("batch_%Y%m%d_%H%M%S_"), dir=BATCH_ROOT))

    logging.basicConfig(
        level=logging.INFO, format="%(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(batch_dir / "batch.log")],
    )

    rows = []
    failed = False
    logging.info("Batch logs: %s", batch_dir)

    with (batch_dir / "results.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS)
        writer.writeheader()
        out.flush()

        try:
            features = json.loads((sim.DATA / "meta/info.json").read_text())["features"]
            state_names = features["observation.state"]["names"]
            action_names = features["action"]["names"]

            subprocess.run(["sudo", "-v"], check=True)

            with sim.match_simulator_profile() as profile:
                sim.check_sim(profile)

                # ==================================
                # LOAD PI0.5 MODEL ONLY ONCE
                # ==================================
                logging.info("Loading Pi0.5 model for entire batch...")
                predict, reset = sim.load_policy()
                logging.info("Pi0.5 model loaded successfully.")

                # CONNECT ROBOT DRIVER ONLY ONCE.
                with sim.connect(state_names, action_names, batch_dir, profile) as driver:
                    targets = predict(driver.observe())
                    logging.info("LIVE INPUT PASS: %d finite targets.", len(targets))

                    # ==================================
                    # CONTINUOUS TRIAL LOOP
                    # ==================================
                    for trial in range(1, args.trials + 1):
                        logging.info("\n========== TRIAL %d/%d ==========", trial, args.trials)
                        logs = batch_dir / f"trial_{trial:03d}"
                        logs.mkdir()

                        row = dict.fromkeys(FIELDS, "")
                        row.update(
                            trial=trial, rollout_log_dir=str(logs),
                            batch_log=str(batch_dir / "batch.log"),
                        )

                        try:
                            run_trial(driver, predict, reset, logs, state_names, action_names, row)
                            row["exit_code"] = 0

                        except KeyboardInterrupt:
                            row["outcome"] = "INTERRUPTED"
                            row["exit_code"] = 130
                            failed = True
                            logging.warning("Trial interrupted.")

                        except Exception:
                            if row["outcome"] != "INCONCLUSIVE":
                                row["outcome"] = "ERROR"
                            row["exit_code"] = 1
                            failed = True
                            logging.exception("Trial stopped.")

                        finally:
                            rows.append(row)
                            writer.writerow(row)
                            out.flush()

                        counts = Counter(r["outcome"] for r in rows)
                        logging.info("Running total: %d success, %d fail", counts["SUCCESS"], counts["FAIL"])

                        if failed:
                            logging.error("Stopping batch.")
                            break

                        # No model reload or extra waiting.
                        # Next iteration resets the environment.

        except (Exception, KeyboardInterrupt):
            logging.exception("Batch stopped.")
            failed = True

    show_summary(rows, args.trials, batch_dir)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
