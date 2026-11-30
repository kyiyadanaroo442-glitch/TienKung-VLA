"""Read TienKung arm status/targets from ROS or an existing bag. Sends no commands."""
import argparse
import math
import time
from pathlib import Path

RIGHT = tuple(range(21, 28))
LEFT = tuple(range(11, 18))
STATUS = "/arm/status"
TARGET = "/arm/cmd_pos"


class Summary:
    def __init__(self):
        self.messages = {STATUS: 0, TARGET: 0}
        self.partial = 0
        self.wrong_order = 0
        self.unexpected_targets = set()
        self.bounds = {topic: {} for topic in self.messages}

    def add(self, topic, message):
        self.messages[topic] += 1
        entries = message.status if topic == STATUS else message.cmds
        ids = [v.name for v in entries]
        if topic == STATUS:
            if any(ids.count(i) != 1 for i in RIGHT):
                self.partial += 1
            elif tuple(ids[len(LEFT):len(LEFT) + len(RIGHT)]) != RIGHT:
                self.wrong_order += 1
        else:
            self.unexpected_targets.update(set(ids) - set(RIGHT))
        for value in entries:
            if value.name not in RIGHT or not math.isfinite(value.pos):
                continue
            limits = self.bounds[topic].get(value.name)
            self.bounds[topic][value.name] = (
                (value.pos, value.pos) if limits is None else
                (min(limits[0], value.pos), max(limits[1], value.pos))
            )

    def span(self, topic, motor):
        limits = self.bounds[topic].get(motor)
        return "no data" if limits is None else f"{limits[1] - limits[0]:.5f}"

    def report(self):
        print(f"Status messages: {self.messages[STATUS]}. Target messages: {self.messages[TARGET]}.")
        print(f"Status packets with missing/duplicate right IDs: {self.partial}.")
        print(f"Complete right sets that old positional slicing would drop/misread: {self.wrong_order}.")
        print(f"Command IDs outside 21-27: {sorted(self.unexpected_targets)}")
        print("ID   target range (rad)   feedback range (rad)")
        for motor in RIGHT:
            print(f"{motor:2}   {self.span(TARGET, motor):>13}   {self.span(STATUS, motor):>15}")
        print("Ranges are peak-to-peak across the selected interval, not paired target-tracking errors.")


def read_bag(path, summary, types):
    import rosbag2_py
    import yaml
    from rclpy.serialization import deserialize_message
    metadata = yaml.safe_load((path / "metadata.yaml").read_text())
    storage = metadata["rosbag2_bagfile_information"]["storage_identifier"]
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path), storage_id=storage),
                rosbag2_py.ConverterOptions("", ""))
    expected = {STATUS: "bodyctrl_msgs/msg/MotorStatusMsg", TARGET: "bodyctrl_msgs/msg/CmdSetMotorPosition"}
    available = {entry.name: entry.type for entry in reader.get_all_topics_and_types()}
    selected = [t for t in types if available.get(t) == expected[t]]
    if not selected:
        raise SystemExit("Bag has no matching arm topics with the vendor message types.")
    reader.set_filter(rosbag2_py.StorageFilter(topics=selected))
    while reader.has_next():
        topic, data, _ = reader.read_next()
        summary.add(topic, deserialize_message(data, types[topic]))


def listen(seconds, summary, types):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    rclpy.init()
    node = rclpy.create_node("inspect_tienkung_arm_feedback")
    try:
        for topic, message_type in types.items():
            node.create_subscription(message_type, topic, lambda msg, t=topic: summary.add(t, msg),
                                     qos_profile_sensor_data)
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--bag", type=Path, help="Read a ROS 2 bag directory with metadata.yaml, without replaying.")
    group.add_argument("--seconds", type=float, default=15.0, help="Listen only, for this many seconds.")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be positive and finite")
    from bodyctrl_msgs.msg import CmdSetMotorPosition, MotorStatusMsg
    types = {STATUS: MotorStatusMsg, TARGET: CmdSetMotorPosition}
    summary = Summary()
    if args.bag:
        read_bag(args.bag, summary, types)
    else:
        listen(args.seconds, summary, types)
    summary.report()


if __name__ == "__main__":
    main()
