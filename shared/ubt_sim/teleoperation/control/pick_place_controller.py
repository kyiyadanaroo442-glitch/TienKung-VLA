#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""抓放任务控制器。

继承 RobotController 基类，实现苹果抓取与放置任务逻辑。
"""

import os
import sys
import threading
from time import sleep, perf_counter
from time import monotonic

import numpy as np
from geometry_msgs.msg import Point
from std_msgs.msg import Bool

# 支持直接运行和包导入两种方式
try:
    from .robot_controller import RobotController
    from . import constants
except ImportError:
    _dir = os.path.dirname(os.path.abspath(__file__))
    if _dir not in sys.path:
        sys.path.insert(0, _dir)
    from robot_controller import RobotController
    import constants


class PickPlaceController(RobotController):
    """抓放任务控制器：随机苹果位置 → 抓取 → 放置 → 复位。"""

    def __init__(self, node_name: str = "pick_place_node"):
        urdf_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "right_arm.urdf")
        super().__init__(node_name=node_name, urdf_path=urdf_path)

    def random_apple(self):
        """Use fixed apple coordinates if provided; otherwise randomize."""

        fixed_x = os.environ.get("APPLE_X")
        fixed_y = os.environ.get("APPLE_Y")

        if (fixed_x is None) != (fixed_y is None):
            raise ValueError("Provide both APPLE_X and APPLE_Y")

        if fixed_x is not None:
            x = float(fixed_x)
            y = float(fixed_y)
            mode = "FIXED"
        else:
            x = float(np.random.uniform(-0.015, 0.015))
            y = float(np.random.uniform(-0.04, 0.0))
            mode = "RANDOM"

        self.get_logger().info(
            f"[{mode} APPLE] x={x:.3f}, y={y:.3f}"
        )

        self.apple_pub.publish(Point(x=x, y=y, z=0.0))
        return x, y

    def move_right_arm_checked(self, xyz, rpy, base, timeout=8.0,tolerance=0.035 ):
        """Move arm and verify it reaches the commanded joint position."""

        self.get_logger().info(
            f"[MOVE] Starting target xyz={xyz}"
        ) 

        # Execute the existing IK movement
        self.move_right_arm(
            xyz,
            rpy,
            base_position=base
        )

        # IK-calculated target, not asynchronous command feedback
        target = np.asarray(self.right_joints, dtype=float)

        if target.shape != (7,) or not np.all(np.isfinite(target)):
            self.get_logger().error("[MOVE] Invalid IK target")
            return False

        start = monotonic()
        stable_count = 0
        last_error = None

        while monotonic() - start < timeout:

            actual = np.asarray(
                self.latest_arm_right_pos,
                dtype=float
            )

            if actual.shape == (7,) and np.all(np.isfinite(actual)):

                error = float(np.max(np.abs(target - actual)))
                last_error = error

                if error <= tolerance:
                    stable_count += 1

                    if stable_count >= 3:
                        self.get_logger().info(
                            f"[MOVE OK] Joint error={error:.4f} rad"
                        )
                        return True
                else:
                    stable_count = 0

            sleep(0.1)

        self.get_logger().error(
            f"[MOVE TIMEOUT] Target xyz={xyz}, "
            f"last error={last_error:.4f} rad, "
            f"tolerance={tolerance:.4f} rad"
        ) 

        return False
    def pick(self, x, y):

        base = list(self.ARM_HOME[7:])

        # Preserve calibrated grasp settings
        if -0.035 <= y <= -0.0275:
            grasp_y_bias = 0.01
        else:
            grasp_y_bias = 0.0

        grasp_x_adjust = float(os.environ.get("GRASP_X_ADJUST", "0.0"))

        grasp_x = -0.05 + x + grasp_x_adjust
        grasp_y = grasp_y_bias + y

        rpy = [0.0, 4.0, 20.0]

        # Small sideways clearance before grasping
        side_offset = float(os.environ.get("APPROACH_SIDE_Y ", "0.025"))
        approach_y = grasp_y + side_offset
        
      
        self.get_logger().info(
            f"[PICK] Apple x={x:.4f}, y={y:.4f}"
        )

        self.get_logger().info(
            f"[PICK] Final Target x={grasp_x:.4f}, "
            f"y={grasp_y:.4f}"
        )
        self.get_logger().info(
            f"[SIDE APPROACH] Approach Y={approach_y:.4f}, "
            f"Final Y={grasp_y:.4f}"
        )
        

        # STEP 1: Open gripper
        self.open_hand("right")
        sleep(0.5)

        # STEP 2: Raise arm before horizontal movement
        if not self.move_right_arm_checked(
            [0.0, 0.0, 0.10],
            [0.0, 0.0, 0.0],
            base,
            tolerance=0.07
        ):
            return False

        
        # STEP 3: Move to the side of the apple while raised
        if not self.move_right_arm_checked(
            [grasp_x, approach_y, 0.10],
            rpy,
            base,
            tolerance=0.07
        ):
            return False

        # STEP 4: Descend beside the apple
        # Maintain the small sideways clearance
        if not self.move_right_arm_checked(
            [grasp_x, approach_y, 0.04],
            rpy,
            base,
            tolerance=0.07
        ):
            return False

        # STEP 5: Lower further beside the apple
        if not self.move_right_arm_checked(
            [grasp_x, grasp_y, 0.04],
            rpy,
            base,
            tolerance=0.07
        ):
            return False

        # STEP 6: Short final approach toward the apple
        # Move only 2.5 cm sideways and 2 cm down
        if not self.move_right_arm_checked(
            [grasp_x, grasp_y, -0.03],
            rpy,
            base,
            tolerance=0.035
        ):
            return False
        # STEP 7: Final grasp position
        if not self.move_right_arm_checked(
            [grasp_x, grasp_y, -0.09],
            rpy,
            base,
            tolerance=0.035
        ):
            return False

       
        self.get_logger().info(
            "[GRASP] Arm reached final commanded position."
        )

        sleep(0.3)
        self.get_logger().info("[GRASP] Closing gripper...")
        self.close_hand("right", grip=0.2)
        sleep(1.2)




        # STEP 8: First lift - 5 cm upward
        if not self.move_right_arm_checked(
            [grasp_x, grasp_y, -0.04],
            rpy,
            base,
            tolerance=0.07
        ):
            return False

        sleep(0.3)

        # STEP 9: Lift higher while retaining X/Y
        if not self.move_right_arm_checked(
            [grasp_x, grasp_y, 0.10],
            rpy,
            base,
            tolerance=0.07
        ):
            return False
        sleep(0.3)

        self.get_logger().info(
            "[PICK] Lift sequence completed."
        )

        return True

    def pick_new(self, x, y):
        """
        Use the same verified approach strategy as pick().
        """
        return self.pick(x, y)

    def place(self):
        base = list(self.ARM_HOME[7:])

        # Move to plate
        self.move_right_arm(
            [0.0, 0.13, 0.0],
            [0, 15.0, 30.0],
            base_position=base
        )
        sleep(0.8)

        # Lower slightly for placement
        self.move_right_arm(
            [0.0, 0.13, 0.0],
            [0, 20.0, 30.0],
            base_position=base
        )
        sleep(0.8)

        # Release apple
        t = perf_counter()
        self.get_logger().info("[PLACE] Opening hand...")

        self.open_hand("right")
        self.get_logger().info(
            f"[PLACE] Hand opening took {perf_counter()-t:.2f}s"
        )

        t = perf_counter()
        sleep(0.2)
        self.get_logger().info(
            f"[PLACE] Release wait took {perf_counter()-t:.2f}s"
        )

        # Lift straight upward first
        t = perf_counter()
        self.get_logger().info("[PLACE] Starting upward retreat...")

        self.move_right_arm(
            [0.0, 0.13, 0.20],
            [0.0, 20.0, 30.0],
            base_position=base 
        )

        self.get_logger().info(
            f"[PLACE] Upward retreat took {perf_counter()-t:.2f}s"
        )

        sleep(1.0)

        # Move away from plate while hand is high
        self.move_right_arm(
            [0.0, 0.0, 0.20],
            [0, 20.0, 30.0],
            base_position=base
        )
        sleep(0.5)
    def reset_sim(self):
        """发布仿真重置信号。"""
        msg = Bool()
        msg.data = True
        self.reset_pub.publish(msg)
        self.get_logger().info("Sent simulation reset command")

    def run_task(self):
        """编排完整抓放流程：reset → 随机苹果 → 抓取 → 放置 → 归位 → 检查 → 重置。"""
        self.reset()
        x, y = self.random_apple()
        sleep(5)
        if not self.pick(x, y):
            self.get_logger().error(
                "[TASK FAILED] Arm did not complete the grasp sequence."
            )
            return

        self.place()
        self.home()
        sleep(2)
        self.get_logger().info(f"Final Task Completion Check: {self.latest_task_dist:.4f}")
        self.reset_sim()


def main():
    import rclpy
    rclpy.init()
    node = PickPlaceController()
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()
    try:
        node.run_task()
    except KeyboardInterrupt:
        pass
    finally:
        sleep(1)
    rclpy.shutdown()


if __name__ == "__main__":
    main()

# y -> 右 x -> 前 z -> 上
