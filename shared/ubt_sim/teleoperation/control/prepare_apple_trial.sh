#!/bin/bash
set -e

export ROS_DOMAIN_ID=146

if [ "$#" -eq 2 ]; then
    X="$1"
    Y="$2"
else
    read -r X Y < <(/usr/bin/python3 - <<'PY'
import random
print(
    round(random.uniform(-0.015, 0.015), 4),
    round(random.uniform(-0.04, 0.0), 4)
)
PY
)
fi

echo "================================"
echo "Preparing ACT test"
echo "Apple X=$X, Y=$Y"
echo "================================"

# 1. Reset the simulator first
ros2 topic pub --once /sim/cmd_reset \
std_msgs/msg/Bool "{data: true}"

sleep 2

# 2. Move robot to calibrated pick-and-place ready pose
/usr/bin/python3 /ubt_sim/teleoperation/control/reset.py

sleep 3

# 3. Position apple AFTER simulator reset
ros2 topic pub --once /scene/apple/offset \
geometry_msgs/msg/Point \
"{x: $X, y: $Y, z: 0.0}"

sleep 2

echo "================================"
echo "Robot reset commands sent"
echo "Apple position: X=$X, Y=$Y"
echo "Check robot pose visually before rollout."
echo "================================"
