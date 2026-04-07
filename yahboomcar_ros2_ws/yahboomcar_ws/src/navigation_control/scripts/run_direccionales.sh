#!/bin/bash
# ===========================================================
# Auto-restart wrapper for direccionales_node.py
# ===========================================================
# - Restarts the python node if it crashes (2s cooldown).
# - No explicit serial port: auto-detect inside the python node
#   skips reserved symlinks (/dev/myserial chassis, /dev/rplidar)
#   so the Arduino gets found wherever it ended up after USB
#   re-enumeration (reboot, hub reset, replug, etc).
# - All output redirected by the launcher (use nohup ... > log).
# ===========================================================

source /opt/ros/humble/setup.bash
source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash

SCRIPT="/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/navigation_control/share/navigation_control/scripts/direccionales_node.py"

while true; do
  echo "[$(date +%H:%M:%S)] Starting direccionales_node..."
  python3 "$SCRIPT"
  rc=$?
  echo "[$(date +%H:%M:%S)] direccionales_node exited (rc=$rc), restarting in 2s..."
  sleep 2
done
