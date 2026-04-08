#!/bin/bash
# ===========================================================
# Auto-restart wrapper for Ackman_driver_A1 (chassis driver)
# ===========================================================
# - Restarts the python driver if it crashes or gets killed by
#   ackman_watchdog.py (2s cooldown).
# - Does NOT export ROS_DOMAIN_ID (pipeline nodes run on domain 0;
#   setting 62 would orphan /cmd_vel from the driver — see
#   feedback_chassis_driver_launch.md).
# - Runs standalone python3 -u, NOT via ros2 launch (ros2 launch
#   from SSH drops env vars and kills yahboom_joy_A1).
# - All output redirected by the launcher (use nohup ... > log).
# ===========================================================

export ROBOT_TYPE=A1
export RPLIDAR_TYPE=c1
export CAMERA_TYPE=nuwa
export INIT_SERVO_S1=90
export INIT_SERVO_S2=30

source /opt/ros/humble/setup.bash
source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash

DRIVER="/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/yahboomcar_bringup/lib/yahboomcar_bringup/Ackman_driver_A1"

while true; do
  echo "[$(date +%H:%M:%S)] Starting Ackman_driver_A1..."
  python3 -u "$DRIVER"
  rc=$?
  echo "[$(date +%H:%M:%S)] Ackman_driver_A1 exited (rc=$rc), restarting in 2s..."
  sleep 2
done
