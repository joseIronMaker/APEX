#!/bin/bash
# Camera-ONLY recovery — NEVER touches USB hub, preserves LiDAR + driver
#
# Strategy:
#   1. Kill camera launch process (stops respawn=True conflict)
#   2. Kill camera nodes
#   3. Unbind/bind camera USB device only (gentler than hub reset)
#   4. Relaunch camera
#
# Called by DL node watchdog via: nohup /home/jetson/camera_recovery.sh &

# Step 1: Kill camera launch + nodes
pkill -9 -f 'camera_app.launch' 2>/dev/null
sleep 1
pkill -9 -f '[a]scamera_node' 2>/dev/null
pkill -9 -f '[c]amera_app' 2>/dev/null
pkill -9 -f '[i]mage_compressor' 2>/dev/null
sleep 2

# Step 2: Unbind/bind camera device only (does NOT affect hub or other devices)
echo "1-2.3.3" > /sys/bus/usb/drivers/usb/unbind 2>/dev/null
sleep 3
echo "1-2.3.3" > /sys/bus/usb/drivers/usb/bind 2>/dev/null
sleep 5

# Step 3: Re-force power management on camera
echo on > /sys/bus/usb/devices/1-2.3.3/power/control 2>/dev/null

# Step 4: Relaunch camera only
source /opt/ros/humble/setup.bash
source /home/jetson/yahboomcar_ros2_ws/software/library_ws/install/setup.bash
source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash

ros2 launch yahboomcar_depth camera_app.launch.py > /tmp/camera.log 2>&1 &

echo "$(date): Camera-only recovery (unbind/bind)" >> /tmp/watchdog_recovery.log
