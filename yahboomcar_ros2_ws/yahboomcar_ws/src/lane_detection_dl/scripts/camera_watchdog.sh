#!/bin/bash
# Camera watchdog — restarts camera + DL node when USB freezes
# Run as: nohup bash camera_watchdog.sh > /tmp/watchdog.log 2>&1 &

source /opt/ros/humble/setup.bash
source /home/jetson/yahboomcar_ros2_ws/software/library_ws/install/setup.bash
source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash

CHECK_INTERVAL=10  # seconds between checks
FAIL_THRESHOLD=2   # consecutive failures before reset

fail_count=0

echo "[watchdog] Started — checking camera every ${CHECK_INTERVAL}s"

while true; do
    sleep $CHECK_INTERVAL

    # Check if camera publishes (timeout 5s, need at least 1 message)
    hz_output=$(timeout 6 ros2 topic hz /ascamera_hp60c/camera_publisher/rgb0/image 2>&1 | head -2)

    if echo "$hz_output" | grep -q "average rate"; then
        fail_count=0
        continue
    fi

    fail_count=$((fail_count + 1))
    echo "[watchdog] Camera not publishing (fail $fail_count/$FAIL_THRESHOLD)"

    if [ $fail_count -lt $FAIL_THRESHOLD ]; then
        continue
    fi

    echo "[watchdog] Camera dead — resetting USB hub + relaunching"
    fail_count=0

    # Kill camera + DL node (DL must restart to resubscribe)
    pkill -9 -f '[a]scamera_node' || true
    pkill -9 -f '[c]amera_app' || true
    pkill -9 -f '[i]mage_subscriber_dl' || true
    pkill -9 -f '[a]uto_labeler' || true
    sleep 1

    # Level 1: reset ONLY camera device (not the whole hub — that kills LiDAR + chasis)
    echo 'yahboom' | sudo -S sh -c 'echo 0 > /sys/bus/usb/devices/1-2.3.3/authorized' 2>/dev/null
    sleep 3
    echo 'yahboom' | sudo -S sh -c 'echo 1 > /sys/bus/usb/devices/1-2.3.3/authorized' 2>/dev/null
    sleep 5

    # Verify USB device detected
    if ! lsusb | grep -q NOVATEK; then
        echo "[watchdog] WARNING: camera not detected after USB reset"
        continue
    fi
    echo "[watchdog] Camera USB detected — relaunching nodes"

    # Relaunch camera
    nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/software/library_ws/install/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 launch yahboomcar_depth camera_app.launch.py' > /tmp/camera.log 2>&1 &
    sleep 15

    # Verify camera publishes
    hz_check=$(timeout 8 ros2 topic hz /ascamera_hp60c/camera_publisher/rgb0/image 2>&1 | head -2)
    if ! echo "$hz_check" | grep -q "average rate"; then
        echo "[watchdog] Camera still not publishing after relaunch"
        continue
    fi
    echo "[watchdog] Camera OK — relaunching DL + auto_labeler"

    # Relaunch DL lane detection
    nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 run lane_detection image_subscriber_dl --ros-args -p engine_path:=/home/jetson/lane_model/unet_lane_fp16.engine -p enable_web_view:=true -p headless:=true' > /tmp/dl_lane.log 2>&1 &

    # Relaunch auto_labeler
    nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 run lane_detection auto_labeler --ros-args -p processing_enabled:=true -p auto_label_enabled:=true -p auto_label_dir:=/home/jetson/lane_data -p headless:=true' > /tmp/autolabel.log 2>&1 &

    sleep 8
    echo "[watchdog] Recovery complete"
done
