#!/usr/bin/env python3
"""
system_watchdog.py — Monitors camera, LiDAR, and chassis driver.
Restarts only what dies. Runs alongside the pipeline.

Usage:
  python3 system_watchdog.py

Topics monitored:
  - /ascamera_hp60c/camera_publisher/rgb0/image  (camera)
  - /scan                                         (LiDAR)
  - /vel_raw                                      (chassis driver)
"""

import subprocess
import time
import signal
import sys

# ── Configuration ──
CHECK_INTERVAL = 5       # seconds between checks
CAMERA_TIMEOUT = 10      # seconds without camera → restart
LIDAR_TIMEOUT = 10       # seconds without LiDAR → restart
DRIVER_TIMEOUT = 15      # seconds without driver → restart
COOLDOWN = 20            # seconds after restart before monitoring again

ROS_SOURCE = (
    "source /opt/ros/humble/setup.bash && "
    "source /home/jetson/yahboomcar_ros2_ws/software/library_ws/install/setup.bash && "
    "source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash"
)

# ── State ──
last_camera = time.time()
last_lidar = time.time()
last_driver = time.time()
camera_cooldown_until = 0
lidar_cooldown_until = 0
driver_cooldown_until = 0


def log(msg):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] WATCHDOG: {msg}", flush=True)


def topic_alive(topic, timeout_sec=4):
    """Check if a topic is publishing by running ros2 topic hz briefly."""
    try:
        result = subprocess.run(
            ["bash", "-c", f"source /opt/ros/humble/setup.bash && timeout {timeout_sec} ros2 topic hz {topic} 2>&1 | head -1"],
            capture_output=True, text=True, timeout=timeout_sec + 2
        )
        return "average rate" in result.stdout
    except Exception:
        return False


def restart_camera():
    log("Camera down — restarting (camera only, no hub reset)")
    subprocess.run(["bash", "-c",
        "pkill -9 -f 'camera_app.launch' 2>/dev/null; "
        "sleep 1; "
        "pkill -9 -f '[a]scamera_node' 2>/dev/null; "
        "pkill -9 -f '[c]amera_app' 2>/dev/null; "
        "pkill -9 -f '[i]mage_compressor' 2>/dev/null; "
        "sleep 2; "
        "echo 1-2.3.3 > /sys/bus/usb/drivers/usb/unbind 2>/dev/null; "
        "sleep 3; "
        "echo 1-2.3.3 > /sys/bus/usb/drivers/usb/bind 2>/dev/null; "
        "sleep 3; "
        "echo on > /sys/bus/usb/devices/1-2.3.3/power/control 2>/dev/null; "
        f"nohup bash -c '{ROS_SOURCE} && "
        "ros2 launch yahboomcar_depth camera_app.launch.py' > /tmp/camera.log 2>&1 &"
    ])
    log("Camera restart issued")


def restart_lidar():
    log("LiDAR down — restarting")
    subprocess.run(["bash", "-c",
        "pkill -9 -f 'sllidar_c1_launch' 2>/dev/null; "
        "pkill -9 -f '[s]llidar_node' 2>/dev/null; "
        "sleep 2; "
        f"nohup bash -c '{ROS_SOURCE} && "
        "ros2 launch sllidar_ros2 sllidar_c1_launch.py' > /tmp/lidar.log 2>&1 &"
    ])
    log("LiDAR restart issued")


def restart_driver():
    log("Chassis driver down — restarting")
    subprocess.run(["bash", "-c",
        "killall Ackman_driver joy_ctrl joy_node 2>/dev/null; "
        "sleep 2; "
        f"nohup bash -c '{ROS_SOURCE} && "
        "ros2 launch yahboomcar_ctrl yahboomcar_joy_launch.py' > /tmp/driver.log 2>&1 &"
    ])
    log("Driver restart issued")


def shutdown(sig, frame):
    log("Shutting down")
    sys.exit(0)


signal.signal(signal.SIGINT, shutdown)
signal.signal(signal.SIGTERM, shutdown)

log("Started — monitoring camera, LiDAR, driver")

while True:
    now = time.time()

    # ── Camera ──
    if now > camera_cooldown_until:
        if topic_alive("/ascamera_hp60c/camera_publisher/rgb0/image"):
            last_camera = now
        elif now - last_camera > CAMERA_TIMEOUT:
            restart_camera()
            last_camera = now
            camera_cooldown_until = now + COOLDOWN

    # ── LiDAR ──
    if now > lidar_cooldown_until:
        if topic_alive("/scan"):
            last_lidar = now
        elif now - last_lidar > LIDAR_TIMEOUT:
            restart_lidar()
            last_lidar = now
            lidar_cooldown_until = now + COOLDOWN

    # ── Driver ──
    if now > driver_cooldown_until:
        if topic_alive("/vel_raw"):
            last_driver = now
        elif now - last_driver > DRIVER_TIMEOUT:
            restart_driver()
            last_driver = now
            driver_cooldown_until = now + COOLDOWN

    time.sleep(CHECK_INTERVAL)
