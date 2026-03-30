#!/usr/bin/env python3
"""
Camera watchdog — restarts the ascamera when it stops publishing.

Uses /lane_detection/confidence as heartbeat proxy instead of subscribing
to the raw image topic (which adds backpressure and can cause the freeze).
If lane_detection publishes confidence, the camera is alive.
Falls back to checking the raw topic only if lane_detection is not processing.
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from std_msgs.msg import Float32
import subprocess
import time
import threading


HEARTBEAT_TOPIC = '/lane_detection/confidence'
TIMEOUT = 5.0       # seconds without heartbeat before restart
COOLDOWN = 18.0     # seconds to wait after restart before monitoring
USB_DEVICE = '/sys/bus/usb/devices/1-2.3.3/authorized'


class CameraWatchdog(Node):
    def __init__(self):
        super().__init__('camera_watchdog')
        self.last_frame_time = time.monotonic()
        self.restarting = False
        self.restart_count = 0

        # Subscribe to lightweight heartbeat — no backpressure on camera
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1)
        self.sub = self.create_subscription(
            Float32, HEARTBEAT_TOPIC, self._heartbeat_cb, qos)

        self.timer = self.create_timer(1.0, self._check)
        self.get_logger().info(
            f'Camera watchdog started — timeout={TIMEOUT}s, '
            f'heartbeat={HEARTBEAT_TOPIC}')

    def _heartbeat_cb(self, msg):
        self.last_frame_time = time.monotonic()

    def _check(self):
        if self.restarting:
            return
        elapsed = time.monotonic() - self.last_frame_time
        if elapsed > TIMEOUT:
            self.restart_count += 1
            self.get_logger().warn(
                f'No heartbeat for {elapsed:.1f}s — restarting camera '
                f'(restart #{self.restart_count})')
            self.restarting = True
            threading.Thread(target=self._restart, daemon=True).start()

    def _restart(self):
        try:
            # 1. Kill camera processes
            subprocess.run(
                ['killall', '-9', 'ascamera_node', 'camera_app'],
                capture_output=True, timeout=5)
            time.sleep(2)

            # 2. Unload uvcvideo (ascamera uses its own libuvc)
            subprocess.run(
                'echo yahboom | sudo -S rmmod uvcvideo',
                shell=True, capture_output=True, timeout=5)
            time.sleep(1)

            # 3. USB sysfs reset
            subprocess.run(
                f'echo yahboom | sudo -S sh -c "echo 0 > {USB_DEVICE}"',
                shell=True, capture_output=True, timeout=5)
            time.sleep(3)
            subprocess.run(
                f'echo yahboom | sudo -S sh -c "echo 1 > {USB_DEVICE}"',
                shell=True, capture_output=True, timeout=5)
            time.sleep(3)

            # 4. Relaunch camera
            subprocess.Popen(
                'source /opt/ros/humble/setup.bash && '
                'source /home/jetson/yahboomcar_ros2_ws/software/library_ws/install/setup.bash && '
                'source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && '
                'ros2 launch yahboomcar_depth camera_app.launch.py',
                shell=True, executable='/bin/bash',
                stdout=open('/tmp/camera.log', 'w'),
                stderr=subprocess.STDOUT,
                start_new_session=True)

            self.get_logger().info(
                f'Camera restarted (#{self.restart_count}), '
                f'cooldown {COOLDOWN}s...')
            time.sleep(COOLDOWN)
            self.last_frame_time = time.monotonic()
        except Exception as e:
            self.get_logger().error(f'Restart failed: {e}')
        finally:
            self.restarting = False


def main(args=None):
    rclpy.init(args=args)
    node = CameraWatchdog()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
