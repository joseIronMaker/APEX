#!/usr/bin/env python3
"""
Camera watchdog — restarts the ascamera when it stops publishing.

Subscribes to the camera image topic. If no frame arrives for TIMEOUT seconds,
kills the camera process, resets USB, and relaunches. Waits COOLDOWN seconds
after each restart before monitoring again.
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
import subprocess
import time
import threading


CAMERA_TOPIC = '/ascamera_hp60c/camera_publisher/rgb0/image'
TIMEOUT = 3.0       # seconds without frames before restart
COOLDOWN = 18.0      # seconds to wait after restart before monitoring
USB_DEVICE = '/sys/bus/usb/devices/1-2.3.3/authorized'


class CameraWatchdog(Node):
    def __init__(self):
        super().__init__('camera_watchdog')
        self.last_frame_time = time.monotonic()
        self.restarting = False
        self.restart_count = 0

        self.sub = self.create_subscription(
            Image, CAMERA_TOPIC, self._frame_cb, 1)

        self.timer = self.create_timer(1.0, self._check)
        self.get_logger().info(
            f'Camera watchdog started — timeout={TIMEOUT}s, topic={CAMERA_TOPIC}')

    def _frame_cb(self, msg):
        self.last_frame_time = time.monotonic()

    def _check(self):
        if self.restarting:
            return
        elapsed = time.monotonic() - self.last_frame_time
        if elapsed > TIMEOUT:
            self.restart_count += 1
            self.get_logger().warn(
                f'No frames for {elapsed:.1f}s — restarting camera '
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
