#!/usr/bin/env python3
"""
Camera watchdog — restarts the ascamera when it stops publishing.

Dual heartbeat strategy (resilient to lane_detection processing toggle):
  1. /lane_detection/confidence — preferred, set by lane DL when processing
  2. /ascamera_hp60c/.../image  — fallback, raw camera frames

Either source updates last_frame_time. BEST_EFFORT QoS + depth=1 means
no backpressure on the camera publisher: callback only updates a
timestamp, no image processing. If both topics are silent for TIMEOUT
seconds, the watchdog restarts ascamera_node (process-only, no USB reset).

Grace period at startup gives the system time to come up.
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from std_msgs.msg import Float32
from sensor_msgs.msg import Image
import subprocess
import time
import threading


CONFIDENCE_TOPIC = '/lane_detection/confidence'
CAMERA_TOPIC     = '/ascamera_hp60c/camera_publisher/rgb0/image'
TIMEOUT       = 5.0   # seconds without ANY heartbeat before restart
GRACE_PERIOD  = 30.0  # seconds at startup before first check
COOLDOWN      = 18.0  # seconds to wait after restart before monitoring
USB_DEVICE = '/sys/bus/usb/devices/1-2.3.3/authorized'


class CameraWatchdog(Node):
    def __init__(self):
        super().__init__('camera_watchdog')
        self.start_time = time.monotonic()
        self.last_frame_time = time.monotonic()
        self.restarting = False
        self.restart_count = 0

        # BEST_EFFORT + depth=1 = no backpressure on publishers.
        # Both callbacks just update a timestamp (essentially free).
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1)

        # Primary heartbeat: confidence from lane_detection (preferred)
        self.sub_conf = self.create_subscription(
            Float32, CONFIDENCE_TOPIC, self._heartbeat_cb, qos)

        # Fallback heartbeat: raw camera frames (covers processing_enabled=false)
        self.sub_cam = self.create_subscription(
            Image, CAMERA_TOPIC, self._heartbeat_cb, qos)

        self.timer = self.create_timer(1.0, self._check)
        self.get_logger().info(
            f'Camera watchdog started — timeout={TIMEOUT}s, '
            f'grace={GRACE_PERIOD}s, dual heartbeat (confidence + raw camera)')

    def _heartbeat_cb(self, msg):
        # Both subscribers funnel here — any frame from any source resets timer.
        self.last_frame_time = time.monotonic()

    def _check(self):
        if self.restarting:
            return
        # Grace period at startup so we don't kill camera before lane DL connects
        if (time.monotonic() - self.start_time) < GRACE_PERIOD:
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
            # 1. Kill camera processes (NO USB reset — that kills LiDAR + driver)
            subprocess.run(
                ['killall', '-9', 'ascamera_node', 'camera_app'],
                capture_output=True, timeout=5)
            time.sleep(3)

            # 2. Relaunch camera (process-only restart)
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
                f'cooldown {COOLDOWN}s... (no USB reset)')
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
