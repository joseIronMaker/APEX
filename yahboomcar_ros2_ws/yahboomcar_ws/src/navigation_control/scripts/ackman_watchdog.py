#!/usr/bin/env python3
"""
Ackman watchdog — restarts the chassis driver when /vel_raw stops.

Pairs with run_ackman.sh (auto-restart wrapper). When the driver goes
silent (MCU firmware lockup, DDS buffer stall, etc.), this node kills
the Python process and run_ackman.sh relaunches it automatically.

Heartbeat source: /vel_raw (published at 10 Hz by Ackman_driver_A1).
BEST_EFFORT QoS + depth=1 — no backpressure, callback just stamps time.

Grace period at startup: lets the driver come up before monitoring.
Cooldown after restart: gives the relaunched driver time to publish.
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import Twist
import subprocess
import time
import threading


VEL_RAW_TOPIC = '/vel_raw'
TIMEOUT       = 5.0   # seconds without /vel_raw before restart
GRACE_PERIOD  = 15.0  # seconds at startup before first check
COOLDOWN      = 12.0  # seconds to wait after kill before monitoring again


class AckmanWatchdog(Node):
    def __init__(self):
        super().__init__('ackman_watchdog')
        self.start_time = time.monotonic()
        self.last_msg_time = time.monotonic()
        self.restarting = False
        self.restart_count = 0

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1)

        self.sub = self.create_subscription(
            Twist, VEL_RAW_TOPIC, self._heartbeat_cb, qos)

        self.timer = self.create_timer(1.0, self._check)
        self.get_logger().info(
            f'Ackman watchdog started — timeout={TIMEOUT}s, '
            f'grace={GRACE_PERIOD}s, heartbeat={VEL_RAW_TOPIC}')

    def _heartbeat_cb(self, msg):
        self.last_msg_time = time.monotonic()

    def _check(self):
        if self.restarting:
            return
        if (time.monotonic() - self.start_time) < GRACE_PERIOD:
            return
        elapsed = time.monotonic() - self.last_msg_time
        if elapsed > TIMEOUT:
            self.restart_count += 1
            self.get_logger().warn(
                f'No /vel_raw for {elapsed:.1f}s — killing Ackman driver '
                f'(restart #{self.restart_count}). run_ackman.sh will relaunch.')
            self.restarting = True
            threading.Thread(target=self._kill_and_wait, daemon=True).start()

    def _kill_and_wait(self):
        try:
            # Kill the Python driver only — run_ackman.sh will relaunch.
            # Use pattern that matches the wrapper's child python3 process.
            subprocess.run(
                ['pkill', '-9', '-f', 'Ackman_driver_A1'],
                capture_output=True, timeout=5)
            self.get_logger().info(
                f'Ackman driver killed (#{self.restart_count}), '
                f'cooldown {COOLDOWN}s while wrapper relaunches...')
            time.sleep(COOLDOWN)
            self.last_msg_time = time.monotonic()
        except Exception as e:
            self.get_logger().error(f'Kill failed: {e}')
        finally:
            self.restarting = False


def main(args=None):
    rclpy.init(args=args)
    node = AckmanWatchdog()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
