#!/usr/bin/env python3
"""
direccionales_node.py — ROS2 -> Arduino Nano serial bridge for turn signals.

Subscribes:
  /direccionales/cmd  (UInt8)  — 0=OFF, 1=LEFT, 2=RIGHT, 3=HAZARD

Forwards 1 byte ('0','L','R','H') to the Arduino Nano via USB serial
(115200 baud) on each *change*. The Arduino keeps the last state until
a new byte arrives — no heartbeat, no watchdog (per Arduino design).

Auto-detects the serial port: tries /dev/ttyUSB0..3, then /dev/ttyACM0..3.
If the Arduino is unplugged, the node logs and keeps retrying every
`reconnect_interval` seconds — it never crashes the navigation pipeline.
On shutdown, sends '0' to turn off all LEDs.
"""

import os
import sys
import time
import threading

import rclpy
from rclpy.node import Node
from std_msgs.msg import UInt8

try:
    import serial  # pyserial
except ImportError:
    serial = None


# Devices that auto-detect MUST NEVER touch — these are critical for the robot.
# /dev/myserial = Yahboom chassis Ackman driver (sending bytes here can crash motors)
# /dev/rplidar  = Slamtec C1 LiDAR (sending bytes here will crash the scanner)
RESERVED_SYMLINKS = ('/dev/myserial', '/dev/rplidar')

# Preferred symlink for the Arduino Nano. Provided by /etc/udev/rules.d/serial.rules
# (matches CH340 at USB devpath 2.4, the Arduino sub-tree). If present, we use it
# directly instead of scanning /dev/ttyUSB*.
PREFERRED_SYMLINK = '/dev/arduino_nano'


# UInt8 constants matching the Arduino protocol
CMD_OFF    = 0
CMD_LEFT   = 1
CMD_RIGHT  = 2
CMD_HAZARD = 3

CMD_TO_BYTE = {
    CMD_OFF:    b'0',
    CMD_LEFT:   b'L',
    CMD_RIGHT:  b'R',
    CMD_HAZARD: b'H',
}

CMD_TO_NAME = {
    CMD_OFF:    'OFF',
    CMD_LEFT:   'LEFT',
    CMD_RIGHT:  'RIGHT',
    CMD_HAZARD: 'HAZARD',
}


class DireccionalesNode(Node):
    def __init__(self):
        super().__init__('direccionales')

        # Params
        self.declare_parameter('port', '')           # empty = auto-detect
        self.declare_parameter('baud', 115200)
        self.declare_parameter('reconnect_interval', 5.0)

        self.requested_port = self.get_parameter('port').get_parameter_value().string_value
        self.baud = self.get_parameter('baud').get_parameter_value().integer_value
        self.reconnect_interval = self.get_parameter('reconnect_interval').get_parameter_value().double_value

        self.ser = None
        self.ser_lock = threading.Lock()
        self.last_cmd = None
        self.shutdown_flag = False

        if serial is None:
            self.get_logger().error(
                "pyserial not available — install with 'pip3 install pyserial'. "
                "Direccionales DISABLED.")
        else:
            self._try_open()

        # Reconnect thread (handles unplug/replug)
        self.reconnect_thread = threading.Thread(target=self._reconnect_loop, daemon=True)
        self.reconnect_thread.start()

        # Subscriber
        self.sub = self.create_subscription(
            UInt8, '/direccionales/cmd', self._cmd_cb, 10)

        self.get_logger().info(
            f"Direccionales bridge ready (port='{self.requested_port or 'auto'}' baud={self.baud})")

    # ------------------------------------------------------------
    # Serial open / reconnect
    # ------------------------------------------------------------
    def _candidate_ports(self):
        if self.requested_port:
            return [self.requested_port]

        # Resolve reserved symlinks (rplidar, chassis driver) to their real paths
        # so we never accidentally write garbage to the LiDAR or motor controller.
        reserved_real = set()
        for sym in RESERVED_SYMLINKS:
            try:
                reserved_real.add(os.path.realpath(sym))
            except OSError:
                pass

        candidates = []
        # Prefer the explicit Arduino symlink if it exists — avoids guessing
        # and prevents ever writing to the chassis MCU (which shares vendor/product
        # with the Arduino Nano and cannot be disambiguated by USB id alone).
        if os.path.exists(PREFERRED_SYMLINK):
            candidates.append(PREFERRED_SYMLINK)
        for i in range(4):
            candidates.append(f'/dev/ttyUSB{i}')
        for i in range(4):
            candidates.append(f'/dev/ttyACM{i}')

        safe = []
        for c in candidates:
            try:
                real = os.path.realpath(c)
            except OSError:
                real = c
            if real in reserved_real:
                self.get_logger().info(
                    f"Skipping {c} -> {real} (reserved for chassis/LiDAR)")
                continue
            safe.append(c)
        return safe

    def _try_open(self):
        if serial is None:
            return False
        for port in self._candidate_ports():
            try:
                ser = serial.Serial(port, self.baud, timeout=0.5, write_timeout=0.5)
                # Arduino resets on serial open — give bootloader time
                time.sleep(2.0)
                with self.ser_lock:
                    self.ser = ser
                self.get_logger().info(f"Arduino connected on {port}")
                # Force initial OFF in case the Arduino kept a previous state
                self._write_byte(b'0')
                self.last_cmd = CMD_OFF
                return True
            except (OSError, serial.SerialException):
                continue
        return False

    def _reconnect_loop(self):
        while not self.shutdown_flag:
            time.sleep(self.reconnect_interval)
            with self.ser_lock:
                connected = self.ser is not None
            if not connected and not self.shutdown_flag:
                self.get_logger().warn(
                    "Arduino not connected — retrying serial port discovery")
                self._try_open()

    # ------------------------------------------------------------
    # Subscriber callback
    # ------------------------------------------------------------
    def _cmd_cb(self, msg: UInt8):
        cmd = msg.data
        if cmd not in CMD_TO_BYTE:
            self.get_logger().warn(f"Unknown direccional cmd: {cmd}")
            return
        # Only send on change — Arduino state is persistent
        if cmd == self.last_cmd:
            return
        if self._write_byte(CMD_TO_BYTE[cmd]):
            self.get_logger().info(f"Direccional -> {CMD_TO_NAME[cmd]}")
            self.last_cmd = cmd

    # ------------------------------------------------------------
    # Serial write (handles disconnect mid-run)
    # ------------------------------------------------------------
    def _write_byte(self, b: bytes) -> bool:
        with self.ser_lock:
            if self.ser is None:
                return False
            try:
                self.ser.write(b)
                self.ser.flush()
                return True
            except (OSError, serial.SerialException) as e:
                self.get_logger().error(f"Serial write failed: {e} — closing port")
                try:
                    self.ser.close()
                except Exception:
                    pass
                self.ser = None
                self.last_cmd = None
                return False

    # ------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------
    def shutdown(self):
        self.shutdown_flag = True
        # Best-effort: turn off LEDs
        self._write_byte(b'0')
        with self.ser_lock:
            if self.ser is not None:
                try:
                    self.ser.close()
                except Exception:
                    pass
                self.ser = None


def main():
    rclpy.init()
    node = DireccionalesNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
