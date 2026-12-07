#!/usr/bin/env python3
"""
recorder.py — Graba un recorrido simulado para entrenar la CNN y el NARX.

  out_dir/frames/NNNNNN.jpg   imagen 320×240 (la misma resolución que procesa el robot)
  out_dir/frames.csv          k, stamp (tiempo simulado de la imagen)
  out_dir/log.csv             50 Hz: pose y velocidades reales (ground truth), odometría
                              de ruedas, giroscopio, comando del controlador y comando
                              después del modelo de actuadores
  out_dir/meta.json           parámetros del recorrido

Las etiquetas (trayectoria, e_y, e_ψ) se calculan después, fuera de línea, interpolando la
pose real al instante de cada imagen (build_dataset.py).
"""
import csv
import json
import math
import os

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node


def _cast(v, default):
    if isinstance(default, bool):
        return v if isinstance(v, bool) else str(v).lower() == 'true'
    return type(default)(v)
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, Imu


def stamp(h):
    return h.stamp.sec + h.stamp.nanosec * 1e-9


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Recorder(Node):
    def __init__(self):
        super().__init__('recorder')
        P = {'out_dir': '/tmp/apex_rec', 'save_images': True, 'image_every': 1,
             'image_topic': '/ascamera_hp60c/camera_publisher/rgb0/image', 'meta': '{}'}
        dyn = ParameterDescriptor(dynamic_typing=True)
        for k, v in P.items():
            self.declare_parameter(k, v, dyn)
        self.p = {k: _cast(self.get_parameter(k).value, P[k]) for k in P}
        out = self.p['out_dir']
        os.makedirs(os.path.join(out, 'frames'), exist_ok=True)
        if self.p['meta'] != '{}':
            with open(os.path.join(out, 'meta.json'), 'w') as f:
                json.dump(json.loads(self.p['meta']), f, indent=2)
        self.fcsv = open(os.path.join(out, 'frames.csv'), 'w', newline='')
        self.fw = csv.writer(self.fcsv)
        self.fw.writerow(['k', 'stamp'])
        self.lcsv = open(os.path.join(out, 'log.csv'), 'w', newline='')
        self.lw = csv.writer(self.lcsv)
        self.lw.writerow(['t', 'x', 'y', 'yaw', 'gt_vx', 'gt_vy', 'gt_wz', 'odom_v', 'odom_w',
                          'imu_wz', 'cmd_v', 'cmd_w', 'act_v', 'act_w'])
        self.odom = (0.0, 0.0)
        self.imu_wz = 0.0
        self.cmd = (0.0, 0.0)
        self.act = (0.0, 0.0)
        self.k = 0
        self.n_img = 0
        self.create_subscription(Image, self.p['image_topic'], self.on_image, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/ground_truth/odom', self.on_gt, 50)
        self.create_subscription(Odometry, '/odom', self.on_odom, 20)
        self.create_subscription(Imu, '/imu/data_raw', self.on_imu, qos_profile_sensor_data)
        self.create_subscription(Twist, '/cmd_vel_ctrl', lambda m: setattr(self, 'cmd', (m.linear.x, m.angular.z)), 20)
        self.create_subscription(Twist, '/cmd_vel', lambda m: setattr(self, 'act', (m.linear.x, m.angular.z)), 50)
        self.create_timer(5.0, self.flush)

    def on_odom(self, m):
        self.odom = (m.twist.twist.linear.x, m.twist.twist.angular.z)

    def on_imu(self, m):
        self.imu_wz = m.angular_velocity.z

    def on_gt(self, m):
        p, tw = m.pose.pose, m.twist.twist
        self.lw.writerow(['%.4f' % stamp(m.header), '%.5f' % p.position.x, '%.5f' % p.position.y,
                          '%.5f' % yaw_of(p.orientation), '%.4f' % tw.linear.x, '%.4f' % tw.linear.y,
                          '%.4f' % tw.angular.z, '%.4f' % self.odom[0], '%.4f' % self.odom[1],
                          '%.4f' % self.imu_wz, '%.4f' % self.cmd[0], '%.4f' % self.cmd[1],
                          '%.4f' % self.act[0], '%.4f' % self.act[1]])

    def on_image(self, m):
        self.n_img += 1
        if not self.p['save_images'] or (self.n_img % int(self.p['image_every'])):
            return
        a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)
        bgr = cv2.cvtColor(a, cv2.COLOR_RGB2BGR) if m.encoding == 'rgb8' else a
        bgr = cv2.resize(bgr, (320, 240))
        cv2.imwrite(os.path.join(self.p['out_dir'], 'frames', '%06d.jpg' % self.k), bgr,
                    [cv2.IMWRITE_JPEG_QUALITY, 93])
        self.fw.writerow([self.k, '%.4f' % stamp(m.header)])
        self.k += 1

    def flush(self):
        self.fcsv.flush()
        self.lcsv.flush()

    def close(self):
        self.flush()
        self.fcsv.close()
        self.lcsv.close()


def main():
    rclpy.init()
    n = Recorder()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.close()
        n.get_logger().info('grabadas %d imágenes en %s' % (n.k, n.p['out_dir']))
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
