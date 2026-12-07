#!/usr/bin/env python3
"""
neural_pilot.py — Control neuronal basado en visión en Gazebo (lazo cerrado).

  cámara → preprocesamiento del robot → CNN de trayectoria → controlador → /cmd_vel_ctrl

controller:   pp  (Pure Pursuit sobre la trayectoria)  |  bc (política de imitación)  |
              ppo (política de aprendizaje por refuerzo)
traj_source:  cnn (trayectoria estimada por la CNN)  |  gt (trayectoria verdadera, oráculo)

La observación de la política y el Pure Pursuit son los mismos que en el entrenamiento
(rl/obs.py). v y ψ̇ vienen de la odometría de ruedas y del giroscopio.
"""
import math
import os
import sys
import time

import numpy as np
import rclpy
import torch
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, Imu
from std_msgs.msg import Float32

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
for p in (ROOT, os.path.join(ROOT, 'rl'), os.path.join(ROOT, 'trajectory_cnn')):
    sys.path.insert(0, p)
from apex_nn import camera as C  # noqa: E402
from apex_nn import geometry as G  # noqa: E402
import obs as O  # noqa: E402
from policy import load_policy  # noqa: E402
from model import TrajectoryCNN  # noqa: E402

import cv2  # noqa: E402


def _cast(v, default):
    if isinstance(default, bool):
        return v if isinstance(v, bool) else str(v).lower() == 'true'
    return type(default)(v)


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class NeuralPilot(Node):
    def __init__(self):
        super().__init__('neural_pilot')
        P = {'controller': 'ppo', 'traj_source': 'cnn', 'cnn_weights': '', 'policy_weights': '',
             'v_max': 0.25, 'rate': 20.0, 'motion_comp': True, 'direction': 'ccw', 'lane': 'right',
             'out_topic': '/cmd_vel_ctrl', 'device': 'cuda',
             'image_topic': '/ascamera_hp60c/camera_publisher/rgb0/image'}
        dyn = ParameterDescriptor(dynamic_typing=True)
        for k, v in P.items():
            self.declare_parameter(k, v, dyn)
        self.p = {k: _cast(self.get_parameter(k).value, P[k]) for k in P}
        self.dev = self.p['device'] if torch.cuda.is_available() else 'cpu'
        self.s_traj = torch.tensor(G.S_TRAJ, dtype=torch.float32, device=self.dev)
        self.v_max = torch.tensor([self.p['v_max']], device=self.dev)
        if self.p['traj_source'] == 'cnn':
            ck = torch.load(self.p['cnn_weights'], map_location=self.dev, weights_only=False)
            self.cnn = TrajectoryCNN(ck['s_traj'], pretrained=False).to(self.dev)
            self.cnn.load_state_dict(ck['model'])
            self.cnn.eval()
            self.create_subscription(Image, self.p['image_topic'], self.on_image, qos_profile_sensor_data)
        else:
            self.lane = G.Lane(G.load_track(), self.p['direction'], self.p['lane'])
            self.lane_idx = None
            self.create_subscription(Odometry, '/ground_truth/odom', self.on_gt, 20)
        self.pi = None
        if self.p['controller'] in ('bc', 'ppo'):
            self.pi = load_policy(self.p['policy_weights'], self.dev)
        self.traj = None
        self.traj_t = None
        # compensación de movimiento: pose integrada con odometría + giróscopo (x, y, ψ) y la
        # pose en el instante de la última imagen; la trayectoria de la CNN se lleva al marco
        # actual del vehículo en cada paso de control
        self.dr = np.zeros(3)
        self.dr_img = np.zeros(3)
        self.dr_t = None
        self.y_meas = torch.zeros(1, 2, device=self.dev)
        self.prev_a = torch.zeros(1, 2, device=self.dev)
        self.infer_ms = []
        self.pub = self.create_publisher(Twist, self.p['out_topic'], 10)
        self.path_pub = self.create_publisher(Path, '/neural_pilot/trajectory', 5)
        self.sig_pub = self.create_publisher(Float32, '/neural_pilot/sigma', 5)
        self.create_subscription(Odometry, '/odom', self.on_odom, 20)
        self.create_subscription(Imu, '/imu/data_raw', self.on_imu, qos_profile_sensor_data)
        self.create_timer(1.0 / self.p['rate'], self.step)
        self.create_timer(10.0, self.report)
        self.get_logger().info('neural_pilot: controlador %s, trayectoria %s, v_max %.2f m/s, %s' % (
            self.p['controller'], self.p['traj_source'], self.p['v_max'], self.dev))

    # ---------------------------------------------------------------- entradas
    def on_odom(self, m):
        self.y_meas[0, 0] = m.twist.twist.linear.x

    def on_imu(self, m):
        self.y_meas[0, 1] = m.angular_velocity.z

    @torch.no_grad()
    def on_image(self, m):
        a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)
        bgr = cv2.cvtColor(a, cv2.COLOR_RGB2BGR) if m.encoding == 'rgb8' else a
        t0 = time.perf_counter()
        x = torch.as_tensor(C.net_input(bgr), device=self.dev).float().div(255)[None, None]
        pts, ls = self.cnn(x)
        self.traj = pts
        self.dr_img = self.dr.copy()
        if self.dev == 'cuda':
            torch.cuda.synchronize()
        self.infer_ms.append(1e3 * (time.perf_counter() - t0))
        self.publish_path(pts[0].cpu().numpy(), m.header)
        self.sig_pub.publish(Float32(data=float(ls.exp().mean())))

    def on_gt(self, m):
        p = m.pose.pose
        x, y, yaw = p.position.x, p.position.y, yaw_of(p.orientation)
        self.lane_idx = self.lane.nearest(x, y, yaw, hint=self.lane_idx)
        tr = self.lane.trajectory(self.lane_idx, x, y, yaw)
        self.traj = torch.tensor(tr, dtype=torch.float32, device=self.dev)[None]

    def publish_path(self, pts, header):
        path = Path()
        path.header.stamp = header.stamp
        path.header.frame_id = 'base_footprint'
        for px, py in pts:
            ps = PoseStamped()
            ps.header = path.header
            ps.pose.position.x, ps.pose.position.y = float(px), float(py)
            path.poses.append(ps)
        self.path_pub.publish(path)

    # ---------------------------------------------------------------- control
    def dead_reckon(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.dr_t is not None and 0 < now - self.dr_t < 0.5:
            dt = now - self.dr_t
            v, w = float(self.y_meas[0, 0]), float(self.y_meas[0, 1])
            psi = self.dr[2] + 0.5 * w * dt
            self.dr += (v * math.cos(psi) * dt, v * math.sin(psi) * dt, w * dt)
        self.dr_t = now

    def current_traj(self):
        """Trayectoria de la última imagen expresada en el marco actual del vehículo."""
        if not (self.p['motion_comp'] and self.p['traj_source'] == 'cnn'):
            return self.traj
        dx, dy = self.dr[0] - self.dr_img[0], self.dr[1] - self.dr_img[1]
        c0, s0 = math.cos(self.dr_img[2]), math.sin(self.dr_img[2])
        tx, ty = c0 * dx + s0 * dy, -s0 * dx + c0 * dy        # desplazamiento en el marco de la imagen
        dpsi = self.dr[2] - self.dr_img[2]
        c, s = math.cos(dpsi), math.sin(dpsi)
        px, py = self.traj[..., 0] - tx, self.traj[..., 1] - ty
        return torch.stack([c * px + s * py, -s * px + c * py], -1)

    @torch.no_grad()
    def step(self):
        out = Twist()
        self.dead_reckon()
        if self.traj is None:
            self.pub.publish(out)
            return
        traj = self.current_traj()
        if self.p['controller'] == 'pp':
            a = O.pure_pursuit(traj, self.y_meas[:, 0], self.v_max)
        else:
            obs = O.make_obs(traj, self.y_meas, self.prev_a, self.v_max, self.s_traj)
            a = self.pi.mean(obs)
        self.prev_a = a.clamp(-1, 1)
        v, d = O.action_to_cmd(a, self.v_max)
        v, d = float(v[0]), float(d[0])
        out.linear.x = v
        out.angular.z = v * math.tan(d) / O.WB
        self.pub.publish(out)

    def report(self):
        if self.infer_ms:
            ms = np.array(self.infer_ms)
            self.get_logger().info('CNN: %.2f ms por imagen (p95 %.2f), %d imágenes' % (
                ms.mean(), np.percentile(ms, 95), len(ms)))
            self.infer_ms = []


def main():
    rclpy.init()
    n = NeuralPilot()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
