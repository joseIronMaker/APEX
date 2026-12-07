#!/usr/bin/env python3
"""
gt_driver.py — Conductor con información privilegiada (pose real de Gazebo) para generar datos.

mode=expert : Pure Pursuit sobre el centro del carril con perturbaciones, para cubrir
              estados que un buen conductor no visita:
              * desplazamiento lateral objetivo aleatorio (proceso Ornstein–Uhlenbeck),
              * pulsos de guiñada que producen errores de orientación de hasta ~20°,
              * velocidad aleatoria por tramos en [v_min, v_max].
mode=excite : comandos aleatorios por tramos (escalones de v y δ, y barridos senoidales)
              para identificar la dinámica (NARX), con una geocerca que lo regresa al
              centro del mundo.

Publica en /cmd_vel_ctrl (lo consume actuator_model.py). Termina tras `duration` s de
tiempo simulado, y con él la simulación.
"""
import math
import os
import random
import sys

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node


def _cast(v, default):
    if isinstance(default, bool):
        return v if isinstance(v, bool) else str(v).lower() == 'true'
    return type(default)(v)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from apex_nn import geometry as G  # noqa: E402

WB = 0.20
MAX_STEER = 0.50


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class GTDriver(Node):
    def __init__(self):
        super().__init__('gt_driver')
        P = {'mode': 'expert', 'direction': 'ccw', 'lane': 'right', 'seed': 0,
             'v_min': 0.15, 'v_max': 0.45, 'offset_std': 0.04, 'offset_tau': 3.0,
             'perturb_rate': 0.15, 'duration': 600.0, 'rate': 20.0,
             'out_topic': '/cmd_vel_ctrl', 'track_json': G.DEFAULT_TRACK}
        dyn = ParameterDescriptor(dynamic_typing=True)
        for k, v in P.items():
            self.declare_parameter(k, v, dyn)
        self.p = {k: _cast(self.get_parameter(k).value, P[k]) for k in P}
        self.rng = random.Random(int(self.p['seed']))
        self.lane = G.Lane(G.load_track(self.p['track_json']), self.p['direction'], self.p['lane'])
        self.pose = None
        self.idx = None
        self.t0 = None
        self.t_prev = None
        self.d_off = 0.0
        self.v_set = self.rng.uniform(self.p['v_min'], self.p['v_max'])
        self.t_vchange = 0.0
        self.pert = (0.0, 0.0)            # (fin, Δω)
        self.ex = {'v': 0.2, 'd': 0.0, 't_v': 0.0, 't_d': 0.0, 'chirp': None}
        self.done = False
        self.pub = self.create_publisher(Twist, self.p['out_topic'], 10)
        self.create_subscription(Odometry, '/ground_truth/odom', self.on_odom, 20)
        self.create_timer(1.0 / self.p['rate'], self.step)
        self.get_logger().info('gt_driver %s %s/%s seed=%d dur=%.0fs' % (
            self.p['mode'], self.p['direction'], self.p['lane'], self.p['seed'], self.p['duration']))

    def on_odom(self, m):
        p = m.pose.pose
        self.pose = (p.position.x, p.position.y, yaw_of(p.orientation))

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def publish(self, v, w):
        t = Twist()
        t.linear.x, t.angular.z = float(v), float(w)
        self.pub.publish(t)

    def step(self):
        if self.done or self.pose is None:
            return
        t = self.now()
        if self.t0 is None:
            self.t0 = self.t_prev = t
            return
        dt = max(t - self.t_prev, 1e-3)
        self.t_prev = t
        if t - self.t0 > self.p['duration']:
            self.publish(0.0, 0.0)
            self.done = True
            self.get_logger().info('duración cumplida, terminando')
            raise SystemExit
        v, w = self.expert(t, dt) if self.p['mode'] == 'expert' else self.excite(t, dt)
        self.publish(v, w)

    # ---------------------------------------------------------------- experto
    def expert(self, t, dt):
        x, y, yaw = self.pose
        L, p, rng = self.lane, self.p, self.rng
        self.idx = L.nearest(x, y, yaw, hint=self.idx)
        e_y, e_psi, along = L.errors(self.idx, x, y, yaw)
        # objetivo lateral (OU) y velocidad por tramos
        sig = p['offset_std'] * math.sqrt(2 * dt / p['offset_tau'])
        self.d_off += -self.d_off * dt / p['offset_tau'] + sig * rng.gauss(0, 1)
        self.d_off = max(-0.10, min(0.10, self.d_off))
        if t > self.t_vchange:
            self.v_set = rng.uniform(p['v_min'], p['v_max'])
            self.t_vchange = t + rng.uniform(5, 15)
        v = self.v_set
        # Pure Pursuit hacia el centro del carril desplazado d_off
        Ld = max(0.35, min(0.8, 0.3 + 1.0 * v))
        s0 = self.idx * L.ds + along
        tx, ty = L.point_at(s0 + Ld)
        j = int(((s0 + Ld) % L.length) / L.ds) % L.n
        tx, ty = tx - self.d_off * math.sin(L.yaw[j]), ty + self.d_off * math.cos(L.yaw[j])
        c, s = math.cos(yaw), math.sin(yaw)
        xv, yv = c * (tx - x) + s * (ty - y), -s * (tx - x) + c * (ty - y)
        kappa = 2 * yv / max(xv * xv + yv * yv, 1e-6)
        delta = max(-MAX_STEER, min(MAX_STEER, math.atan(kappa * WB)))
        w = v * math.tan(delta) / WB
        # perturbaciones de guiñada
        if t < self.pert[0] and abs(e_y) < 0.10:
            w += self.pert[1]
        elif t >= self.pert[0] and rng.random() < p['perturb_rate'] * dt:
            self.pert = (t + rng.uniform(0.3, 0.7), rng.choice([-1, 1]) * rng.uniform(0.3, 0.9))
        return v, w

    # ---------------------------------------------------------------- excitación
    def excite(self, t, dt):
        x, y, yaw = self.pose
        ex, rng = self.ex, self.rng
        if t > ex['t_v']:
            ex['v'] = rng.choice([0.0, rng.uniform(0.05, 0.5), rng.uniform(0.2, 0.5)])
            ex['t_v'] = t + rng.uniform(0.8, 4.0)
        if t > ex['t_d']:
            if rng.random() < 0.25:
                ex['chirp'] = (t, rng.uniform(0.2, 2.0), rng.uniform(0.15, 0.5))
                ex['t_d'] = t + rng.uniform(3, 6)
            else:
                ex['chirp'] = None
                ex['d'] = rng.uniform(-MAX_STEER, MAX_STEER)
                ex['t_d'] = t + rng.uniform(0.3, 2.5)
        d = ex['d']
        if ex['chirp'] is not None:
            t0, f, a = ex['chirp']
            d = a * math.sin(2 * math.pi * f * (t - t0))
        r = math.hypot(x, y)
        if r > 10.0:   # geocerca: girar hacia el origen
            err = math.atan2(-y, -x) - yaw
            err = math.atan2(math.sin(err), math.cos(err))
            d = max(-MAX_STEER, min(MAX_STEER, 1.5 * err))
            ex['v'] = max(ex['v'], 0.2)
        v = ex['v']
        return v, v * math.tan(d) / WB


def main():
    rclpy.init()
    n = GTDriver()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        n.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
