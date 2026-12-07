#!/usr/bin/env python3
"""
actuator_model.py — Modelo de actuadores del APEX entre el controlador y Gazebo.

  /cmd_vel_ctrl (Twist del controlador) ──► retardo ► servo ► motor ──► /cmd_vel (Gazebo)

El plugin AckermannSteering de Gazebo sigue el comando casi idealmente. El robot real
no: hay un retardo total del lazo de 67–100 ms (percepción + enlace serial, medido),
el servo tiene sesgo y respuesta asimétrica y el motor tarda en acelerar. Este nodo
agrega esos efectos para que la planta simulada se parezca más a la real y para que
la identificación NARX tenga una dinámica que aprender.

  δ* = atan(L·ω/v)·(1 ± asym) + bias,  |δ*| ≤ δmax
  δ̇ = sat((δ* − δ)/τδ, ±δ̇max),  v̇ = (v* − v)/τv,  ω_out = v·tan(δ)/L

Solo el retardo viene de una medición. bias, asym, τδ, δ̇max y τv son valores
nominales supuestos, que hay que identificar con datos del robot real (ver el README).
"""
import collections
import math

import rclpy
from geometry_msgs.msg import Twist
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node


def _cast(v, default):
    if isinstance(default, bool):
        return v if isinstance(v, bool) else str(v).lower() == 'true'
    return type(default)(v)


class ActuatorModel(Node):
    def __init__(self):
        super().__init__('actuator_model')
        P = {'latency': 0.08, 'tau_v': 0.15, 'tau_delta': 0.06, 'delta_rate': 5.0,
             'delta_bias': 0.02, 'asym': 0.08, 'max_steer': 0.55, 'wheelbase': 0.20,
             'rate': 100.0, 'in_topic': '/cmd_vel_ctrl', 'out_topic': '/cmd_vel',
             'cmd_timeout': 0.5}
        dyn = ParameterDescriptor(dynamic_typing=True)
        for k, v in P.items():
            self.declare_parameter(k, v, dyn)
        self.p = {k: _cast(self.get_parameter(k).value, P[k]) for k in P}
        self.queue = collections.deque()
        self.target = (0.0, 0.0)
        self.v = 0.0
        self.delta = 0.0
        self.delta_tgt = 0.0
        self.last_cmd_t = None
        self.last_t = None
        self.pub = self.create_publisher(Twist, self.p['out_topic'], 10)
        self.create_subscription(Twist, self.p['in_topic'], self.on_cmd, 10)
        self.create_timer(1.0 / self.p['rate'], self.step)
        self.get_logger().info(
            'actuador: retardo %.0f ms, τv %.2f s, τδ %.2f s, sesgo %.3f rad, asimetría %.2f'
            % (1e3 * self.p['latency'], self.p['tau_v'], self.p['tau_delta'],
               self.p['delta_bias'], self.p['asym']))

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_cmd(self, m):
        t = self.now()
        self.queue.append((t, m.linear.x, m.angular.z))
        self.last_cmd_t = t

    def step(self):
        t = self.now()
        if self.last_t is None or t <= self.last_t:
            self.last_t = t
            return
        dt = min(t - self.last_t, 0.05)
        self.last_t = t
        p = self.p
        while self.queue and self.queue[0][0] <= t - p['latency']:
            _, v, w = self.queue.popleft()
            self.target = (v, w)
        if self.last_cmd_t is not None and t - self.last_cmd_t > p['cmd_timeout'] + p['latency']:
            self.target = (0.0, 0.0)
        v_t, w_t = self.target
        L = p['wheelbase']
        if abs(v_t) > 0.02:
            d = math.atan(L * w_t / v_t)
            d *= (1 + p['asym']) if d > 0 else (1 - p['asym'])
            self.delta_tgt = max(-p['max_steer'], min(p['max_steer'], d + p['delta_bias']))
        rate = (self.delta_tgt - self.delta) / max(p['tau_delta'], 1e-3)
        rate = max(-p['delta_rate'], min(p['delta_rate'], rate))
        self.delta += rate * dt
        self.v += (v_t - self.v) * min(1.0, dt / max(p['tau_v'], 1e-3))
        out = Twist()
        out.linear.x = self.v
        out.angular.z = self.v * math.tan(self.delta) / L
        self.pub.publish(out)


def main():
    rclpy.init()
    n = ActuatorModel()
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
