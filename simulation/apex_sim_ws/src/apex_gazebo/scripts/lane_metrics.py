#!/usr/bin/env python3
"""
lane_metrics.py — Métricas de seguimiento de carril con ground truth de Gazebo.

Compara la pose real del robot (/ground_truth/odom, OdometryPublisher de Gazebo)
con la geometría exacta de la pista (config/track.json) y calcula, por vuelta y
en total:
  * error lateral e_y respecto al centro del carril asignado (RMS, máx, P95)
  * error de orientación e_psi respecto a la tangente de la pista
  * salidas de carril según el Reglamento TMR: parcial si alguna rueda pisa
    fuera (|e_y| > W_carril/2 - W_auto/2) y total si el auto sale completo
    (|e_y| > W_carril/2 + W_auto/2)
  * tiempo por vuelta, velocidad media y suavidad de la dirección
    (delta = atan(L*w/v) a partir de /cmd_vel)
También registra la referencia que publica el detector de carril
(/lane_detection/control_ref) para comparar percepción vs. verdad.

Salidas (en output_dir): samples.csv, laps.csv, summary.json.
Con laps > 0 termina solo al completar esas vueltas (útil para lotes).
"""

import csv
import json
import math
import os
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist, Vector3
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Float32, UInt8


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class LaneMetrics(Node):
    def __init__(self):
        super().__init__('lane_metrics')
        self.declare_parameter('track_json', '')
        self.declare_parameter('direction', 'ccw')        # ccw = sentido D de track.json
        self.declare_parameter('lane', 'right')           # carril respecto al sentido de avance
        self.declare_parameter('output_dir', '/tmp/apex_metrics')
        self.declare_parameter('laps', 0)                 # 0 = sin límite
        self.declare_parameter('robot_width', 0.204)
        self.declare_parameter('wheelbase', 0.200)
        self.declare_parameter('label', 'run')
        self.declare_parameter('stop_on_total_exit', False)  # terminar en la primera salida total

        with open(self.get_parameter('track_json').value) as f:
            tr = json.load(f)
        cl = tr['centerline']
        self.cx = np.array(cl['x']); self.cy = np.array(cl['y'])
        self.cyaw = np.array(cl['yaw']); self.ck = np.array(cl['kappa'])
        self.cs = np.array(cl['s'])
        self.N = len(self.cx)
        self.L = float(tr['length_m'])
        self.lane_w = float(tr['lane_width_m'])
        self.dir = 1 if self.get_parameter('direction').value == 'ccw' else -1
        lane = self.get_parameter('lane').value
        # offset positivo = izquierda del sentido D
        self.d_ref = (-1 if lane == 'right' else 1) * self.dir * self.lane_w / 2
        self.W = float(self.get_parameter('robot_width').value)
        self.wb = float(self.get_parameter('wheelbase').value)
        self.partial_th = self.lane_w / 2 - self.W / 2
        self.total_th = self.lane_w / 2 + self.W / 2
        self.target_laps = int(self.get_parameter('laps').value)

        self.out = self.get_parameter('output_dir').value
        os.makedirs(self.out, exist_ok=True)
        self.f_samples = open(os.path.join(self.out, 'samples.csv'), 'w', newline='')
        self.w_samples = csv.writer(self.f_samples)
        self.w_samples.writerow(['t', 'x', 'y', 'yaw', 's', 'progress', 'e_y', 'e_psi',
                                 'kappa_ref', 'v', 'cmd_v', 'cmd_w', 'delta_cmd',
                                 'lane_state', 'cte_perc', 'head_perc', 'curv_perc'])

        self.idx = None
        self.progress = 0.0
        self.t0 = None
        self.cmd = (0.0, 0.0)
        self.lane_state = -1
        self.ref = (math.nan, math.nan, math.nan)
        self.lap_rows = []
        self.lap_start_t = None
        self.lap_buf = self._new_buf()
        self.all_buf = self._new_buf()
        self.out_state = 0          # 0 dentro, 1 parcial, 2 total
        self.done = False
        self.fail = None

        self.pub_ey = self.create_publisher(Float32, '/lane_metrics/lateral_error', 10)
        self.pub_epsi = self.create_publisher(Float32, '/lane_metrics/heading_error', 10)
        self.create_subscription(Odometry, '/ground_truth/odom', self.on_odom, 50)
        self.create_subscription(Twist, '/cmd_vel', self.on_cmd, 20)
        self.create_subscription(UInt8, '/lane_detection/lane_state', self.on_state, 10)
        self.create_subscription(Vector3, '/lane_detection/control_ref', self.on_ref, 10)
        self.get_logger().info(
            f'pista {self.L:.2f} m | sentido {"CCW" if self.dir > 0 else "CW"} | carril '
            f'{lane} (d_ref={self.d_ref:+.2f} m) | umbral parcial {self.partial_th:.3f} m, '
            f'total {self.total_th:.3f} m | salida -> {self.out}')

    @staticmethod
    def _new_buf():
        return {'ey': [], 'epsi': [], 'v': [], 'delta': [], 't': [],
                'partial': 0, 'total': 0, 't_out': 0.0}

    # ------------------------------------------------------------------ callbacks
    def on_cmd(self, m):
        self.cmd = (m.linear.x, m.angular.z)

    def on_state(self, m):
        self.lane_state = int(m.data)

    def on_ref(self, m):
        self.ref = (m.x, m.y, m.z)

    def nearest(self, x, y):
        if self.idx is None:
            cand = np.arange(self.N)
        else:                                   # ventana local: evita saltar de tramo en el cruce
            cand = (self.idx + np.arange(-150, 151)) % self.N
        d2 = (self.cx[cand] - x) ** 2 + (self.cy[cand] - y) ** 2
        return int(cand[int(np.argmin(d2))])

    def on_odom(self, m):
        if self.done:
            return
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        p = m.pose.pose.position; q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        v = math.hypot(m.twist.twist.linear.x, m.twist.twist.linear.y)

        i = self.nearest(p.x, p.y)
        if self.idx is not None:
            ds = self.cs[i] - self.cs[self.idx]
            if ds > self.L / 2: ds -= self.L
            if ds < -self.L / 2: ds += self.L
            self.progress += self.dir * ds
        self.idx = i
        if self.t0 is None:
            self.t0 = t; self.lap_start_t = t

        nx, ny = -math.sin(self.cyaw[i]), math.cos(self.cyaw[i])
        d = (p.x - self.cx[i]) * nx + (p.y - self.cy[i]) * ny
        e_y = (d - self.d_ref) * self.dir          # positivo = a la izquierda del avance
        yaw_ref = self.cyaw[i] + (0.0 if self.dir > 0 else math.pi)
        e_psi = wrap(yaw - yaw_ref)
        cv, cw = self.cmd
        delta = math.atan2(self.wb * cw, cv) if abs(cv) > 1e-3 else 0.0
        if cv < 0: delta = -delta

        # salidas de carril (con histéresis de 1 cm)
        a = abs(e_y)
        state = 2 if a > self.total_th else (1 if a > self.partial_th else 0)
        if state > self.out_state:
            for b in (self.lap_buf, self.all_buf):
                if state == 2 and self.out_state < 2: b['total'] += 1
                if state >= 1 and self.out_state == 0: b['partial'] += 1
            self.out_state = state
            if state == 2 and self.fail is None:
                self.fail = {'time_s': t - self.t0, 'progress_m': float(self.progress), 's_m': float(self.cs[i])}
                self.get_logger().warn(f'SALIDA TOTAL a {self.progress:.2f} m de avance (s = {self.cs[i]:.2f} m)')
        elif state < self.out_state and a < (self.partial_th - 0.01 if self.out_state == 1
                                             else self.total_th - 0.01):
            self.out_state = state

        for b in (self.lap_buf, self.all_buf):
            if b['t']:
                dt = t - b['t'][-1]
                if self.out_state > 0: b['t_out'] += dt
            b['ey'].append(e_y); b['epsi'].append(e_psi); b['v'].append(v)
            b['delta'].append(delta); b['t'].append(t)

        self.w_samples.writerow([f'{t - self.t0:.3f}', f'{p.x:.4f}', f'{p.y:.4f}', f'{yaw:.4f}',
                                 f'{self.cs[i]:.3f}', f'{self.progress:.3f}', f'{e_y:.4f}',
                                 f'{e_psi:.4f}', f'{self.dir * self.ck[i]:.4f}', f'{v:.3f}',
                                 f'{cv:.3f}', f'{cw:.3f}', f'{delta:.4f}', self.lane_state,
                                 f'{self.ref[0]:.4f}', f'{self.ref[1]:.4f}', f'{self.ref[2]:.4f}'])
        self.pub_ey.publish(Float32(data=float(e_y)))
        self.pub_epsi.publish(Float32(data=float(e_psi)))
        if self.fail is not None and self.get_parameter('stop_on_total_exit').value:
            self.finish()
            return

        lap_n = len(self.lap_rows)
        if self.progress >= (lap_n + 1) * self.L:
            row = self.stats(self.lap_buf, t - self.lap_start_t)
            row['lap'] = lap_n + 1
            self.lap_rows.append(row)
            self.get_logger().info(
                f'VUELTA {lap_n + 1}: {row["time_s"]:.1f} s | e_y RMS {100 * row["ey_rms"]:.1f} cm, '
                f'máx {100 * row["ey_max"]:.1f} cm | e_psi RMS {math.degrees(row["epsi_rms"]):.1f}° | '
                f'salidas parcial/total {row["partial_exits"]}/{row["total_exits"]}')
            self.lap_buf = self._new_buf(); self.lap_start_t = t
            if self.target_laps and len(self.lap_rows) >= self.target_laps:
                self.finish()

    # ------------------------------------------------------------------ resumen
    def stats(self, b, duration):
        ey = np.array(b['ey']); ep = np.array(b['epsi']); dl = np.array(b['delta'])
        tt = np.array(b['t'])
        ddelta = np.diff(dl) / np.maximum(np.diff(tt), 1e-3) if len(dl) > 1 else np.zeros(1)
        return {
            'time_s': float(duration), 'samples': int(len(ey)),
            'ey_rms': float(np.sqrt(np.mean(ey ** 2))) if len(ey) else math.nan,
            'ey_mean': float(np.mean(ey)) if len(ey) else math.nan,
            'ey_max': float(np.max(np.abs(ey))) if len(ey) else math.nan,
            'ey_p95': float(np.percentile(np.abs(ey), 95)) if len(ey) else math.nan,
            'epsi_rms': float(np.sqrt(np.mean(ep ** 2))) if len(ep) else math.nan,
            'epsi_max': float(np.max(np.abs(ep))) if len(ep) else math.nan,
            'v_mean': float(np.mean(b['v'])) if b['v'] else math.nan,
            'delta_rate_rms': float(np.sqrt(np.mean(ddelta ** 2))),
            'partial_exits': int(b['partial']), 'total_exits': int(b['total']),
            'time_out_of_lane_s': float(b['t_out']),
        }

    def finish(self):
        if self.done:
            return
        self.done = True
        self.f_samples.flush(); self.f_samples.close()
        if self.lap_rows:
            with open(os.path.join(self.out, 'laps.csv'), 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(self.lap_rows[0].keys()))
                w.writeheader(); w.writerows(self.lap_rows)
        dur = (self.all_buf['t'][-1] - self.all_buf['t'][0]) if self.all_buf['t'] else 0.0
        summ = self.stats(self.all_buf, dur)
        summ.update({'label': self.get_parameter('label').value,
                     'laps_completed': len(self.lap_rows),
                     'distance_m': float(self.progress), 'track_length_m': self.L,
                     'direction': 'ccw' if self.dir > 0 else 'cw',
                     'lane': self.get_parameter('lane').value,
                     'thresholds_m': {'partial': self.partial_th, 'total': self.total_th},
                     'failed': self.fail is not None, 'failure': self.fail,
                     'wall_time': time.strftime('%Y-%m-%d %H:%M:%S')})
        with open(os.path.join(self.out, 'summary.json'), 'w') as f:
            json.dump(summ, f, indent=2)
        self.get_logger().info(f'RESUMEN -> {self.out}/summary.json: '
                               f'{json.dumps({k: summ[k] for k in ("laps_completed", "ey_rms", "ey_max", "partial_exits", "total_exits")})}')


def main():
    rclpy.init()
    node = LaneMetrics()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        node.finish()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
