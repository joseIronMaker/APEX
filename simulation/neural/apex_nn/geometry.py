"""
geometry.py — Pista TMR 2026 en forma de carriles (polilíneas) y etiquetas de trayectoria.

Convenciones
  * Marco del mundo: el de track.json (x, y en m; yaw en rad).
  * Marco del vehículo: base_footprint (centro del eje trasero), x adelante, y izquierda.
  * direction: 'ccw' (sentido en que está muestreado track.json) o 'cw'.
  * lane: 'right' / 'left' respecto al sentido de avance.
  * Error lateral e_y > 0: el vehículo está a la izquierda del centro de su carril.

La trayectoria local de referencia (la etiqueta de la CNN) son N puntos del centro
del carril propio a distancias de arco fijas S_TRAJ por delante de la proyección
del eje trasero, expresados en el marco del vehículo.
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TRACK = os.path.normpath(os.path.join(
    HERE, '..', '..', 'apex_sim_ws', 'src', 'apex_gazebo', 'config', 'track.json'))

LANE_W = 0.40
ROBOT_W = 0.204
PARTIAL_EXIT = LANE_W / 2 - ROBOT_W / 2        # 0.098 m: una rueda pisa la línea
TOTAL_EXIT = LANE_W / 2 + ROBOT_W / 2          # 0.302 m: el robot sale del carril
S_TRAJ = np.round(np.arange(0.2, 1.11, 0.1), 3)  # 10 puntos: 0.2 … 1.1 m
N_TRAJ = len(S_TRAJ)
CONFIGS = [('ccw', 'right'), ('ccw', 'left'), ('cw', 'right'), ('cw', 'left')]


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def load_track(path=DEFAULT_TRACK):
    with open(path) as f:
        return json.load(f)


class Lane:
    """Centro de un carril como polilínea cerrada, remuestreada a ds en su propio arco."""

    def __init__(self, track, direction='ccw', lane='right', ds=0.01):
        cl = track['centerline']
        x, y, yaw = (np.asarray(cl[k], float) for k in ('x', 'y', 'yaw'))
        dirn = 1.0 if direction == 'ccw' else -1.0
        d = (-1.0 if lane == 'right' else 1.0) * dirn * track.get('lane_width_m', LANE_W) / 2
        px, py = x - d * np.sin(yaw), y + d * np.cos(yaw)
        if direction == 'cw':
            px, py = px[::-1], py[::-1]
        # cerrar y remuestrear uniformemente por longitud de arco
        if math.hypot(px[0] - px[-1], py[0] - py[-1]) > 1e-6:
            px, py = np.append(px, px[0]), np.append(py, py[0])
        seg = np.hypot(np.diff(px), np.diff(py))
        s = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(s[-1])
        n = int(round(self.length / ds))
        self.ds = self.length / n
        su = np.arange(n) * self.ds
        self.x = np.interp(su, s, px)
        self.y = np.interp(su, s, py)
        dx = np.gradient(np.concatenate([self.x[-2:], self.x, self.x[:2]]))[2:-2]
        dy = np.gradient(np.concatenate([self.y[-2:], self.y, self.y[:2]]))[2:-2]
        self.yaw = np.arctan2(dy, dx)
        dyaw = wrap(np.roll(self.yaw, -1) - np.roll(self.yaw, 1))
        self.kappa = dyaw / (2 * self.ds)
        self.n = n
        self.direction, self.lane = direction, lane

    # ------------------------------------------------------------------ búsqueda
    def nearest(self, x, y, yaw=None, hint=None, window=150):
        """Índice del punto más cercano. Con hint busca solo en ±window muestras
        (evita saltar a la otra rama en el cruce). Sin hint exige rumbo compatible."""
        if hint is None:
            d2 = (self.x - x) ** 2 + (self.y - y) ** 2
            if yaw is not None:
                d2 = d2 + 10.0 * (np.abs(wrap(self.yaw - yaw)) > np.pi / 2)
            return int(np.argmin(d2))
        idx = (hint + np.arange(-window, window + 1)) % self.n
        d2 = (self.x[idx] - x) ** 2 + (self.y[idx] - y) ** 2
        return int(idx[np.argmin(d2)])

    def errors(self, i, x, y, yaw):
        """(e_y, e_psi, s_frac) respecto al centro del carril en el índice i."""
        c, s = math.cos(self.yaw[i]), math.sin(self.yaw[i])
        dx, dy = x - self.x[i], y - self.y[i]
        along = c * dx + s * dy
        e_y = -s * dx + c * dy
        return e_y, float(wrap(yaw - self.yaw[i])), along

    def point_at(self, s):
        """Interpolación lineal a arco s (escalar o arreglo, módulo longitud)."""
        s = np.mod(s, self.length)
        f = s / self.ds
        i0 = np.floor(f).astype(int) % self.n
        i1 = (i0 + 1) % self.n
        t = f - np.floor(f)
        return (self.x[i0] * (1 - t) + self.x[i1] * t,
                self.y[i0] * (1 - t) + self.y[i1] * t)

    def trajectory(self, i, x, y, yaw, s_ahead=S_TRAJ):
        """Puntos (N, 2) del centro del carril a s_ahead por delante de la proyección
        del vehículo, en el marco del vehículo."""
        _, _, along = self.errors(i, x, y, yaw)
        s0 = i * self.ds + along
        px, py = self.point_at(s0 + np.asarray(s_ahead))
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = px - x, py - y
        return np.stack([c * dx + s * dy, -s * dx + c * dy], axis=-1)


def all_lanes(track=None):
    track = track or load_track()
    return {cfg: Lane(track, *cfg) for cfg in CONFIGS}
