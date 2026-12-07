"""
narx.py — Identificación de la dinámica del vehículo con una red NARX (y referencias).

Planta: Gazebo + modelo de actuadores (retardo 80 ms, servo, motor), muestreada a 20 Hz.
  u(k) = (v_cmd, δ_cmd)  comando del controlador (velocidad y ángulo de dirección)
  y(k) = (v, ψ̇)          velocidad medida (odometría de ruedas) y velocidad de guiñada (IMU)

NARX (perceptrón multicapa con entradas retardadas):
  y(k) = y(k−1) + f( y(k−1…k−na), u(k−1…k−nb) )

Referencias: modelo cinemático ideal (v = v_cmd, ψ̇ = v·tanδ/L, sin dinámica) y ARX
lineal con los mismos regresores (mínimos cuadrados).
"""
import glob
import json
import os

import numpy as np
import torch
import torch.nn as nn

DT = 0.05
WB = 0.20
NA, NB = 3, 8


def load_run(run, dt=DT, t_skip=2.0):
    log = np.genfromtxt(os.path.join(run, 'log.csv'), delimiter=',', names=True)
    t = log['t']
    tk = np.arange(t[0] + t_skip, t[-1] - dt, dt)
    i = np.clip(np.searchsorted(t, tk, 'right') - 1, 0, len(t) - 1)     # retención (ZOH)
    v_cmd, w_cmd = log['cmd_v'][i], log['cmd_w'][i]
    delta = np.zeros_like(v_cmd)
    last = 0.0
    for k in range(len(tk)):
        if abs(v_cmd[k]) > 0.02:
            last = np.arctan(WB * w_cmd[k] / v_cmd[k])
        delta[k] = last
    u = np.stack([v_cmd, np.clip(delta, -0.55, 0.55)], -1)
    y = np.stack([np.interp(tk, t, log['odom_v']), np.interp(tk, t, log['imu_wz'])], -1)
    pose = np.stack([np.interp(tk, t, log['x']), np.interp(tk, t, log['y']),
                     np.interp(tk, t, np.unwrap(log['yaw']))], -1)
    meta = json.load(open(os.path.join(run, 'meta.json')))
    return dict(t=tk, u=u.astype(np.float32), y=y.astype(np.float32), pose=pose,
                name=os.path.basename(run), mode=meta.get('mode', 'expert'))


def load_split(root):
    runs = {os.path.basename(r): load_run(r) for r in sorted(glob.glob(os.path.join(root, '*')))
            if os.path.isfile(os.path.join(r, 'DONE'))}
    train, test = [], []
    for name, d in runs.items():
        if name.startswith('tr_') or name == 'ex_1':
            train.append(d)
        elif name.startswith('te_'):
            test.append(d)
        elif name == 'ex_2':                 # 70 % entrenamiento / 30 % prueba
            n = int(0.7 * len(d['t']))
            train.append({k: (v[:n] if isinstance(v, np.ndarray) else v) for k, v in d.items()})
            test.append({k: (v[n:] if isinstance(v, np.ndarray) else v) for k, v in d.items()})
    return train, test


def regressors(y, u, na=NA, nb=NB):
    """Filas k ≥ max(na, nb): [y(k−1)…y(k−na), u(k−1)…u(k−nb)] → objetivo y(k)."""
    k0 = max(na, nb)
    X = [np.concatenate([y[k - na:k][::-1].ravel(), u[k - nb:k][::-1].ravel()]) for k in range(k0, len(y))]
    return np.array(X, np.float32), y[k0:], y[k0 - 1:-1]


class NARX(nn.Module):
    def __init__(self, na=NA, nb=NB, hidden=64, y_scale=(0.5, 2.0), u_scale=(0.5, 0.55)):
        super().__init__()
        self.na, self.nb = na, nb
        self.register_buffer('ys', torch.tensor(y_scale))
        self.register_buffer('us', torch.tensor(u_scale))
        self.net = nn.Sequential(nn.Linear(2 * na + 2 * nb, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 2))

    def step(self, yhist, uhist):
        """yhist: B×na×2 (más reciente primero), uhist: B×nb×2 → y(k): B×2."""
        z = torch.cat([(yhist / self.ys).flatten(1), (uhist / self.us).flatten(1)], 1)
        return yhist[:, 0] + self.net(z) * self.ys * 0.1

    def forward_regressors(self, X):
        na, nb = self.na, self.nb
        yh = X[:, :2 * na].view(-1, na, 2)
        uh = X[:, 2 * na:].view(-1, nb, 2)
        return self.step(yh, uh)

    def rollout(self, y0hist, u_seq):
        """Simulación libre. y0hist: B×na×2; u_seq: B×T×2 donde u_seq[:, k] = u(k−1)…
        Se pasa la ventana de entradas completa: u_seq incluye las nb−1 previas."""
        B, T = u_seq.shape[0], u_seq.shape[1] - self.nb + 1
        yh = y0hist
        out = []
        for k in range(T):
            uh = u_seq[:, k:k + self.nb].flip(1)
            yk = self.step(yh, uh)
            out.append(yk)
            yh = torch.cat([yk[:, None], yh[:, :-1]], 1)
        return torch.stack(out, 1)


def simulate(model_fn, y, u, na=NA, nb=NB, k0=None):
    """Simulación libre de toda una secuencia con un modelo numpy de un paso
    model_fn(yhist(na×2, reciente primero), uhist(nb×2)) → y(k)."""
    k0 = k0 or max(na, nb)
    yh = list(y[k0 - na:k0][::-1])
    out = np.zeros_like(y)
    out[:k0] = y[:k0]
    for k in range(k0, len(y)):
        yk = model_fn(np.array(yh), u[k - nb:k][::-1])
        out[k] = yk
        yh = [yk] + yh[:-1]
    return out


def kinematic_fn(yh, uh):
    v, d = uh[0]
    return np.array([v, v * np.tan(d) / WB], np.float32)


class ARX:
    def fit(self, X, Y, Yprev):
        A = np.hstack([X, np.ones((len(X), 1), np.float32)])
        self.W, *_ = np.linalg.lstsq(A, Y - Yprev, rcond=None)
        return self

    def fn(self, yh, uh):
        x = np.concatenate([yh.ravel(), uh.ravel(), [1.0]])
        return yh[0] + x @ self.W


def fit_pct(y, yhat):
    return 100 * (1 - np.linalg.norm(y - yhat, axis=0) / np.linalg.norm(y - y.mean(0), axis=0))


def integrate_pose(pose0, y, dt=DT):
    """Pose por integración cinemática de (v, ψ̇) desde pose0."""
    x, yy, psi = pose0
    P = [pose0]
    for v, r in y[:-1]:
        x += v * np.cos(psi) * dt
        yy += v * np.sin(psi) * dt
        psi += r * dt
        P.append((x, yy, psi))
    return np.array(P)
