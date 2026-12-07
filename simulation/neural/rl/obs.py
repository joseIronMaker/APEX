"""
obs.py — Observación, acción y experto Pure Pursuit compartidos por el entorno de
entrenamiento (env.py) y el nodo ROS que maneja en Gazebo (neural_pilot.py), para que
la política reciba exactamente lo mismo en ambos.
"""
import torch

WB = 0.20
DELTA_MAX = 0.50
V_MIN = 0.10


def make_obs(traj, y_meas, prev_a, v_max, s_traj):
    """traj B×N×2 (m, marco del vehículo), y_meas B×2 (v, ψ̇), prev_a B×2, v_max B."""
    s = s_traj[None]
    return torch.cat([(traj[..., 0] - s) / 0.3, traj[..., 1] / 0.3, y_meas[:, :1] / 0.5,
                      y_meas[:, 1:2] / 2.0, prev_a, v_max[:, None] / 0.5], 1)


def obs_to_traj(obs, s_traj):
    n = len(s_traj)
    return torch.stack([obs[:, :n] * 0.3 + s_traj[None], obs[:, n:2 * n] * 0.3], -1)


def action_to_cmd(a, v_max):
    a = a.clamp(-1, 1)
    return V_MIN + (a[:, 1] + 1) / 2 * (v_max - V_MIN), DELTA_MAX * a[:, 0]


def cmd_to_action(v, delta, v_max):
    return torch.stack([delta / DELTA_MAX, 2 * (v - V_MIN) / (v_max - V_MIN) - 1], -1).clamp(-1, 1)


def pure_pursuit(traj, v_now, v_max, v_scale=0.3):
    """Pure Pursuit sobre la trayectoria local: punto a distancia Ld = 0.3 + v (0.35–0.8 m)
    y velocidad que baja con la curvatura del último punto. Devuelve la acción normalizada."""
    B, N = traj.shape[0], traj.shape[1]
    ar = torch.arange(B, device=traj.device)
    Ld = (0.3 + 1.0 * v_now).clamp(0.35, 0.8)
    d = traj.norm(dim=-1)
    j = (d < Ld[:, None]).sum(1).clamp(1, N - 1)
    p0, p1 = traj[ar, j - 1], traj[ar, j]
    d0, d1 = d[ar, j - 1], d[ar, j]
    w = ((Ld - d0) / (d1 - d0 + 1e-6)).clamp(0, 1)[:, None]
    tgt = p0 * (1 - w) + p1 * w
    kap = 2 * tgt[:, 1] / (tgt.pow(2).sum(1) + 1e-6)
    delta = torch.atan(kap * WB).clamp(-DELTA_MAX, DELTA_MAX)
    kap_path = 2 * traj[:, -1, 1] / (traj[:, -1].pow(2).sum(1) + 1e-6)
    v = torch.minimum((v_max * (1 - v_scale * kap_path.abs().clamp(max=1.0))).clamp(min=V_MIN), v_max)
    return cmd_to_action(v, delta, v_max)
