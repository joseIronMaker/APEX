"""
env.py — Entorno de aprendizaje por refuerzo sobre el simulador neuronal (NARX), en lote.

Como la política recibe la trayectoria y no la imagen, el simulador no genera imágenes:
  * dinámica:  (v, ψ̇) ← NARX(historia de salidas y de comandos (v_cmd, δ_cmd)),
  * pose:      integración cinemática de (v, ψ̇),
  * pista:     geometría exacta de los 4 carriles (2 sentidos × 2 carriles),
  * observación: los 10 puntos de la trayectoria local (como la CNN) con ruido de
    percepción, v, ψ̇, la acción anterior y la velocidad máxima pedida.
Aleatorización por episodio (propuesta): retardo extra de 0–2 pasos, sesgo del servo,
ruido de percepción y de dinámica.

Acción a ∈ [−1, 1]²:  δ_cmd = 0.5·a0 (rad),  v_cmd = v_min + (a1+1)/2·(v_max − v_min).
Recompensa por paso: avance/0.0125 − 2(e_y/0.1)² − 0.3(e_ψ/0.2)² − 0.1(Δδ/0.1)²
                     − 1·[salida parcial];  salida total o |e_ψ| > 60°: −50 y fin.
"""
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'narx'))
from apex_nn import geometry as G  # noqa: E402
import narx as NX  # noqa: E402
from obs import DELTA_MAX, V_MIN, WB, action_to_cmd, cmd_to_action, make_obs, pure_pursuit  # noqa: E402,F401

DT = NX.DT
OBS_DIM = 2 * G.N_TRAJ + 5


def load_narx(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = NX.NARX(ck['na'], ck['nb']).to(device)
    m.load_state_dict(ck['model'])
    m.eval()
    for p in m.parameters():
        p.requires_grad = False
    return m


class LaneGeometry:
    """Los 4 carriles como tensores (relleno al más largo)."""

    def __init__(self, device):
        lanes = [G.Lane(G.load_track(), *cfg) for cfg in G.CONFIGS]
        n = max(l.n for l in lanes)
        f = lambda key: torch.tensor(np.stack([np.pad(getattr(l, key), (0, n - l.n), mode='edge') for l in lanes]),
                                     dtype=torch.float32, device=device)
        self.X, self.Y, self.YAW, self.K = f('x'), f('y'), f('yaw'), f('kappa')
        self.n = torch.tensor([l.n for l in lanes], device=device)
        self.ds = torch.tensor([l.ds for l in lanes], device=device, dtype=torch.float32)
        self.length = torch.tensor([l.length for l in lanes], device=device, dtype=torch.float32)
        self.s_traj = torch.tensor(G.S_TRAJ, dtype=torch.float32, device=device)

    def gather(self, A, cfg, idx):
        return A[cfg[:, None] if idx.dim() == 2 else cfg, idx]

    def errors(self, cfg, i, x, y, psi):
        c, s = torch.cos(self.YAW[cfg, i]), torch.sin(self.YAW[cfg, i])
        dx, dy = x - self.X[cfg, i], y - self.Y[cfg, i]
        along = c * dx + s * dy
        e_y = -s * dx + c * dy
        e_psi = torch.atan2(torch.sin(psi - self.YAW[cfg, i]), torch.cos(psi - self.YAW[cfg, i]))
        return e_y, e_psi, along

    def update_index(self, cfg, i, x, y, back=5, fwd=40):
        off = torch.arange(-back, fwd + 1, device=i.device)
        n = self.n[cfg][:, None]
        idx = (i[:, None] + off[None]) % n
        d2 = (self.gather(self.X, cfg, idx) - x[:, None]) ** 2 + (self.gather(self.Y, cfg, idx) - y[:, None]) ** 2
        return idx.gather(1, d2.argmin(1, keepdim=True))[:, 0]

    def trajectory(self, cfg, i, along, x, y, psi):
        """Puntos (B, N, 2) del centro del carril en el marco del vehículo."""
        ds, n = self.ds[cfg][:, None], self.n[cfg][:, None]
        f = (i[:, None].float() * ds + along[:, None] + self.s_traj[None]) / ds
        i0 = torch.floor(f).long()
        t = f - i0
        i0, i1 = i0 % n, (i0 + 1) % n
        px = self.gather(self.X, cfg, i0) * (1 - t) + self.gather(self.X, cfg, i1) * t
        py = self.gather(self.Y, cfg, i0) * (1 - t) + self.gather(self.Y, cfg, i1) * t
        c, s = torch.cos(psi)[:, None], torch.sin(psi)[:, None]
        dx, dy = px - x[:, None], py - y[:, None]
        return torch.stack([c * dx + s * dy, -s * dx + c * dy], -1)


class NeuralSimEnv:
    def __init__(self, narx_path, n_envs=512, device='cuda', seed=0, max_steps=800,
                 randomize=True, obs_noise=(0.015, 0.03, 0.005), v_max_choices=(0.25, 0.40),
                 fixed_cfg=None, dyn_noise=(0.005, 0.02), err_bank=None, bank_scale=(0.8, 1.2)):
        self.dev = device
        self.B = n_envs
        self.g = torch.Generator(device=device).manual_seed(seed)
        self.narx = load_narx(narx_path, device)
        self.na, self.nb = self.narx.na, self.narx.nb
        self.geo = LaneGeometry(device)
        self.max_steps = max_steps
        self.randomize = randomize
        self.obs_noise = obs_noise          # (desv. lateral, desv. pendiente, ruido blanco) m
        self.dyn_noise = dyn_noise
        self.v_max_choices = torch.tensor(v_max_choices, device=device)
        self.fixed_cfg = fixed_cfg
        z = lambda *s, dt=torch.float32: torch.zeros(*s, device=device, dtype=dt)
        B = n_envs
        self.cfg, self.i = z(B, dt=torch.long), z(B, dt=torch.long)
        self.x, self.y, self.psi = z(B), z(B), z(B)
        self.yh, self.uh = z(B, self.na, 2), z(B, self.nb, 2)
        self.abuf = z(B, 3, 2)
        self.delay, self.bias, self.v_max = z(B, dt=torch.long), z(B), z(B)
        self.nb0, self.nb1 = z(B), z(B)
        # banco de errores medidos de la CNN (validación), reproducido por segmentos
        self.bank = None
        if err_bank is not None:
            eb = np.load(err_bank)
            run = eb['run']
            start = np.zeros(len(run), np.int64)
            length = np.zeros(len(run), np.int64)
            for r in np.unique(run):
                ids = np.where(run == r)[0]
                start[ids], length[ids] = ids[0], len(ids)
            ey = eb['e_y']
            # índices del banco agrupados por |e_y| (franjas de 2 cm); franja vacía → la más cercana
            edges = np.arange(0.02, 0.301, 0.02)
            bins = np.digitize(np.abs(ey), edges)
            order = np.argsort(bins, kind='stable')
            cnt = np.bincount(bins, minlength=len(edges) + 1)
            off = np.concatenate([[0], np.cumsum(cnt)[:-1]])
            ne = np.where(cnt > 0)[0]
            near = ne[np.abs(np.arange(len(cnt))[:, None] - ne[None]).argmin(1)]
            T = lambda x, dt=None: torch.as_tensor(x, device=device, dtype=dt)
            self.bank = T(eb['err'], torch.float32)
            self.bank_absey, self.bank_sgn = T(np.abs(ey), torch.float32), T(np.where(ey < 0, -1.0, 1.0), torch.float32)
            self.bank_start, self.bank_len = T(start), T(length)
            self.bank_edges = T(edges, torch.float32)
            self.bank_order, self.bank_off, self.bank_cnt = T(order), T(off[near]), T(cnt[near])
            self.bank_rate = DT / float(eb['dt'])          # muestras del banco por paso
            self.bank_scale = bank_scale
            self.bank_tol = 0.03                           # m: diferencia de |e_y| que obliga a saltar
        self.eb_i0, self.eb_t0, self.eb_k = z(B, dt=torch.long), z(B, dt=torch.long), z(B)
        self.prev_a, self.t = z(B, 2), z(B, dt=torch.long)
        self.reset(torch.ones(B, dtype=torch.bool, device=device))

    def rand(self, *s):
        return torch.rand(*s, generator=self.g, device=self.dev)

    def randn(self, *s):
        return torch.randn(*s, generator=self.g, device=self.dev)

    def reset(self, mask):
        k = int(mask.sum())
        if k == 0:
            return
        geo = self.geo
        cfg = (torch.full((k,), self.fixed_cfg, device=self.dev) if self.fixed_cfg is not None
               else torch.randint(0, 4, (k,), generator=self.g, device=self.dev))
        i = (self.rand(k) * geo.n[cfg].float()).long()
        off = (self.rand(k) - 0.5) * 0.12
        dpsi = (self.rand(k) - 0.5) * math.radians(16)
        yaw = geo.YAW[cfg, i]
        self.cfg[mask], self.i[mask] = cfg, i
        self.x[mask] = geo.X[cfg, i] - off * torch.sin(yaw)
        self.y[mask] = geo.Y[cfg, i] + off * torch.cos(yaw)
        self.psi[mask] = yaw + dpsi
        self.v_max[mask] = self.v_max_choices[torch.randint(0, len(self.v_max_choices), (k,), generator=self.g, device=self.dev)]
        v0 = self.rand(k) * self.v_max[mask]
        kap = geo.K[cfg, i]
        d0 = torch.atan(kap * WB).clamp(-DELTA_MAX, DELTA_MAX)
        self.yh[mask] = torch.stack([v0, v0 * kap], -1)[:, None].expand(-1, self.na, -1)
        self.uh[mask] = torch.stack([v0, d0], -1)[:, None].expand(-1, self.nb, -1)
        self.abuf[mask] = torch.stack([v0, d0], -1)[:, None].expand(-1, 3, -1)
        if self.randomize:
            self.delay[mask] = torch.randint(0, 3, (k,), generator=self.g, device=self.dev)
            self.bias[mask] = (self.rand(k) - 0.5) * 0.06
            self.nb0[mask] = self.randn(k) * self.obs_noise[0]
            self.nb1[mask] = self.randn(k) * self.obs_noise[1]
            if self.bank is not None:
                self.eb_i0[mask] = torch.randint(0, len(self.bank), (k,), generator=self.g, device=self.dev)
                self.eb_t0[mask] = 0
                lo, hi = self.bank_scale
                self.eb_k[mask] = lo + (hi - lo) * self.rand(k)
        else:
            self.delay[mask] = 0
            self.bias[mask] = 0
            self.nb0[mask] = 0
            self.nb1[mask] = 0
        self.prev_a[mask] = cmd_to_action(v0, d0, self.v_max[mask])
        self.t[mask] = 0

    # ---------------------------------------------------------------- observación
    def true_trajectory(self):
        e_y, e_psi, along = self.geo.errors(self.cfg, self.i, self.x, self.y, self.psi)
        return self.geo.trajectory(self.cfg, self.i, along, self.x, self.y, self.psi), e_y, e_psi, along

    def observe(self):
        traj, _, _, _ = self.true_trajectory()
        if self.randomize and self.bank is not None:
            traj = self._bank_noise(traj)
        elif self.randomize:
            s = self.geo.s_traj[None]
            # ruido de percepción: sesgo lento por episodio (desplazamiento y pendiente) +
            # componente por paso, proporcional a la distancia
            n_lat = (self.nb0[:, None] + self.nb1[:, None] * (s - 0.65)
                     + self.randn(self.B, 1) * self.obs_noise[0] * 0.5
                     + self.randn(self.B, G.N_TRAJ) * self.obs_noise[2] * (0.5 + s))
            traj = traj.clone()
            traj[..., 1] = traj[..., 1] + n_lat
        return self.make_obs(traj, self.yh[:, 0], self.prev_a, self.v_max)

    def _bank_pos(self):
        st, ln = self.bank_start[self.eb_i0], self.bank_len[self.eb_i0]
        pos = (self.eb_i0 - st).float() + (self.t - self.eb_t0).float() * self.bank_rate
        pos = torch.remainder(pos, ln.float())
        j0 = pos.floor().long()
        return st, ln, j0, pos - j0.float()

    def _bank_noise(self, traj):
        """Error real de la CNN reproducido del banco, condicionado al estado: cada entorno sigue
        un segmento del banco (correlación temporal) mientras el |e_y| de ese cuadro esté a menos
        de 3 cm del suyo; si no, salta a un cuadro con |e_y| parecido. El error se refleja
        (y → −y) para que el signo de e_y coincida, y se escala por episodio."""
        e_y, _, _ = self.geo.errors(self.cfg, self.i, self.x, self.y, self.psi)
        a = e_y.abs()
        st, ln, j0, f = self._bank_pos()
        jump = (self.bank_absey[st + j0] - a).abs() > self.bank_tol
        if jump.any():
            b = torch.bucketize(a[jump], self.bank_edges)
            r = (self.rand(int(jump.sum())) * self.bank_cnt[b].float()).long()
            self.eb_i0[jump] = self.bank_order[self.bank_off[b] + r]
            self.eb_t0[jump] = self.t[jump]
            st, ln, j0, f = self._bank_pos()
        j = st + j0
        f = f[:, None, None]
        e = self.bank[j] * (1 - f) + self.bank[st + torch.remainder(j0 + 1, ln)] * f
        sgn = torch.where(e_y < 0, -1.0, 1.0) * self.bank_sgn[j]
        e = e * self.eb_k[:, None, None]
        traj = traj.clone()
        traj[..., 0] = traj[..., 0] + e[..., 0]
        traj[..., 1] = traj[..., 1] + e[..., 1] * sgn[:, None]
        return traj

    def make_obs(self, traj, y_meas, prev_a, v_max):
        return make_obs(traj, y_meas, prev_a, v_max, self.geo.s_traj)

    def action_to_cmd(self, a, v_max=None):
        return action_to_cmd(a, self.v_max if v_max is None else v_max)

    # ---------------------------------------------------------------- paso
    def step(self, a):
        a = a.clamp(-1, 1)
        v_cmd, d_cmd = self.action_to_cmd(a)
        d_cmd = (d_cmd + self.bias).clamp(-0.55, 0.55)
        self.abuf = torch.cat([torch.stack([v_cmd, d_cmd], -1)[:, None], self.abuf[:, :-1]], 1)
        u = self.abuf[torch.arange(self.B, device=self.dev), self.delay]
        self.uh = torch.cat([u[:, None], self.uh[:, :-1]], 1)
        with torch.no_grad():
            yk = self.narx.step(self.yh, self.uh)
        if self.randomize:
            yk = yk + self.randn(self.B, 2) * torch.tensor(self.dyn_noise, device=self.dev)
        yk[:, 0] = yk[:, 0].clamp(min=0.0)
        self.yh = torch.cat([yk[:, None], self.yh[:, :-1]], 1)
        v, r = yk[:, 0], yk[:, 1]
        s_old = self.i.float() * self.geo.ds[self.cfg] + self.geo.errors(self.cfg, self.i, self.x, self.y, self.psi)[2]
        self.x = self.x + v * torch.cos(self.psi) * DT
        self.y = self.y + v * torch.sin(self.psi) * DT
        self.psi = self.psi + r * DT
        i_old = self.i
        self.i = self.geo.update_index(self.cfg, self.i, self.x, self.y)
        e_y, e_psi, along = self.geo.errors(self.cfg, self.i, self.x, self.y, self.psi)
        s_new = self.i.float() * self.geo.ds[self.cfg] + along
        L = self.geo.length[self.cfg]
        ds_prog = torch.remainder(s_new - s_old + L / 2, L) - L / 2
        dd = (a[:, 0] - self.prev_a[:, 0]) * DELTA_MAX
        rew = (ds_prog / 0.0125 - 2.0 * (e_y / 0.1) ** 2 - 0.3 * (e_psi / 0.2) ** 2 - 0.1 * (dd / 0.1) ** 2
               - 1.0 * (e_y.abs() > G.PARTIAL_EXIT).float())
        fail = (e_y.abs() > G.TOTAL_EXIT) | (e_psi.abs() > math.radians(60))
        rew = torch.where(fail, rew - 50.0, rew)
        self.prev_a = a
        self.t = self.t + 1
        trunc = (self.t >= self.max_steps) & ~fail
        info = {'e_y': e_y, 'e_psi': e_psi, 'v': v, 'progress': ds_prog, 'delta_rate': dd / DT,
                'fail': fail, 'trunc': trunc, 'wrapped': (self.i < i_old - 1000)}
        done = fail | trunc
        return rew, done, info

    # ---------------------------------------------------------------- experto
    def expert_action(self, traj=None, v_scale=0.3):
        """Pure Pursuit sobre la trayectoria (la verdadera si traj es None): la
        demostración para la imitación."""
        if traj is None:
            traj = self.true_trajectory()[0]
        return pure_pursuit(traj, self.yh[:, 0, 0], self.v_max, v_scale)
