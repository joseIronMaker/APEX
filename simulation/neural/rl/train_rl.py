#!/usr/bin/env python3
"""
train_rl.py — Controlador neuronal: imitación (DAgger) + PPO en el simulador NARX.

  train_rl.py --narx runs/narx/narx.pt --out runs/rl

1) Imitación: el experto (Pure Pursuit con la trayectoria verdadera) etiqueta los estados;
   la política ve la observación con ruido de percepción. DAgger: en cada ronda se
   conduce con la política (mezclada con el experto) y se reetiqueta.
2) PPO desde la política de imitación (el crítico se calienta primero con el actor fijo).
3) Evaluación en el simulador NARX: una vuelta por carril y sentido, a 0.25 y 0.40 m/s.
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
from env import NeuralSimEnv, OBS_DIM  # noqa: E402
from policy import ActorCritic  # noqa: E402
from apex_nn import geometry as G  # noqa: E402

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
ENV_KW = {}   # modelo de ruido de percepción, el mismo en entrenamiento y evaluación


def save(pi, path, extra=None):
    torch.save({'model': pi.state_dict(), 'obs_dim': OBS_DIM, **(extra or {})}, path)


# ------------------------------------------------------------------ imitación
def dagger(env, pi, rounds=5, steps=400, epochs=30, log=print):
    opt = torch.optim.Adam(pi.actor.parameters(), 1e-3)
    O, A = [], []
    for r in range(rounds):
        beta = 1.0 if r == 0 else 0.5 ** r              # probabilidad de seguir al experto
        env.reset(torch.ones(env.B, dtype=torch.bool, device=env.dev))
        for _ in range(steps):
            obs = env.observe()
            a_exp = env.expert_action()
            O.append(obs), A.append(a_exp)
            with torch.no_grad():
                a_pi = pi.mean(obs)
            use_exp = (torch.rand(env.B, device=env.dev) < beta)[:, None]
            a = torch.where(use_exp, a_exp, a_pi) + 0.1 * torch.randn_like(a_exp)
            _, done, _ = env.step(a)
            env.reset(done)
        Ot, At = torch.cat(O), torch.cat(A)
        for ep in range(epochs):
            perm = torch.randperm(len(Ot), device=env.dev)
            tot = 0.0
            for i in range(0, len(Ot), 4096):
                b = perm[i:i + 4096]
                loss = ((pi.mean(Ot[b]) - At[b]) ** 2).mean()
                opt.zero_grad(), loss.backward(), opt.step()
                tot += loss.item() * len(b)
        log('DAgger ronda %d (β=%.2f): %d muestras, MSE %.4f' % (r, beta, len(Ot), tot / len(Ot)))
    return pi


# ------------------------------------------------------------------ PPO
def ppo(env, pi, iters=400, T=64, gamma=0.99, lam=0.95, clip=0.2, epochs=4, mb=4096,
        lr=3e-4, warmup=20, rscale=0.1, log=print, hist=None):
    opt = torch.optim.Adam(pi.parameters(), lr)
    B = env.B
    env.reset(torch.ones(B, dtype=torch.bool, device=env.dev))
    obs = env.observe()
    ep_ret = torch.zeros(B, device=env.dev)
    done_rets, done_fail = [], []
    t0 = time.time()
    for it in range(iters):
        O, A, LP, R, D, V, EY = [], [], [], [], [], [], []
        with torch.no_grad():
            for _ in range(T):
                d = pi.dist(obs)
                a = d.sample()
                lp = d.log_prob(a).sum(-1)
                v = pi.value(obs)
                rew, done, info = env.step(a)
                if info['trunc'].any():
                    rew = rew + gamma * pi.value(env.observe()) / rscale * info['trunc'].float()
                ep_ret += rew
                if done.any():
                    done_rets += ep_ret[done].tolist()
                    done_fail += info['fail'][done].float().tolist()
                    ep_ret[done] = 0
                O.append(obs), A.append(a), LP.append(lp), R.append(rew * rscale), D.append(done.float()), V.append(v)
                EY.append(info['e_y'].abs())
                env.reset(done)
                obs = env.observe()
            v_last = pi.value(obs)
        O, A, LP, R, D, V = map(torch.stack, (O, A, LP, R, D, V))
        adv = torch.zeros_like(R)
        g = torch.zeros(B, device=env.dev)
        for t in reversed(range(T)):
            nv = v_last if t == T - 1 else V[t + 1]
            delta = R[t] + gamma * nv * (1 - D[t]) - V[t]
            g = delta + gamma * lam * (1 - D[t]) * g
            adv[t] = g
        ret = adv + V
        O, A, LP, adv, ret = (x.reshape(T * B, *x.shape[2:]) for x in (O, A, LP, adv, ret))
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(epochs):
            perm = torch.randperm(T * B, device=env.dev)
            for i in range(0, T * B, mb):
                b = perm[i:i + mb]
                vl = ((pi.value(O[b]) - ret[b]) ** 2).mean()
                if it < warmup:                       # calentar el crítico, actor fijo
                    loss = vl
                else:
                    d = pi.dist(O[b])
                    ratio = torch.exp(d.log_prob(A[b]).sum(-1) - LP[b])
                    pl = -torch.min(ratio * adv[b], ratio.clamp(1 - clip, 1 + clip) * adv[b]).mean()
                    loss = pl + 0.5 * vl
                opt.zero_grad(), loss.backward()
                torch.nn.utils.clip_grad_norm_(pi.parameters(), 0.5)
                opt.step()
        if it % 10 == 0 or it == iters - 1:
            rr = np.mean(done_rets[-200:]) if done_rets else float('nan')
            ff = np.mean(done_fail[-200:]) if done_fail else float('nan')
            ey = torch.stack(EY).mean().item()
            log('PPO it %3d | retorno ep. %.1f | fallas %.2f | |e_y| %.1f cm | σ %s | %.0f s' % (
                it, rr, ff, 100 * ey, np.round(pi.log_std.exp().tolist(), 3), time.time() - t0))
            if hist is not None:
                hist.append({'iter': it, 'steps': (it + 1) * T * B, 'ep_return': rr, 'fail_rate': ff,
                             'abs_ey_cm': 100 * ey, 'time_s': time.time() - t0})
    return pi


# ------------------------------------------------------------------ evaluación
@torch.no_grad()
def evaluate(narx, policy_fn, v_max, randomize, n_starts=4, seed=123):
    """Una vuelta por arranque y por cada una de las 4 configuraciones."""
    n = 4 * n_starts
    env = NeuralSimEnv(narx, n_envs=n, device=DEV, seed=seed, randomize=randomize,
                       max_steps=10 ** 9, v_max_choices=(v_max,), **ENV_KW)
    env.cfg[:] = torch.arange(4, device=DEV).repeat_interleave(n_starts)
    m = torch.ones(n, dtype=torch.bool, device=DEV)
    fixed = env.cfg.clone()
    env.fixed_cfg = None
    env.reset(m)
    env.cfg[:] = fixed
    for j in range(n):                                     # arranques repartidos en la vuelta
        c = int(fixed[j])
        i = int(env.geo.n[c].item() * (j % n_starts) / n_starts)
        yaw = env.geo.YAW[c, i]
        env.i[j], env.x[j], env.y[j], env.psi[j] = i, env.geo.X[c, i], env.geo.Y[c, i], yaw
    L = env.geo.length[env.cfg]
    prog = torch.zeros(n, device=DEV)
    alive = torch.ones(n, dtype=torch.bool, device=DEV)
    failed = torch.zeros(n, dtype=torch.bool, device=DEV)
    steps = torch.zeros(n, device=DEV)
    ey2, epsi2, dr2 = (torch.zeros(n, device=DEV) for _ in range(3))
    eymax = torch.zeros(n, device=DEV)
    outside = torch.zeros(n, dtype=torch.bool, device=DEV)
    exits = torch.zeros(n, device=DEV)
    for _ in range(int(60 / 0.10 / 0.05 * 2)):
        obs = env.observe()
        a = policy_fn(env, obs)
        _, done, info = env.step(a)
        al = alive.float()
        prog += info['progress'] * al
        steps += al
        ey2 += info['e_y'] ** 2 * al
        epsi2 += info['e_psi'] ** 2 * al
        dr2 += info['delta_rate'] ** 2 * al
        eymax = torch.where(alive, torch.maximum(eymax, info['e_y'].abs()), eymax)
        now_out = info['e_y'].abs() > G.PARTIAL_EXIT
        back_in = info['e_y'].abs() < G.PARTIAL_EXIT - 0.01
        exits += (now_out & ~outside & alive).float()
        outside = torch.where(now_out, torch.ones_like(outside), torch.where(back_in, torch.zeros_like(outside), outside))
        failed |= info['fail'] & alive
        alive &= ~info['fail'] & (prog < L)
        if not alive.any():
            break
    k = steps.clamp(min=1)
    r = lambda t: t.cpu().numpy()
    return {'ey_rms_cm': float(100 * torch.sqrt((ey2 / k).mean())), 'ey_max_cm': float(100 * eymax.max()),
            'epsi_rms_deg': float(math.degrees(torch.sqrt((epsi2 / k).mean()))),
            'delta_rate_rms': float(torch.sqrt((dr2 / k).mean())),
            'lap_time_s': float((steps * 0.05)[~failed].mean()) if (~failed).any() else float('nan'),
            'partial_exits_per_lap': float(exits.mean()), 'failures': int(failed.sum()), 'laps': n,
            'per_cfg_ey_rms_cm': [float(100 * torch.sqrt((ey2 / k)[env.cfg == c].mean())) for c in range(4)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--narx', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--envs', type=int, default=512)
    ap.add_argument('--iters', type=int, default=400)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--obs_noise', type=float, nargs=3, default=(0.015, 0.03, 0.005))
    ap.add_argument('--err_bank', default=None,
                    help='banco de errores de la CNN (error_bank.py); si se da, sustituye al ruido gaussiano')
    a = ap.parse_args()
    ENV_KW.update(obs_noise=tuple(a.obs_noise), err_bank=a.err_bank)
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    logf = open(os.path.join(a.out, 'train.log'), 'w')

    def log(s):
        print(s, flush=True)
        logf.write(s + '\n'), logf.flush()

    env = NeuralSimEnv(a.narx, n_envs=a.envs, device=DEV, seed=a.seed, **ENV_KW)
    log('ruido de percepción: %s' % ('banco de errores ' + a.err_bank if a.err_bank else 'gaussiano %s' % (a.obs_noise,)))
    pi = ActorCritic(OBS_DIM).to(DEV)
    t0 = time.time()
    dagger(env, pi, log=log)
    save(pi, os.path.join(a.out, 'bc.pt'))
    log('imitación: %.0f s' % (time.time() - t0))
    hist = []
    ppo(env, pi, iters=a.iters, log=log, hist=hist)
    save(pi, os.path.join(a.out, 'ppo.pt'))
    with open(os.path.join(a.out, 'ppo_history.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0]))
        w.writeheader(), w.writerows(hist)

    from policy import load_policy
    bc, pp = load_policy(os.path.join(a.out, 'bc.pt'), DEV), load_policy(os.path.join(a.out, 'ppo.pt'), DEV)
    ctrls = {
        'PP (trayectoria verdadera)': lambda e, o: e.expert_action(),
        'PP (trayectoria con ruido)': lambda e, o: e.expert_action(traj=_noisy_traj(o)),
        'Imitación (DAgger)': lambda e, o: bc.mean(o),
        'PPO': lambda e, o: pp.mean(o),
    }
    res = {}
    for vmax in (0.25, 0.40):
        for rnd in (False, True):
            key = 'v%.2f_%s' % (vmax, 'aleatorizado' if rnd else 'nominal')
            res[key] = {}
            for name, fn in ctrls.items():
                m = evaluate(a.narx, fn, vmax, rnd)
                res[key][name] = m
                log('%s %-28s e_y RMS %.2f cm, máx %.1f cm, salidas/vuelta %.2f, fallas %d/%d, vuelta %.0f s' % (
                    key, name, m['ey_rms_cm'], m['ey_max_cm'], m['partial_exits_per_lap'], m['failures'],
                    m['laps'], m['lap_time_s']))
    json.dump({'eval_narx': res, 'train_time_s': time.time() - t0, 'args': vars(a)},
              open(os.path.join(a.out, 'result.json'), 'w'), indent=2)


def _noisy_traj(obs):
    """Reconstruye la trayectoria (con ruido) desde la observación normalizada."""
    from obs import obs_to_traj
    return obs_to_traj(obs, torch.tensor(G.S_TRAJ, dtype=torch.float32, device=obs.device))


if __name__ == '__main__':
    main()
