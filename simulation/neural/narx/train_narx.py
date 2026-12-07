#!/usr/bin/env python3
"""
train_narx.py — Entrena y evalúa el simulador neuronal NARX.

  train_narx.py --data data/sim_v1 --out runs/narx

Etapa 1: un paso (teacher forcing). Etapa 2: simulación libre en ventanas de 3 s
(retropropagación a través del tiempo), para que el modelo sea estable al simular.
Evaluación en recorridos no vistos (te_* y el último 30 % de ex_2): simulación libre de
toda la secuencia → RMSE y % de ajuste de v y ψ̇, y error de posición al integrar la
pose en ventanas de 5 s. Referencias: modelo cinemático ideal y ARX lineal.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import narx as N  # noqa: E402

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def windows(runs, H, nb, na, B, rng):
    """Ventanas aleatorias: historia real de y, entradas y salidas reales."""
    k0 = max(na, nb)
    lens = np.array([len(r['y']) - H - k0 for r in runs])
    p = lens / lens.sum()
    Yh, U, Yt = [], [], []
    for _ in range(B):
        r = runs[rng.choice(len(runs), p=p)]
        k = rng.integers(k0, k0 + len(r['y']) - H - k0)
        Yh.append(r['y'][k - na:k][::-1])
        U.append(r['u'][k - nb:k + H - 1])
        Yt.append(r['y'][k:k + H])
    f = lambda a: torch.as_tensor(np.array(a), device=DEV)
    return f(Yh), f(U), f(Yt)


def torch_fn(model):
    @torch.no_grad()
    def fn(yh, uh):
        return model.step(torch.as_tensor(yh[None], device=DEV), torch.as_tensor(np.ascontiguousarray(uh)[None], device=DEV))[0].cpu().numpy()
    return fn


@torch.no_grad()
def simulate_torch(model, y, u):
    k0 = max(model.na, model.nb)
    yh = torch.as_tensor(y[k0 - model.na:k0][::-1].copy(), device=DEV)[None]
    us = torch.as_tensor(u[k0 - model.nb:len(u) - 1], device=DEV)[None]
    out = model.rollout(yh, us)[0].cpu().numpy()
    return np.concatenate([y[:k0], out], 0)


def pose_errors(run, yhat, win=100):
    """Error de posición (m) tras integrar 5 s desde la pose real, en ventanas."""
    errs = []
    for k in range(N.NB, len(run['y']) - win, win // 2):
        P = N.integrate_pose(tuple(run['pose'][k]), yhat[k:k + win])
        errs.append(np.hypot(*(P[-1, :2] - run['pose'][k + win - 1, :2])))
    return np.array(errs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs1', type=int, default=40)
    ap.add_argument('--iters2', type=int, default=3000)
    ap.add_argument('--H', type=int, default=60)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    train, test = N.load_split(a.data)
    R = [N.regressors(r['y'], r['u']) for r in train]
    X, Y, Yp = (np.concatenate([r[i] for r in R]) for i in range(3))
    info = {'train_runs': [r['name'] for r in train], 'test_runs': [r['name'] for r in test],
            'n_train_steps': int(len(X)), 'n_test_steps': int(sum(len(r['y']) for r in test)),
            'dt': N.DT, 'na': N.NA, 'nb': N.NB}
    print(json.dumps(info))

    arx = N.ARX().fit(X, Y, Yp)
    model = N.NARX().to(DEV)
    info['params'] = sum(p.numel() for p in model.parameters())
    Xt, Yt = torch.as_tensor(X, device=DEV), torch.as_tensor(Y, device=DEV)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    t0 = time.time()
    hist = []
    for ep in range(a.epochs1):                                  # etapa 1: un paso
        perm = torch.randperm(len(Xt), device=DEV)
        tot = 0.0
        for i in range(0, len(Xt), 1024):
            b = perm[i:i + 1024]
            loss = (((model.forward_regressors(Xt[b]) - Yt[b]) / model.ys) ** 2).mean()
            opt.zero_grad(), loss.backward(), opt.step()
            tot += loss.item() * len(b)
        hist.append(('one_step', ep, tot / len(Xt)))
    print('etapa 1: %.2e (%.0f s)' % (hist[-1][2], time.time() - t0))
    opt = torch.optim.Adam(model.parameters(), 3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters2)
    for it in range(a.iters2):                                   # etapa 2: simulación libre
        yh, us, yt = windows(train, a.H, N.NB, N.NA, 256, rng)
        loss = (((model.rollout(yh, us) - yt) / model.ys) ** 2).mean()
        opt.zero_grad(), loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(), sched.step()
        if it % 500 == 0 or it == a.iters2 - 1:
            print('etapa 2 it %4d: %.2e' % (it, loss.item()), flush=True)
            hist.append(('free_run', it, loss.item()))
    info['train_time_s'] = time.time() - t0
    torch.save({'model': model.state_dict(), 'na': N.NA, 'nb': N.NB, 'dt': N.DT}, os.path.join(a.out, 'narx.pt'))

    model.eval()
    res = {}
    sims = {}
    for name, fn in (('cinemático', None), ('ARX', arx.fn), ('NARX', None)):
        Ys, Yh, PE, OS = [], [], [], []
        for r in test:
            if name == 'NARX':
                yhat = simulate_torch(model, r['y'], r['u'])
                Xr, Yr, _ = N.regressors(r['y'], r['u'])
                with torch.no_grad():
                    os1 = model.forward_regressors(torch.as_tensor(Xr, device=DEV)).cpu().numpy()
            else:
                f = N.kinematic_fn if name == 'cinemático' else fn
                yhat = N.simulate(f, r['y'], r['u'])
                Xr, Yr, _ = N.regressors(r['y'], r['u'])
                os1 = np.array([f(x[:2 * N.NA].reshape(N.NA, 2), x[2 * N.NA:].reshape(N.NB, 2)) for x in Xr])
            k0 = max(N.NA, N.NB)
            Ys.append(r['y'][k0:]), Yh.append(yhat[k0:]), OS.append(os1 - Yr)
            PE.append(pose_errors(r, yhat))
            sims.setdefault(r['name'], {})[name] = yhat
        Ys, Yh, OS, PE = np.concatenate(Ys), np.concatenate(Yh), np.concatenate(OS), np.concatenate(PE)
        res[name] = {'rmse_v': float(np.sqrt(((Ys - Yh)[:, 0] ** 2).mean())),
                     'rmse_r': float(np.sqrt(((Ys - Yh)[:, 1] ** 2).mean())),
                     'fit_v_pct': float(N.fit_pct(Ys, Yh)[0]), 'fit_r_pct': float(N.fit_pct(Ys, Yh)[1]),
                     'one_step_rmse_v': float(np.sqrt((OS[:, 0] ** 2).mean())),
                     'one_step_rmse_r': float(np.sqrt((OS[:, 1] ** 2).mean())),
                     'pos_err_5s_mean_m': float(PE.mean()), 'pos_err_5s_p95_m': float(np.percentile(PE, 95))}
        print('%-11s libre: RMSE v %.4f m/s, ψ̇ %.4f rad/s | FIT v %.1f %%, ψ̇ %.1f %% | pos 5 s %.3f m' % (
            name, res[name]['rmse_v'], res[name]['rmse_r'], res[name]['fit_v_pct'],
            res[name]['fit_r_pct'], res[name]['pos_err_5s_mean_m']))
    info['results'] = res
    info['history'] = hist
    json.dump(info, open(os.path.join(a.out, 'result.json'), 'w'), indent=2)
    np.savez(os.path.join(a.out, 'test_sims.npz'), **{
        f'{run}|{m}': v for run, d in sims.items() for m, v in d.items()},
        **{f'{r["name"]}|real': r['y'] for r in test}, **{f'{r["name"]}|u': r['u'] for r in test},
        **{f'{r["name"]}|t': r['t'] for r in test})


if __name__ == '__main__':
    main()
