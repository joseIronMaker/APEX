#!/usr/bin/env python3
"""
train.py — Entrena la CNN de trayectoria.

  train.py --data data/sim_v1 --variant finetune|frozen|scratch --out runs/traj_finetune

Validación: el último 12 % (en tiempo) de cada recorrido de entrenamiento (bloques
contiguos, sin fuga de cuadros casi idénticos). Prueba: recorridos te_* (otras semillas
y puntos de arranque), que no se usan para elegir nada.

Aumentación en GPU: espejo horizontal (y → −y, válido porque la cámara está centrada y la
vista de pájaro es simétrica), brillo/contraste/gamma, ruido, desenfoque y oclusiones.
Pérdida: Smooth-L1 sobre los puntos + NLL gaussiana para log σ (con el error separado
del gradiente, así σ aprende la confianza sin perturbar los puntos).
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
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import TrajectoryCNN, count_params  # noqa: E402

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def load(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def split_val(d, frac=0.12):
    val = np.zeros(len(d['img']), bool)
    for r in np.unique(d['run']):
        idx = np.where(d['run'] == r)[0]
        val[idx[int(len(idx) * (1 - frac)):]] = True
    return ~val, val


def photometric(x):
    """Brillo/contraste/gamma, desenfoque, ruido y oclusiones. x: B×1×128×128 en [0,1]."""
    B = x.shape[0]
    g = torch.exp(torch.empty(B, 1, 1, 1, device=x.device).uniform_(-0.4, 0.4))
    c = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.6, 1.3)
    b = torch.empty(B, 1, 1, 1, device=x.device).uniform_(-0.15, 0.15)
    x = ((x.clamp(1e-4, 1) ** g - 0.5) * c + 0.5 + b)
    blur = torch.rand(B, device=x.device) < 0.3
    if blur.any():
        k = torch.tensor([1., 4., 6., 4., 1.], device=x.device)
        k = (k[:, None] * k[None, :]) / 256
        x[blur] = F.conv2d(F.pad(x[blur], (2, 2, 2, 2), mode='replicate'), k[None, None])
    x = x + torch.randn_like(x) * torch.empty(B, 1, 1, 1, device=x.device).uniform_(0, 0.06)
    occ = torch.rand(B, device=x.device) < 0.25          # oclusión rectangular
    for i in torch.where(occ)[0].tolist():
        h, w = np.random.randint(10, 40), np.random.randint(10, 50)
        r0, c0 = np.random.randint(0, 128 - h), np.random.randint(0, 128 - w)
        x[i, :, r0:r0 + h, c0:c0 + w] = np.random.uniform(0, 0.3)
    return x.clamp(0, 1)


def augment(x, y):
    """Espejo horizontal (y → −y) + fotométrica. x: B×1×128×128 en [0,1]; y: B×N×2."""
    B = x.shape[0]
    flip = torch.rand(B, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    y = y.clone()
    y[flip, :, 1] = -y[flip, :, 1]
    return photometric(x), y


def loss_fn(pts, log_sigma, y):
    err = (pts - y).norm(dim=-1)                                   # B×N
    l_pts = F.smooth_l1_loss(pts, y, beta=0.02, reduction='none').sum(-1).mean()
    e2 = err.detach() ** 2
    l_sig = (e2 / (2 * torch.exp(2 * log_sigma)) + 2 * log_sigma).mean()
    return l_pts + 0.01 * l_sig, err


@torch.no_grad()
def predict(model, imgs, bs=512):
    model.eval()
    P, S = [], []
    for i in range(0, len(imgs), bs):
        x = torch.as_tensor(imgs[i:i + bs], device=DEV).float().div_(255).unsqueeze(1)
        p, s = model(x)
        P.append(p.cpu()), S.append(s.cpu())
    return torch.cat(P).numpy(), torch.cat(S).numpy()


def metrics(pred, y):
    e = np.linalg.norm(pred - y, axis=-1)
    return {'ade_cm': 100 * e.mean(), 'fde_cm': 100 * e[:, -1].mean(),
            'ade_p95_cm': 100 * np.percentile(e.mean(1), 95), 'per_point_cm': (100 * e.mean(0)).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--variant', default='finetune', choices=['finetune', 'frozen', 'scratch'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--bs', type=int, default=128)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed), np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    tr, te = load(os.path.join(a.data, 'train.npz')), load(os.path.join(a.data, 'test.npz'))
    m_tr, m_va = split_val(tr)
    s_traj = tr['s_traj']
    X = torch.as_tensor(tr['img'][m_tr], device=DEV)               # uint8 en GPU
    Y = torch.as_tensor(tr['traj'][m_tr], device=DEV)
    model = TrajectoryCNN(s_traj, pretrained=a.variant != 'scratch',
                          freeze_encoder=a.variant == 'frozen').to(DEV)
    enc = [p for n, p in model.named_parameters() if not n.startswith('head') and p.requires_grad]
    head = [p for n, p in model.named_parameters() if n.startswith('head')]
    groups = [{'params': head, 'lr': a.lr}]
    if enc:
        groups.append({'params': enc, 'lr': a.lr * (0.3 if a.variant == 'finetune' else 1.0)})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    steps = a.epochs * math.ceil(len(X) / a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g['lr'] for g in groups],
                                                total_steps=steps, pct_start=0.1)
    info = {'variant': a.variant, 'n_train': int(m_tr.sum()), 'n_val': int(m_va.sum()),
            'n_test': len(te['img']), 'params_total': count_params(model),
            'params_trainable': count_params(model, True)}
    print(json.dumps(info))
    hist, best = [], (1e9, None)
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(X), device=DEV)
        tl, n = 0.0, 0
        for i in range(0, len(X), a.bs):
            b = perm[i:i + a.bs]
            x, y = augment(X[b].float().div(255).unsqueeze(1), Y[b])
            pts, ls = model(x)
            loss, _ = loss_fn(pts, ls, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(), sched.step()
            tl += loss.item() * len(b)
            n += len(b)
        pv, _ = predict(model, tr['img'][m_va])
        mv = metrics(pv, tr['traj'][m_va])
        hist.append({'epoch': ep + 1, 'train_loss': tl / n, 'val_ade_cm': mv['ade_cm'],
                     'val_fde_cm': mv['fde_cm'], 'time_s': time.time() - t0})
        print('ep %2d  loss %.4f  val ADE %.2f cm  FDE %.2f cm  (%.0f s)' % (
            ep + 1, tl / n, mv['ade_cm'], mv['fde_cm'], time.time() - t0), flush=True)
        if mv['ade_cm'] < best[0]:
            best = (mv['ade_cm'], ep + 1)
            torch.save({'model': model.state_dict(), 's_traj': s_traj, 'variant': a.variant}, os.path.join(a.out, 'best.pt'))
    with open(os.path.join(a.out, 'history.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0]))
        w.writeheader(), w.writerows(hist)
    model.load_state_dict(torch.load(os.path.join(a.out, 'best.pt'), weights_only=False)['model'])
    pt, st = predict(model, te['img'])
    mt = metrics(pt, te['traj'])
    np.savez(os.path.join(a.out, 'test_pred.npz'), pred=pt, log_sigma=st)
    info.update(best_epoch=best[1], val_ade_cm=best[0], test=mt, train_time_s=time.time() - t0)
    json.dump(info, open(os.path.join(a.out, 'result.json'), 'w'), indent=2)
    print('TEST  ADE %.2f cm  FDE %.2f cm  (mejor época %d)' % (mt['ade_cm'], mt['fde_cm'], best[1]))


if __name__ == '__main__':
    main()
