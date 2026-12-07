#!/usr/bin/env python3
"""
finetune_unet_sim.py — Ajusta la U-Net v4.1 del robot a las imágenes simuladas, para que el
método de referencia (segmentación + centroides + polinomio) use los mismos datos que la
CNN de trayectoria. Las máscaras salen de la geometría exacta de la pista.

  finetune_unet_sim.py --data data/sim_v1 --out runs/unet_sim
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
from model import load_unet  # noqa: E402
from train import load, photometric, split_val  # noqa: E402

DEV = 'cuda'


def miou(pred, gt):
    ious = []
    for c in (1, 2):
        inter = ((pred == c) & (gt == c)).sum()
        union = ((pred == c) | (gt == c)).sum()
        ious.append(inter / max(union, 1))
    return float(np.mean(ious)), [float(i) for i in ious]


@torch.no_grad()
def predict_masks(net, imgs, bs=256):
    net.eval()
    out = []
    for i in range(0, len(imgs), bs):
        x = torch.as_tensor(imgs[i:i + bs], device=DEV).float().div(255).unsqueeze(1)
        out.append(net(x).argmax(1).to(torch.uint8).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--bs', type=int, default=64)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(0)
    tr, te = load(os.path.join(a.data, 'train.npz')), load(os.path.join(a.data, 'test.npz'))
    m_tr, m_va = split_val(tr)
    net = load_unet().to(DEV)
    res = {'original_test_miou': miou(predict_masks(net, te['img']), te['mask'])}
    print('U-Net v4.1 original en simulación: mIoU prueba %.3f' % res['original_test_miou'][0])
    X = torch.as_tensor(tr['img'][m_tr], device=DEV)
    M = torch.as_tensor(tr['mask'][m_tr], device=DEV).long()
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-4)
    steps = a.epochs * ((len(X) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=0.1)
    w = torch.tensor([0.2, 1.0, 1.0], device=DEV)
    best = -1
    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(X), device=DEV)
        for i in range(0, len(X), a.bs):
            b = perm[i:i + a.bs]
            x, m = X[b].float().div(255).unsqueeze(1), M[b]
            flip = torch.rand(len(b), device=DEV) < 0.5            # espejo: izquierda ↔ derecha
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)
            mf = m.flip(-1)
            mf = torch.where(mf == 1, 2, torch.where(mf == 2, 1, mf))
            m = torch.where(flip[:, None, None], mf, m)
            x = photometric(x)
            out, ds3, ds2, _ = net(x)
            loss = sum(F.cross_entropy(o, m, weight=w) for o in (out, ds3, ds2)) + dice(out, m)
            opt.zero_grad(set_to_none=True), loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(), sched.step()
        mi = miou(predict_masks(net, tr['img'][m_va]), tr['mask'][m_va])[0]
        print('ep %d  val mIoU %.3f  (%.0f s)' % (ep + 1, mi, time.time() - t0), flush=True)
        if mi > best:
            best = mi
            torch.save({'model_state_dict': net.state_dict()}, os.path.join(a.out, 'unet_sim.pth'))
    net.load_state_dict(torch.load(os.path.join(a.out, 'unet_sim.pth'), weights_only=False)['model_state_dict'])
    res['finetuned_test_miou'] = miou(predict_masks(net, te['img']), te['mask'])
    res['val_miou'] = best
    res['train_time_s'] = time.time() - t0
    print('U-Net ajustada: mIoU prueba %.3f' % res['finetuned_test_miou'][0])
    json.dump(res, open(os.path.join(a.out, 'result.json'), 'w'), indent=2)


def dice(logits, m, eps=1.0):
    p = logits.softmax(1)
    loss = 0
    for c in (1, 2):
        pc, gc = p[:, c], (m == c).float()
        loss += 1 - (2 * (pc * gc).sum() + eps) / (pc.sum() + gc.sum() + eps)
    return loss / 2


if __name__ == '__main__':
    main()
