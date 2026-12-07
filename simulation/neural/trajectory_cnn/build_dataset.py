#!/usr/bin/env python3
"""
build_dataset.py — Recorridos grabados → dataset de la CNN de trayectoria (npz).

Por cada imagen: la pose real se interpola al instante de la imagen y, con la geometría
exacta de la pista, se calcula la etiqueta: los N=10 puntos del centro del carril propio
a 0.2…1.1 m de arco por delante, en el marco del vehículo. La entrada es la imagen de
128×128 con el preprocesamiento del robot (vista de pájaro, canal L, CLAHE).

  build_dataset.py --root data/sim_v1 --prefix tr_ --out data/sim_v1/train.npz --stride 2
"""
import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from apex_nn import camera as C  # noqa: E402
from apex_nn import geometry as G  # noqa: E402


S_DENSE = np.arange(-0.6, 1.6, 0.02)


def line_mask(left, right, thickness=7):
    """Máscara 128×128 de las líneas del carril propio (0 fondo, 1 izquierda, 2 derecha),
    dibujadas como en el auto-etiquetado del robot (polilínea de 7 px en 320×240)."""
    m = np.zeros((C.PROC_H, C.PROC_W), np.uint8)
    for cls, pts in ((1, left), (2, right)):
        u, v = C.ground_to_be(pts[:, 0], pts[:, 1])
        ok = pts[:, 0] > 0.2
        poly = np.stack([u[ok], v[ok]], -1)
        if len(poly) > 1:
            cv2.polylines(m, [np.round(poly).astype(np.int32).reshape(-1, 1, 2)], False, cls, thickness)
    return cv2.resize(m, (C.NET, C.NET), interpolation=cv2.INTER_NEAREST)


def load_item(item):
    path, left, right = item
    return C.net_input_from_proc(cv2.imread(path)), line_mask(left, right)


def process_run(run, stride, t_skip=2.0):
    meta = json.load(open(os.path.join(run, 'meta.json')))
    lane = G.Lane(G.load_track(), meta['direction'], meta['lane'])
    log = np.genfromtxt(os.path.join(run, 'log.csv'), delimiter=',', names=True)
    fr = np.genfromtxt(os.path.join(run, 'frames.csv'), delimiter=',', names=True)
    t = log['t']
    keep = (fr['stamp'] > t[0] + t_skip) & (fr['stamp'] < t[-1])
    fr = fr[keep][::stride]
    ts = fr['stamp']
    x, y = np.interp(ts, t, log['x']), np.interp(ts, t, log['y'])
    yaw = G.wrap(np.interp(ts, t, np.unwrap(log['yaw'])))
    v = np.interp(ts, t, log['odom_v'])
    wz = np.interp(ts, t, log['imu_wz'])
    traj, ey, epsi, kap, lines = [], [], [], [], []
    idx = None
    half = G.LANE_W / 2
    for xi, yi, ri in zip(x, y, yaw):
        idx = lane.nearest(xi, yi, ri, hint=idx)
        e_y, e_psi, _ = lane.errors(idx, xi, yi, ri)
        traj.append(lane.trajectory(idx, xi, yi, ri))
        ey.append(e_y), epsi.append(e_psi), kap.append(lane.kappa[idx])
        cdense = lane.trajectory(idx, xi, yi, ri, S_DENSE)       # centro, marco del vehículo
        t = np.gradient(cdense, axis=0)
        nrm = np.stack([-t[:, 1], t[:, 0]], -1) / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)
        lines.append((cdense + half * nrm, cdense - half * nrm))
    ey = np.array(ey)
    ok = np.abs(ey) < G.TOTAL_EXIT          # fuera del carril la etiqueta es ambigua
    paths = [os.path.join(run, 'frames', '%06d.jpg' % int(k)) for k in fr['k']]
    cfg = G.CONFIGS.index((meta['direction'], meta['lane']))
    return dict(paths=[p for p, o in zip(paths, ok) if o], lines=[l for l, o in zip(lines, ok) if o],
                traj=np.array(traj)[ok],
                e_y=ey[ok], e_psi=np.array(epsi)[ok], kappa=np.array(kap)[ok], v=v[ok], wz=wz[ok],
                t=ts[ok], cfg=np.full(ok.sum(), cfg), run=os.path.basename(run))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--prefix', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--stride', type=int, default=2)
    a = ap.parse_args()
    runs = sorted(d for d in glob.glob(os.path.join(a.root, a.prefix + '*'))
                  if os.path.isfile(os.path.join(d, 'DONE')) and os.path.isdir(os.path.join(d, 'frames')))
    parts = [process_run(r, a.stride) for r in runs]
    paths = sum((p['paths'] for p in parts), [])
    items = [(pa, l, r) for p in parts for pa, (l, r) in zip(p['paths'], p['lines'])]
    with Pool(min(12, os.cpu_count())) as pool:
        out = pool.map(load_item, items, chunksize=64)
    imgs = np.stack([o[0] for o in out])
    masks = np.stack([o[1] for o in out])
    cat = lambda k: np.concatenate([p[k] for p in parts])
    run_id = np.concatenate([np.full(len(p['paths']), i) for i, p in enumerate(parts)])
    np.savez(a.out, img=imgs, mask=masks, traj=cat('traj').astype(np.float32), e_y=cat('e_y'), e_psi=cat('e_psi'),
             kappa=cat('kappa'), v=cat('v'), wz=cat('wz'), t=cat('t'), cfg=cat('cfg'), run=run_id,
             run_names=np.array([p['run'] for p in parts]), paths=np.array(paths), s_traj=G.S_TRAJ)
    print('%s: %d muestras de %d recorridos -> %s' % (a.prefix, len(imgs), len(parts), a.out))
    for p in parts:
        print('  %-12s %5d  |e_y| p95 %.1f cm  |e_psi| p95 %.1f°' % (
            p['run'], len(p['paths']), 100 * np.percentile(np.abs(p['e_y']), 95),
            np.degrees(np.percentile(np.abs(p['e_psi']), 95))))


if __name__ == '__main__':
    main()
