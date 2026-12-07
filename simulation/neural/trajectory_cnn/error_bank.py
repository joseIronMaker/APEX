#!/usr/bin/env python3
"""
error_bank.py — Banco de errores de la CNN de trayectoria para el simulador neuronal.

Corre la CNN entrenada sobre la VALIDACIÓN (último 12 % de cada recorrido de entrenamiento:
bloques contiguos en el tiempo) y guarda el error de cada cuadro, pred − verdad (M×N×2, en
el marco del vehículo), en orden temporal y con el recorrido al que pertenece. El entorno
de RL reproduce segmentos de este banco como ruido de percepción: conserva la correlación
temporal, las colas pesadas (confundir la línea visible) y su dependencia del estado (con
|e_y| grande se ve una sola línea), que un ruido gaussiano no tiene. Se guarda también e_y
de cada cuadro para condicionar la reproducción. El conjunto de prueba no se usa.

  error_bank.py --data data/sim_v1 --model runs/traj_finetune/best.pt --out runs/traj_finetune/err_bank_val.npz
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import TrajectoryCNN  # noqa: E402
from train import load, split_val  # noqa: E402

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    d = load(os.path.join(a.data, 'train.npz'))
    _, val = split_val(d)
    idx = np.where(val)[0]
    idx = idx[np.lexsort((d['t'][idx], d['run'][idx]))]          # orden: recorrido, tiempo
    ck = torch.load(a.model, map_location=DEV, weights_only=False)
    m = TrajectoryCNN(ck['s_traj'], pretrained=False).to(DEV).eval()
    m.load_state_dict(ck['model'])
    preds = []
    with torch.no_grad():
        for i in range(0, len(idx), 512):
            x = torch.as_tensor(d['img'][idx[i:i + 512]], device=DEV).float().div(255)[:, None]
            preds.append(m(x)[0].cpu().numpy())
    err = (np.concatenate(preds) - d['traj'][idx]).astype(np.float32)
    run = d['run'][idx]
    t = d['t'][idx]
    dt = float(np.median(np.diff(t)[np.diff(run) == 0]))
    s = d['s_traj']
    j = int(np.argmin(np.abs(s - 0.65)))
    lat = err[:, j, 1]
    stats = {'n': int(len(err)), 'dt_s': dt, 'ade_cm': float(100 * np.linalg.norm(err, axis=-1).mean()),
             'lat065_abs_p50_cm': float(100 * np.median(np.abs(lat))),
             'lat065_abs_p95_cm': float(100 * np.percentile(np.abs(lat), 95)),
             'lat065_frac_gt_10cm': float((np.abs(lat) > 0.10).mean()),
             'lat065_autocorr_1': float(np.corrcoef(lat[:-1], lat[1:])[0, 1])}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, err=err, run=run, t=t, s_traj=s, dt=dt, e_y=d['e_y'][idx].astype(np.float32))
    json.dump(stats, open(os.path.splitext(a.out)[0] + '.json', 'w'), indent=2)
    print('banco de errores (validación):', json.dumps(stats))


if __name__ == '__main__':
    main()
