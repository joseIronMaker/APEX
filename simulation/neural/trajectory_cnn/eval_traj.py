#!/usr/bin/env python3
"""
eval_traj.py — Compara la CNN de trayectoria con el método actual del robot y otras referencias
en el conjunto de prueba (recorridos te_*), y genera tablas y figuras.

  eval_traj.py --data data/sim_v1 --runs runs --out results/trajectory
"""
import argparse
import json
import os
import sys
import time

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
import baseline_unet as BU  # noqa: E402
from apex_nn import camera as C  # noqa: E402
from model import TrajectoryCNN, load_unet  # noqa: E402

DEV = 'cuda'


def ade_fde(pred, y):
    e = np.linalg.norm(pred - y, axis=-1)
    return e


def latency_ms(fn, x, n=200):
    for _ in range(20):
        fn(x)
    if DEV == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn(x)
    if DEV == 'cuda':
        torch.cuda.synchronize()
    return 1e3 * (time.perf_counter() - t0) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--runs', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    te = dict(np.load(os.path.join(a.data, 'test.npz')))
    y, s = te['traj'], te['s_traj']
    n = len(y)
    # líneas visibles en la vista de pájaro (de la máscara verdadera)
    vis = np.stack([(te['mask'] == c).reshape(n, -1).sum(1) > 40 for c in (1, 2)], 1).sum(1)
    curv = np.abs(te['kappa'])
    methods, extra = {}, {}

    methods['Carril recto (sin red)'] = np.broadcast_to(np.stack([s, np.zeros_like(s)], -1), y.shape).copy()
    for name, path in (('U-Net v4.1 original + polinomio', None),
                       ('U-Net ajustada a sim. + polinomio', os.path.join(a.runs, 'unet_sim', 'unet_sim.pth'))):
        if path is not None and not os.path.exists(path):
            continue
        unet = (load_unet() if path is None else load_unet(path)).to(DEV).eval()
        t0 = time.perf_counter()
        pred, nl = BU.run(te['img'], s, unet, DEV)
        methods[name] = pred
        extra[name] = {'detected_lines_mean': float(nl.mean())}
        x1 = torch.as_tensor(te['img'][:1], device=DEV).float().div(255)[:, None]

        def pipe(x, unet=unet):
            with torch.no_grad():
                m = unet(x).argmax(1)[0].to(torch.uint8).cpu().numpy()
            BU.polys_to_traj(BU.mask_to_polys(m), s)
        extra[name]['latency_ms_gpu'] = latency_ms(pipe, x1, 100)

    for var, label in (('scratch', 'CNN desde cero'), ('frozen', 'CNN, codificador U-Net congelado'),
                       ('finetune', 'CNN, codificador U-Net ajustado (propuesta)')):
        d = os.path.join(a.runs, 'traj_' + var)
        if not os.path.exists(os.path.join(d, 'best.pt')):
            continue
        ck = torch.load(os.path.join(d, 'best.pt'), map_location=DEV, weights_only=False)
        m = TrajectoryCNN(ck['s_traj'], pretrained=False).to(DEV).eval()
        m.load_state_dict(ck['model'])
        P, S = [], []
        with torch.no_grad():
            for i in range(0, n, 512):
                p, ls = m(torch.as_tensor(te['img'][i:i + 512], device=DEV).float().div(255)[:, None])
                P.append(p.cpu().numpy()), S.append(ls.exp().cpu().numpy())
        methods[label] = np.concatenate(P)
        extra[label] = json.load(open(os.path.join(d, 'result.json')))
        extra[label]['sigma'] = np.concatenate(S)
        x1 = torch.as_tensor(te['img'][:1], device=DEV).float().div(255)[:, None]
        extra[label]['latency_ms_gpu'] = latency_ms(lambda x: m(x), x1)
        mc = m.to('cpu')
        extra[label]['latency_ms_cpu'] = latency_ms(lambda x: mc(x), x1.cpu(), 50) if DEV == 'cpu' else None
        with torch.no_grad():
            t0 = time.perf_counter()
            for _ in range(30):
                mc(x1.cpu())
            extra[label]['latency_ms_cpu'] = 1e3 * (time.perf_counter() - t0) / 30
        m.to(DEV)

    # ---------------------------------------------------------------- tabla
    rows = []
    ok_base = np.isfinite(methods.get('U-Net ajustada a sim. + polinomio', methods['Carril recto (sin red)'])).all((1, 2))
    for name, pred in methods.items():
        valid = np.isfinite(pred).all((1, 2))
        e = ade_fde(np.where(valid[:, None, None], pred, 0), y)
        r = {'método': name, 'cobertura_pct': 100 * valid.mean(),
             'ADE_cm': 100 * e[valid].mean(), 'FDE_cm': 100 * e[valid, -1].mean(),
             'ADE_p95_cm': 100 * np.percentile(e[valid].mean(1), 95),
             'ADE_comun_cm': 100 * e[valid & ok_base].mean(),
             'ADE_recta_cm': 100 * e[valid & (curv < 0.2)].mean(),
             'ADE_curva_cm': 100 * e[valid & (curv >= 0.2)].mean(),
             'ADE_2lineas_cm': 100 * e[valid & (vis == 2)].mean() if (valid & (vis == 2)).any() else np.nan,
             'ADE_1linea_cm': 100 * e[valid & (vis == 1)].mean() if (valid & (vis == 1)).any() else np.nan,
             'ADE_0lineas_cm': 100 * e[valid & (vis == 0)].mean() if (valid & (vis == 0)).any() else np.nan,
             'por_punto_cm': (100 * np.nanmean(np.where(valid[:, None], e, np.nan), 0)).tolist()}
        for k in ('latency_ms_gpu', 'latency_ms_cpu', 'params_total', 'params_trainable', 'best_epoch'):
            if name in extra and extra[name].get(k) is not None:
                r[k] = extra[name][k]
        rows.append(r)
    frac = {k: float((vis == k).mean()) for k in (0, 1, 2)}
    summary = {'n_test': int(n), 'test_runs': te['run_names'].tolist(), 'visible_lines_frac': frac,
               'curve_frac': float((curv >= 0.2).mean()), 'rows': rows}
    json.dump(summary, open(os.path.join(a.out, 'trajectory_results.json'), 'w'), indent=2, default=float)
    hdr = ('| Método | Cobertura | ADE | FDE | ADE p95 | recta | curva | 2 líneas | 1 línea | 0 líneas | GPU ms |\n'
           '|---|---|---|---|---|---|---|---|---|---|---|\n')
    md = hdr + ''.join('| %s | %.1f %% | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %s |\n' % (
        r['método'], r['cobertura_pct'], r['ADE_cm'], r['FDE_cm'], r['ADE_p95_cm'], r['ADE_recta_cm'],
        r['ADE_curva_cm'], r['ADE_2lineas_cm'], r['ADE_1linea_cm'], r['ADE_0lineas_cm'],
        '%.2f' % r['latency_ms_gpu'] if 'latency_ms_gpu' in r else '—') for r in rows)
    md += '\nMuestras de prueba: %d. Líneas visibles: 2 → %.1f %%, 1 → %.1f %%, 0 → %.1f %%. En curva: %.1f %%.\n' % (
        n, 100 * frac[2], 100 * frac[1], 100 * frac[0], 100 * summary['curve_frac'])
    open(os.path.join(a.out, 'trajectory_table.md'), 'w').write(md)
    print(md)

    # ---------------------------------------------------------------- figuras
    plt.rcParams.update({'font.size': 9})
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for r in rows:
        ax.plot(s, r['por_punto_cm'], marker='o', ms=3, label=r['método'])
    fp = C.be_footprint()
    ax.axvspan(fp[0], fp[1], color='0.85', zorder=0, label='zona visible')
    ax.set_xlabel('distancia de arco adelante (m)'), ax.set_ylabel('error medio (cm)')
    ax.grid(alpha=0.3), ax.legend(fontsize=6)
    fig.tight_layout(), fig.savefig(os.path.join(a.out, 'error_vs_s.pdf')), fig.savefig(os.path.join(a.out, 'error_vs_s.png'), dpi=150)

    prop = 'CNN, codificador U-Net ajustado (propuesta)'
    if prop in extra:
        sig = extra[prop]['sigma']
        e = ade_fde(methods[prop], y)
        fig, ax = plt.subplots(figsize=(3.4, 3.0))
        bins = np.quantile(sig.ravel(), np.linspace(0, 1, 11))
        idx = np.digitize(sig.ravel(), bins[1:-1])
        ax.plot([100 * sig.ravel()[idx == k].mean() for k in range(10)],
                [100 * np.sqrt(np.mean(e.ravel()[idx == k] ** 2) / 2) for k in range(10)], 'o-')
        lim = 100 * max(sig.max(), 0.01)
        ax.plot([0, lim], [0, lim], 'k--', lw=0.8)
        ax.set_xlabel('σ predicha (cm)'), ax.set_ylabel('error RMS por eje (cm)'), ax.grid(alpha=0.3)
        fig.tight_layout(), fig.savefig(os.path.join(a.out, 'calibration.pdf')), fig.savefig(os.path.join(a.out, 'calibration.png'), dpi=150)
        summary['sigma_error_corr'] = float(np.corrcoef(sig.mean(1), e.mean(1))[0, 1])
        # modelo de ruido de percepción para el simulador neuronal: error lateral por cuadro
        # = desplazamiento (en s = 0.65 m) + pendiente·(s − 0.65) + residuo ∝ (0.5 + s);
        # con un margen de 1.25 sobre lo medido
        lat = methods[prop][..., 1] - y[..., 1]
        A = np.stack([np.ones_like(s), s - 0.65], 1)
        coef, *_ = np.linalg.lstsq(A, lat.T, rcond=None)
        resid = lat - (A @ coef).T
        k = 1.25
        noise = (k * coef[0].std() / 1.118, k * coef[1].std(), k * resid.std() / (0.5 + s).mean())
        summary['perception_noise_model'] = {'offset_std_m': float(coef[0].std()), 'slope_std': float(coef[1].std()),
                                             'resid_std_m': float(resid.std()), 'obs_noise_for_rl': [float(v) for v in noise]}
        open(os.path.join(a.out, 'obs_noise.txt'), 'w').write('%.4f %.4f %.4f\n' % noise)
        json.dump(summary, open(os.path.join(a.out, 'trajectory_results.json'), 'w'), indent=2, default=float)

        # ejemplos: verdad, U-Net+polinomio y CNN
        base = methods.get('U-Net ajustada a sim. + polinomio')
        rng = np.random.default_rng(3)
        picks, titles = [], []
        for cond, tt in (((vis == 2) & (curv < 0.2), 'recta, 2 líneas'), ((vis == 2) & (curv >= 0.2), 'curva, 2 líneas'),
                         (vis == 1, 'una línea visible'), (vis == 0, 'sin líneas (cruce)')):
            ids = np.where(cond)[0]
            if len(ids):
                picks.append(int(rng.choice(ids))), titles.append(tt)
        # vista superior métrica (x adelante; izquierda del vehículo a la izquierda): la vista de pájaro
        # en su huella real sobre el piso y los 10 puntos (la mayoría fuera de la imagen)
        x0, x1, wdt = C.be_footprint()
        fig, axs = plt.subplots(1, len(picks), figsize=(7.0, 2.75), sharey=True)
        for ax, k, title in zip(np.atleast_1d(axs), picks, titles):
            im = cv2.resize(te['img'][k], (320, 240))
            ax.imshow(im, cmap='gray', vmin=0, vmax=255, extent=[-wdt / 2, wdt / 2, x0, x1], origin='upper')
            ax.add_patch(plt.Rectangle((-wdt / 2, x0), wdt, x1 - x0, fill=False, ec='0.4', lw=0.6))
            ax.plot(-y[k][:, 1], y[k][:, 0], 'o', mfc='none', mec='k', ms=5, label='verdad')
            if base is not None and np.isfinite(base[k]).all():
                ax.plot(-base[k][:, 1], base[k][:, 0], 'x', color='C3', ms=4, label='U-Net + polinomio')
            ax.plot(-methods[prop][k][:, 1], methods[prop][k][:, 0], '.', color='C0', ms=6, label='CNN propuesta')
            ax.plot(0, 0, '^', color='0.3', ms=6)
            ax.set_xlim(-0.35, 0.35), ax.set_ylim(-0.05, 1.2), ax.set_aspect('equal')
            ax.set_title(title, fontsize=7), ax.set_xlabel('$-y$ (m)', fontsize=7), ax.tick_params(labelsize=6)
            ax.grid(alpha=0.25)
        np.atleast_1d(axs)[0].set_ylabel('$x$ (m)', fontsize=7)
        np.atleast_1d(axs)[0].legend(fontsize=5.5, loc='upper left', framealpha=0.9)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, 'examples.pdf')), fig.savefig(os.path.join(a.out, 'examples.png'), dpi=150)


if __name__ == '__main__':
    main()
