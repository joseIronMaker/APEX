#!/usr/bin/env python3
"""
plot_runs.py — Figuras y tabla comparativa de corridas de lane_metrics.py.

    plot_runs.py --track config/track.json --out fig.png RUN_DIR [RUN_DIR ...]

Cada RUN_DIR contiene samples.csv y summary.json. Genera:
  * una fila por corrida: trayectoria real sobre la pista coloreada por |e_y| y
    e_y contra el avance (con los umbrales de salida parcial del reglamento);
  * una tabla en Markdown (stdout) con las métricas principales.
"""
import argparse
import csv
import json
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def load(run):
    rows = list(csv.DictReader(open(os.path.join(run, 'samples.csv'))))
    col = {k: np.array([float(r[k]) for r in rows]) for k in ('x', 'y', 'progress', 'e_y')}
    summ = json.load(open(os.path.join(run, 'summary.json')))
    return col, summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--track', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('runs', nargs='+')
    a = ap.parse_args()

    tr = json.load(open(a.track)); cl = tr['centerline']
    cx, cy, cyaw = (np.array(cl[k]) for k in ('x', 'y', 'yaw'))
    n = len(a.runs)
    fig, axes = plt.subplots(n, 2, figsize=(15, 4.6 * n), squeeze=False,
                             gridspec_kw={'width_ratios': [1.35, 1]})
    print('| corrida | sentido | vuelta (s) | v media (m/s) | e_y RMS (cm) | e_y máx (cm) '
          '| e_y medio (cm) | e_ψ RMS (°) | salidas parc./tot. | tiempo fuera (s) |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for k, run in enumerate(a.runs):
        c, s = load(run)
        ax = axes[k][0]
        for d in (-tr['lane_width_m'], 0, tr['lane_width_m']):
            ax.plot(cx - d * np.sin(cyaw), cy + d * np.cos(cyaw), color='0.35', lw=0.6)
        sc = ax.scatter(c['x'], c['y'], c=100 * np.abs(c['e_y']), s=2, cmap='turbo',
                        vmin=0, vmax=12)
        fig.colorbar(sc, ax=ax, label='|e_y| (cm)')
        ax.set_aspect('equal'); ax.set_title(f"{s.get('label', run)} — {s['direction'].upper()}")
        ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
        ax2 = axes[k][1]
        ax2.plot(c['progress'], 100 * c['e_y'], lw=0.8)
        th = 100 * s['thresholds_m']['partial']
        for v in (th, -th):
            ax2.axhline(v, color='r', ls='--', lw=0.8)
        ax2.set_xlabel('avance sobre la pista (m)'); ax2.set_ylabel('e_y (cm)  (+ = izquierda)')
        ax2.grid(alpha=0.3)
        print(f"| {s.get('label', run)} | {s['direction'].upper()} | {s['time_s']:.1f} | "
              f"{s['v_mean']:.3f} | {100 * s['ey_rms']:.1f} | {100 * s['ey_max']:.1f} | "
              f"{100 * s['ey_mean']:+.1f} | {math.degrees(s['epsi_rms']):.1f} | "
              f"{s['partial_exits']}/{s['total_exits']} | {s['time_out_of_lane_s']:.1f} |")
    plt.tight_layout(); plt.savefig(a.out, dpi=90)


if __name__ == '__main__':
    main()
