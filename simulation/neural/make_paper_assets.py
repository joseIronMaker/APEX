#!/usr/bin/env python3
"""
make_paper_assets.py — Resultados (JSON/CSV) → tablas LaTeX, figuras y macros del artículo.

  make_paper_assets.py --nn simulation/neural --paper simulation/paper
"""
import argparse
import csv
import glob
import json
import math
import os
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from apex_nn import geometry as G  # noqa: E402

plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'legend.fontsize': 6.5, 'figure.dpi': 150,
                     'font.family': 'serif'})
COL1 = 3.45   # ancho de columna IEEE (in)


def f1(x):
    return '—' if x is None or (isinstance(x, float) and not math.isfinite(x)) else '%.1f' % x


def f2(x):
    return '—' if x is None or (isinstance(x, float) and not math.isfinite(x)) else '%.2f' % x


class Macros:
    def __init__(self):
        self.d = {}

    def __setitem__(self, k, v):
        self.d[k] = v

    def write(self, path):
        with open(path, 'w') as f:
            for k, v in self.d.items():
                f.write('\\newcommand{\\%s}{%s}\n' % (k, v))


# ---------------------------------------------------------------------- trayectoria
def trajectory(nn, paper, M):
    res = json.load(open(os.path.join(nn, '..', 'results', 'neural', 'trajectory', 'trajectory_results.json')))
    rows = res['rows']
    short = {'Carril recto (sin red)': 'Carril recto (sin red)',
             'U-Net v4.1 original + polinomio': 'U-Net original + polinomio',
             'U-Net ajustada a sim. + polinomio': 'U-Net ajustada + polinomio$^\\dagger$',
             'CNN desde cero': 'CNN desde cero',
             'CNN, codificador U-Net congelado': 'CNN, cod.\\ congelado',
             'CNN, codificador U-Net ajustado (propuesta)': '\\textbf{CNN, cod.\\ ajustado}'}
    lines = ['\\begin{table}[t]', '\\centering', '\\caption{Trayectoria local en el conjunto de prueba (%d imágenes de recorridos no vistos). Errores en cm.}' % res['n_test'],
             '\\label{tab:traj}', '\\setlength{\\tabcolsep}{3pt}', '\\begin{tabular}{lcccccc}', '\\toprule',
             'Método & Cob. & ADE & FDE & Recta & Curva & 1 línea \\\\', '\\midrule']
    for r in rows:
        lines.append('%s & %s & %s & %s & %s & %s & %s \\\\' % (
            short.get(r['método'], r['método']), '%.0f\\,\\%%' % r['cobertura_pct'], f2(r['ADE_cm']), f2(r['FDE_cm']),
            f2(r['ADE_recta_cm']), f2(r['ADE_curva_cm']), f2(r['ADE_1linea_cm'])))
    lines += ['\\bottomrule', '\\end{tabular}', '\\\\[2pt]\\parbox{\\columnwidth}{\\scriptsize Cob.: fracción de imágenes con estimación. '
              '$^\\dagger$Método actual del robot con la U-Net reentrenada con las mismas imágenes simuladas. '
              'Recta/curva: $|\\kappa|<0.2$ / $\\ge0.2$~m$^{-1}$. 1 línea: solo una línea del carril visible (%.0f\\,\\%% de la prueba).}' % (
                  100 * res['visible_lines_frac']['1']), '\\end{table}']
    open(os.path.join(paper, 'tab_traj.tex'), 'w').write('\n'.join(lines) + '\n')
    by = {r['método']: r for r in rows}
    prop = by.get('CNN, codificador U-Net ajustado (propuesta)')
    base = by.get('U-Net ajustada a sim. + polinomio')
    orig = by.get('U-Net v4.1 original + polinomio')
    if prop:
        M['ADEcnn'], M['FDEcnn'] = f2(prop['ADE_cm']), f2(prop['FDE_cm'])
        M['LatCNNgpu'] = f2(prop.get('latency_ms_gpu', float('nan')))
        M['LatCNNcpu'] = f1(prop.get('latency_ms_cpu', float('nan')))
        M['ParamsCNN'] = '%.2f~M' % (prop.get('params_total', 0) / 1e6)
        M['ADEcnnOne'] = f2(prop['ADE_1linea_cm'])
        M['ADEcnnCurve'] = f2(prop['ADE_curva_cm'])
    if base:
        M['ADEpoly'], M['FDEpoly'] = f2(base['ADE_cm']), f2(base['FDE_cm'])
        M['CovPoly'] = '%.1f' % base['cobertura_pct']
        M['ADEpolyOne'] = f2(base['ADE_1linea_cm'])
        M['ADEpolyCurve'] = f2(base['ADE_curva_cm'])
        M['LatPolyGpu'] = f2(base.get('latency_ms_gpu', float('nan')))
        if prop:
            M['ADEreduction'] = '%.0f' % (100 * (1 - prop['ADE_comun_cm'] / base['ADE_comun_cm']))
            M['FDEreduction'] = '%.0f' % (100 * (1 - prop['FDE_cm'] / base['FDE_cm']))
    if orig:
        M['ADEorig'], M['CovOrig'] = f2(orig['ADE_cm']), '%.1f' % orig['cobertura_pct']
    for key, name in (('scratch', 'CNN desde cero'), ('frozen', 'CNN, codificador U-Net congelado')):
        if name in by:
            M['ADE' + key] = f2(by[name]['ADE_cm'])
    M['FracOneLine'] = '%.0f' % (100 * res['visible_lines_frac']['1'])
    M['FracZeroLine'] = '%.1f' % (100 * res['visible_lines_frac']['0'])
    M['SigmaCorr'] = '%.2f' % res.get('sigma_error_corr', float('nan'))
    M['NtestImg'] = '%d' % res['n_test']
    pn = res.get('perception_noise_model', {})
    if pn:
        M['NoiseOffset'] = '%.1f' % (100 * pn['offset_std_m'])
        M['NoiseResid'] = '%.1f' % (100 * pn['resid_std_m'])
    src = os.path.join(nn, '..', 'results', 'neural', 'trajectory')
    for fn in ('error_vs_s.pdf', 'calibration.pdf', 'examples.pdf'):
        if os.path.exists(os.path.join(src, fn)):
            shutil.copy(os.path.join(src, fn), os.path.join(paper, 'fig_' + fn))
    unet = os.path.join(nn, 'runs', 'unet_sim', 'result.json')
    if os.path.exists(unet):
        u = json.load(open(unet))
        M['MIoUorig'] = '%.3f' % u['original_test_miou'][0]
        M['MIoUsim'] = '%.3f' % u['finetuned_test_miou'][0]
    ntr = json.load(open(os.path.join(nn, 'runs', 'traj_finetune', 'result.json')))
    M['NtrainImg'] = '%d' % ntr['n_train']
    M['NvalImg'] = '%d' % ntr['n_val']
    # curva de aprendizaje de las 3 variantes
    fig, ax = plt.subplots(figsize=(COL1, 1.9))
    for var, lab in (('finetune', 'cod. ajustado'), ('frozen', 'cod. congelado'), ('scratch', 'desde cero')):
        p = os.path.join(nn, 'runs', 'traj_' + var, 'history.csv')
        if os.path.exists(p):
            h = list(csv.DictReader(open(p)))
            ax.plot([int(r['epoch']) for r in h], [float(r['val_ade_cm']) for r in h], label=lab)
    ax.set_xlabel('época'), ax.set_ylabel('ADE validación (cm)'), ax.grid(alpha=0.3), ax.legend()
    ax.set_yscale('log')
    fig.tight_layout(), fig.savefig(os.path.join(paper, 'fig_cnn_learning.pdf'))


# ---------------------------------------------------------------------- error de la CNN vs estado
def bank(nn, paper, M):
    b = np.load(os.path.join(nn, 'runs', 'traj_finetune', 'err_bank_val.npz'))
    ey, e, s = np.abs(b['e_y']), b['err'], b['s_traj']
    sg = np.sign(b['e_y'])
    j = int(np.argmin(np.abs(s - 0.65)))
    al = e[:, j, 1] * sg                          # >0: la CNN acerca el centro al vehículo (lo "recentra")
    edges = np.array([0, .02, .04, .06, .08, .10, .13, .16, .20, .30])
    mid, mean, p95, frac = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (ey >= lo) & (ey < hi)
        if m.sum() < 10:
            continue
        mid.append(100 * (lo + hi) / 2), mean.append(100 * al[m].mean())
        p95.append(100 * np.percentile(np.abs(e[m, j, 1]), 95)), frac.append(100 * (np.abs(e[m, j, 1]) > 0.10).mean())
    fig, ax = plt.subplots(figsize=(COL1, 1.9))
    ax.plot(mid, mean, 'o-', label='error medio hacia el vehículo')
    ax.plot(mid, p95, 's--', label='$|$error$|$ p95')
    ax.plot([0, 25], [0, 25], 'k:', lw=0.8, label='error = desplazamiento')
    ax.axvline(9.8, color='C3', lw=0.8, ls='-.', label='salida parcial')
    ax.set_xlabel('$|e_y|$ del vehículo (cm)'), ax.set_ylabel('error lateral a 0.65 m (cm)')
    ax.grid(alpha=0.3), ax.legend()
    fig.tight_layout(), fig.savefig(os.path.join(paper, 'fig_err_offset.pdf'))
    small, big = ey < 0.06, ey >= 0.10
    M['ErrSmallPninetyfive'] = '%.1f' % (100 * np.percentile(np.abs(e[small, j, 1]), 95))
    M['ErrBigPninetyfive'] = '%.0f' % (100 * np.percentile(np.abs(e[big, j, 1]), 95))
    M['ErrBigFrac'] = '%.0f' % (100 * (np.abs(e[big, j, 1]) > 0.10).mean())
    M['FracBig'] = '%.0f' % (100 * big.mean())
    far = ey >= 0.20
    if far.sum() >= 10:
        M['ErrFarMean'] = '%.0f' % (100 * al[far].mean())
        M['EyFarMean'] = '%.0f' % (100 * ey[far].mean())
    M['NbankImg'] = '%d' % len(ey)


# ---------------------------------------------------------------------- NARX
def narx(nn, paper, M):
    r = json.load(open(os.path.join(nn, 'runs', 'narx', 'result.json')))
    R = r['results']
    lines = ['\\begin{table}[t]', '\\centering',
             '\\caption{Identificación de la dinámica en recorridos no vistos (%d pasos de 50~ms, simulación libre).}' % r['n_test_steps'],
             '\\label{tab:narx}', '\\setlength{\\tabcolsep}{3pt}', '\\begin{tabular}{lccccc}', '\\toprule',
             '& \\multicolumn{2}{c}{RMSE libre} & \\multicolumn{2}{c}{FIT (\\%)} & Pos. 5~s \\\\',
             'Modelo & $v$ (cm/s) & $\\dot\\psi$ (rad/s) & $v$ & $\\dot\\psi$ & (cm) \\\\', '\\midrule']
    for name in ('cinemático', 'ARX', 'NARX'):
        x = R[name]
        nm = {'cinemático': 'Cinemático ideal', 'ARX': 'ARX lineal', 'NARX': '\\textbf{NARX}'}[name]
        lines.append('%s & %.2f & %.3f & %.1f & %.1f & %.1f \\\\' % (
            nm, 100 * x['rmse_v'], x['rmse_r'], x['fit_v_pct'], x['fit_r_pct'], 100 * x['pos_err_5s_mean_m']))
    lines += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    open(os.path.join(paper, 'tab_narx.tex'), 'w').write('\n'.join(lines) + '\n')
    M['FITnarxR'], M['FITarxR'], M['FITkinR'] = ('%.1f' % R[k]['fit_r_pct'] for k in ('NARX', 'ARX', 'cinemático'))
    M['FITnarxV'], M['FITarxV'], M['FITkinV'] = ('%.1f' % R[k]['fit_v_pct'] for k in ('NARX', 'ARX', 'cinemático'))
    M['PosNarx'], M['PosArx'], M['PosKin'] = ('%.1f' % (100 * R[k]['pos_err_5s_mean_m']) for k in ('NARX', 'ARX', 'cinemático'))
    M['ParamsNARX'] = '%d' % r['params']
    M['NARXtrainSteps'] = '%d' % r['n_train_steps']
    M['NARXtrainTime'] = '%.0f' % r['train_time_s']
    # figura: simulación libre de 20 s de un recorrido de prueba
    d = np.load(os.path.join(nn, 'runs', 'narx', 'test_sims.npz'))
    run = sorted({k.split('|')[0] for k in d.files if k.startswith('te_')})[0]
    t, y = d[run + '|t'], d[run + '|real']
    k0, k1 = 600, 1000
    fig, axs = plt.subplots(2, 1, figsize=(COL1, 2.6), sharex=True)
    for j, (ax, lab) in enumerate(zip(axs, ('$v$ (m/s)', '$\\dot\\psi$ (rad/s)'))):
        ax.plot(t[k0:k1] - t[k0], y[k0:k1, j], 'k', lw=1.2, label='Gazebo')
        for name, st in (('cinemático', ':'), ('ARX', '--'), ('NARX', '-')):
            ax.plot(t[k0:k1] - t[k0], d[run + '|' + name][k0:k1, j], st, lw=0.9, label=name)
        ax.set_ylabel(lab), ax.grid(alpha=0.3)
    axs[0].legend(ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.32))
    axs[1].set_xlabel('t (s)')
    fig.tight_layout(), fig.savefig(os.path.join(paper, 'fig_narx.pdf'))


# ---------------------------------------------------------------------- RL (simulador NARX)
def rl(nn, paper, M):
    r = json.load(open(os.path.join(nn, 'runs', 'rl', 'result.json')))
    E = r['eval_narx']
    names = [('PP (trayectoria verdadera)', 'Pure Pursuit, tray.\\ verdadera'),
             ('PP (trayectoria con ruido)', 'Pure Pursuit, tray.\\ con ruido'),
             ('Imitación (DAgger)', 'Imitación (DAgger)'), ('PPO', '\\textbf{PPO}')]
    lines = ['\\begin{table}[t]', '\\centering',
             '\\caption{Controladores en el simulador neuronal con aleatorización (16 vueltas por condición: 4 carriles/sentidos $\\times$ 4 arranques).}',
             '\\label{tab:rlnarx}', '\\setlength{\\tabcolsep}{2.5pt}', '\\begin{tabular}{llccccc}', '\\toprule',
             '$v_{max}$ & Controlador & $e_y$ RMS & $|e_y|$ máx & Sal./v. & Fallas & Vuelta \\\\',
             '(m/s) & & (cm) & (cm) & & & (s) \\\\', '\\midrule']
    for vm in ('0.25', '0.40'):
        key = 'v%s_aleatorizado' % vm
        for i, (k, lab) in enumerate(names):
            m = E[key][k]
            lines.append('%s & %s & %.2f & %.1f & %.2f & %d/%d & %.0f \\\\' % (
                vm if i == 0 else '', lab, m['ey_rms_cm'], m['ey_max_cm'], m['partial_exits_per_lap'],
                m['failures'], m['laps'], m['lap_time_s'] if math.isfinite(m['lap_time_s']) else float('nan')))
        if vm == '0.25':
            lines.append('\\midrule')
    lines += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    open(os.path.join(paper, 'tab_rlnarx.tex'), 'w').write('\n'.join(lines) + '\n')
    for vm in ('0.25', '0.40'):
        tag = 'A' if vm == '0.25' else 'B'
        for k, short in (('PPO', 'Ppo'), ('Imitación (DAgger)', 'Bc'), ('PP (trayectoria con ruido)', 'Pp')):
            M['RLnarx%s%s' % (short, tag)] = '%.2f' % E['v%s_aleatorizado' % vm][k]['ey_rms_cm']
    M['RLtrainMin'] = '%.0f' % (r['train_time_s'] / 60)
    h = list(csv.DictReader(open(os.path.join(nn, 'runs', 'rl', 'ppo_history.csv'))))
    M['RLsteps'] = '%.1f' % (int(h[-1]['steps']) / 1e6)
    t_ppo = float(h[-1]['time_s'])
    M['RLppoMin'] = '%.0f' % (t_ppo / 60)
    M['RLsimHours'] = '%.0f' % (int(h[-1]['steps']) * 0.05 / 3600)
    M['RLspeedup'] = '%.0f' % (int(h[-1]['steps']) * 0.05 / t_ppo)
    fig, ax = plt.subplots(figsize=(COL1, 1.9))
    st = np.array([int(x['steps']) for x in h]) / 1e6
    ret = np.array([float(x['ep_return']) for x in h])
    ax.plot(st, ret, 'C0')
    ax.set_xlabel('pasos de entrenamiento ($\\times10^6$)'), ax.set_ylabel('retorno por episodio', color='C0')
    ax2 = ax.twinx()
    ax2.plot(st, [float(x['abs_ey_cm']) for x in h], 'C3', lw=0.9)
    ax2.set_ylabel('$|e_y|$ medio (cm)', color='C3')
    ax.grid(alpha=0.3)
    fig.tight_layout(), fig.savefig(os.path.join(paper, 'fig_ppo.pdf'))


# ---------------------------------------------------------------------- Gazebo
PARTIAL, TOTAL = 0.098, 0.302


def run_metrics(d):
    """Métricas de una corrida de Gazebo desde samples.csv, con la misma regla para todas: se
    corta en la primera salida total (|e_y| > 30.2 cm) y la vuelta cuenta solo si se completa
    antes. Salidas parciales con histéresis de 1 cm, como lane_metrics."""
    rr = list(csv.DictReader(open(os.path.join(d, 'samples.csv'))))
    summ = json.load(open(os.path.join(d, 'summary.json')))
    L = summ.get('track_length_m', 53.62)
    t = np.array([float(x['t']) for x in rr]); prog = np.array([float(x['progress']) for x in rr])
    ey = np.array([float(x['e_y']) for x in rr]); ep = np.array([float(x['e_psi']) for x in rr])
    dc = np.array([float(x['delta_cmd']) for x in rr])
    bad = np.where(np.abs(ey) > TOTAL)[0]
    lap = np.where(prog >= L - 0.05)[0]          # samples.csv redondea el avance a mm
    k_fail = bad[0] if len(bad) else len(ey)
    k_lap = lap[0] if len(lap) else len(ey)
    done = k_lap < k_fail
    k = min(k_fail, k_lap + 1)
    ey_, ep_, t_, dc_ = ey[:k], ep[:k], t[:k], dc[:k]
    n_part, st = 0, 0
    for e in np.abs(ey_):
        if st == 0 and e > PARTIAL:
            n_part, st = n_part + 1, 1
        elif st == 1 and e < PARTIAL - 0.01:
            st = 0
    dd = np.diff(dc_) / np.maximum(np.diff(t_), 1e-3)
    return {'done': bool(done), 'fail_progress_m': None if done else float(prog[min(k_fail, len(prog) - 1)]),
            'lap_time_s': float(t_[-1] - t_[0]) if done else None,
            'ey_rms': float(np.sqrt(np.mean(ey_ ** 2))), 'ey_max': float(np.abs(ey_).max()),
            'epsi_rms_deg': float(np.degrees(np.sqrt(np.mean(ep_ ** 2)))), 'partial_exits': n_part,
            'delta_rate_rms': float(np.sqrt(np.mean(dd ** 2))) if len(dd) else float('nan'),
            'progress': prog[:k], 'e_y': ey_}


def gazebo(nn, paper, M):
    root = os.path.join(nn, '..', 'results', 'neural', 'gazebo')
    S = {}
    for p in glob.glob(os.path.join(root, '*', 'summary.json')):
        S[os.path.basename(os.path.dirname(p))] = run_metrics(os.path.dirname(p))
    for p in glob.glob(os.path.join(root + '_ablation', '*', 'summary.json')):
        S[os.path.basename(os.path.dirname(p))] = run_metrics(os.path.dirname(p))
    if not S:
        return
    json.dump({k: {kk: vv for kk, vv in v.items() if kk not in ('progress', 'e_y')} for k, v in S.items()},
              open(os.path.join(root, 'metrics_all.json'), 'w'), indent=2)
    ctrls = [('master', 'Actual (clásico + ley P)'), ('pp', 'CNN + Pure Pursuit'), ('bc', 'CNN + imitación'),
             ('ppo', '\\textbf{CNN + PPO}'), ('ppogt', 'PPO, tray.\\ verdadera$^\\ast$'),
             ('master_ideal', 'Actual, planta ideal$^\\ddagger$')]
    lines = ['\\begin{table*}[t]', '\\centering',
             '\\caption{Lazo cerrado en Gazebo con el modelo de actuadores: una vuelta por el carril derecho. '
             'Las métricas se calculan hasta completar la vuelta o hasta la primera salida total.}',
             '\\label{tab:gazebo}', '\\setlength{\\tabcolsep}{3.5pt}', '\\begin{tabular}{llcccccccc}', '\\toprule',
             '& & \\multicolumn{4}{c}{CCW (carril de 56.1~m)} & \\multicolumn{4}{c}{CW (carril de 51.1~m)} \\\\',
             '\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}',
             '$v_{max}$ & Controlador & $e_y$ RMS & $|e_y|$ máx & Parc. & Resultado & $e_y$ RMS & $|e_y|$ máx & Parc. & Resultado \\\\',
             '(m/s) & & (cm) & (cm) & & & (cm) & (cm) & & \\\\', '\\midrule']

    def cells(m):
        if m is None:
            return ['—'] * 4
        res = ('%.0f~s' % m['lap_time_s']) if m['done'] else ('sale a %.0f~m' % m['fail_progress_m'])
        return [f2(100 * m['ey_rms']), f1(100 * m['ey_max']), '%d' % m['partial_exits'], res]

    for vm in ('0.25', '0.40'):
        first = True
        for c, lab in ctrls:
            row = cells(S.get('%s_ccw_v%s' % (c, vm))) + cells(S.get('%s_cw_v%s' % (c, vm)))
            if all(x == '—' for x in row):
                continue
            lines.append('%s & %s & %s \\\\' % (vm if first else '', lab, ' & '.join(row)))
            first = False
        if vm == '0.25':
            lines.append('\\midrule')
    lines += ['\\bottomrule', '\\end{tabular}',
              '\\\\[2pt]\\parbox{\\textwidth}{\\scriptsize Resultado: tiempo de vuelta, o avance hasta la primera salida total '
              '($|e_y|>30.2$~cm). Parc.: salidas parciales ($|e_y|>9.8$~cm, una rueda sobre la línea). '
              '$^\\ast$Cota: la política recibe la trayectoria exacta (sin CNN). '
              '$^\\ddagger$Ablación: el mismo controlador sin el modelo de actuadores.}', '\\end{table*}']
    open(os.path.join(paper, 'tab_gazebo.tex'), 'w').write('\n'.join(lines) + '\n')
    for c in ('master', 'pp', 'bc', 'ppo', 'ppogt', 'master_ideal'):
        for vm, tag in (('0.25', 'A'), ('0.40', 'B')):
            ms = [S['%s_%s_v%s' % (c, d, vm)] for d in ('ccw', 'cw') if '%s_%s_v%s' % (c, d, vm) in S]
            if ms:
                key = c.replace('_', ' ').title().replace(' ', '')
                M['GZ%s%s' % (key, tag)] = '%.2f' % (100 * np.sqrt(np.mean([m['ey_rms'] ** 2 for m in ms])))
                M['GZdone%s%s' % (key, tag)] = '%d' % sum(m['done'] for m in ms)
                M['GZpart%s%s' % (key, tag)] = '%d' % sum(m['partial_exits'] for m in ms)
    # figura: e_y contra avance a 0.25 m/s (× = salida total)
    fig, axs = plt.subplots(2, 1, figsize=(COL1, 2.9), sharex=True)
    for ax, d in zip(axs, ('ccw', 'cw')):
        for c, lab, col in (('master', 'actual', 'C3'), ('pp', 'CNN+PP', 'C2'), ('ppo', 'CNN+PPO', 'C0')):
            m = S.get('%s_%s_v0.25' % (c, d))
            if m is None:
                continue
            ax.plot(m['progress'], 100 * m['e_y'], color=col, lw=0.8, label=lab)
            if not m['done']:
                ax.plot(m['progress'][-1], 100 * m['e_y'][-1], 'x', color=col, ms=7, mew=2)
        for v in (9.8, -9.8):
            ax.axhline(v, color='k', ls='--', lw=0.6)
        ax.set_ylim(-32, 32), ax.set_ylabel('$e_y$ (cm), %s' % d.upper()), ax.grid(alpha=0.3)
    axs[0].legend(ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.32))
    axs[1].set_xlabel('avance sobre la pista (m)')
    fig.tight_layout(), fig.savefig(os.path.join(paper, 'fig_gazebo_ey.pdf'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nn', default=HERE)
    ap.add_argument('--paper', default=os.path.join(HERE, '..', 'paper'))
    a = ap.parse_args()
    M = Macros()
    M['NrunsTrain'], M['NrunsTest'] = '8', '4'
    for fn in (trajectory, bank, narx, rl, gazebo):
        try:
            fn(a.nn, a.paper, M)
            print('ok', fn.__name__)
        except FileNotFoundError as e:
            print('falta', fn.__name__, e)
    old = os.path.join(a.paper, 'results_macros.tex')
    keep = {}
    if os.path.exists(old):                       # conserva macros escritas a mano (p. ej. el resumen)
        for line in open(old):
            if line.startswith('\\newcommand{\\AbstractText}'):
                keep['AbstractText'] = line
    M.write(old)
    with open(old, 'a') as f:
        f.write(keep.get('AbstractText', '\\newcommand{\\AbstractText}{[resumen pendiente]}\n'))
    print(json.dumps(M.d, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
