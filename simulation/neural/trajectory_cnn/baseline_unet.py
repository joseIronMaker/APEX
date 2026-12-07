"""
baseline_unet.py — Método actual del robot como referencia para la trayectoria.

U-Net v4.1 → máscara (líneas izquierda/derecha) → centroides por fila → polinomio de grado 2
por línea en la imagen 320×240 (mask_to_polynomials de lane_detection_dl) → centro del
carril = promedio de ambas líneas o una línea ± lane_width_px/2 (como image_subscriber_dl)
→ curva al piso con la homografía de la vista de pájaro → N puntos a las mismas
distancias de arco que la etiqueta, medidos desde el punto de la curva más cercano al
eje trasero.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from apex_nn import camera as C  # noqa: E402

LANE_W_PX = 235.0
ROWS = np.arange(-700, 1101, 4, dtype=np.float64)     # filas de la vista de pájaro (extrapolación)


def mask_to_polys(mask):
    """Igual que birdeye.mask_to_polynomials: devuelve {1: poly, 2: poly} en px 320×240."""
    sx, sy = C.PROC_W / mask.shape[1], C.PROC_H / mask.shape[0]
    out = {}
    for cls in (1, 2):
        ys, xs = np.where(mask == cls)
        if len(ys) < 30:
            continue
        rows = np.unique(ys)
        if len(rows) < 10:
            continue
        cr = rows * sy
        cc = np.array([xs[ys == r].mean() for r in rows]) * sx
        out[cls] = np.polyfit(cr, cc, 2)
    return out


def polys_to_traj(polys, s_traj):
    if not polys:
        return None
    if 1 in polys and 2 in polys:
        col = (np.polyval(polys[1], ROWS) + np.polyval(polys[2], ROWS)) / 2
    elif 1 in polys:
        col = np.polyval(polys[1], ROWS) + LANE_W_PX / 2
    else:
        col = np.polyval(polys[2], ROWS) - LANE_W_PX / 2
    gx, gy = C.be_to_ground(col, ROWS)
    gx, gy = gx[::-1].astype(np.float64), gy[::-1].astype(np.float64)   # de cerca a lejos
    seg = np.hypot(np.diff(gx), np.diff(gy))
    s = np.concatenate([[0], np.cumsum(seg)])
    i0 = int(np.argmin(gx ** 2 + gy ** 2))
    sq = s[i0] + np.asarray(s_traj)
    return np.stack([np.interp(sq, s, gx), np.interp(sq, s, gy)], -1)


@torch.no_grad()
def run(imgs, s_traj, unet, device='cuda', bs=256):
    unet.eval()
    preds = np.full((len(imgs), len(s_traj), 2), np.nan, np.float32)
    n_lines = np.zeros(len(imgs), int)
    for i in range(0, len(imgs), bs):
        x = torch.as_tensor(imgs[i:i + bs], device=device).float().div(255).unsqueeze(1)
        masks = unet(x).argmax(1).cpu().numpy().astype(np.uint8)
        for j, m in enumerate(masks):
            polys = mask_to_polys(m)
            n_lines[i + j] = len(polys)
            tr = polys_to_traj(polys, s_traj)
            if tr is not None:
                preds[i + j] = tr
    return preds, n_lines
