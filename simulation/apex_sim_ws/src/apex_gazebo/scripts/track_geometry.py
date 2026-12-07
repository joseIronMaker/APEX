#!/usr/bin/env python3
"""
track_geometry.py — Geometría de la pista TMR 2026 (AutoModelCar) usada por APEX.

La pista real (no la del Rulebook TMR2025) se reconstruye a partir del esquema
oficial: un único circuito cerrado con un cruce, sobre una carpeta negra de
12 x 8 m. Se modela con el método "círculos + tangentes": cada curva es un arco
de circunferencia (radio de la línea central ~1.4 m, como el Rulebook) y entre
curvas consecutivas se toma la recta tangente común. Así el trazo es G1-continuo
y la curvatura analítica se conoce en todo punto (ground truth para métricas).

Convenciones (marco "world" de Gazebo):
  - Origen en el centro de la carpeta, X a la derecha del esquema, Y hacia arriba.
  - Línea central (la del medio) = referencia s. Carriles a ±0.20 m, líneas
    exteriores a ±0.40 m (ancho de carril 40 cm, Rulebook). Cinta de 5 cm.
  - Sentido "D" (el del muestreo): signo +1 = giro a la izquierda (CCW).

Uso:
  python3 track_geometry.py --out <dir>       # genera track.json + textura PNG
  python3 track_geometry.py --overlay <png>   # compara contra el esquema
"""

import argparse
import json
import math
import os

import numpy as np

# ---------------------------------------------------------------------------
# Parámetros de la pista
# ---------------------------------------------------------------------------
MAT_W = 12.0            # m (Rulebook: carpeta de 12 x 8 m)
MAT_H = 8.0
LANE_W = 0.40           # m, ancho de carril (Rulebook)
LINE_W = 0.05           # m, ancho de la cinta blanca (medido en fotos: ~5 cm)
R_STD = 1.40            # m, radio de la línea central en curvas estándar
R_DIP = 1.10            # m, radio en la "ola" superior (más cerrada en el esquema)

# Escala del esquema: el borde de la carpeta va de x=10..214 px y y=6..143 px
# (204 x 137 px  ->  12 x 8 m  =>  ~17.05 px/m; líneas separadas 7 px = 0.41 m).
PX_PER_M = 17.05
PX_ORIGIN = (112.0, 74.5)   # centro de la carpeta en el esquema (px)

# Circunferencias en el orden de recorrido del sentido D.
# (cx_px, cy_px, radio_m, giro)  giro: +1 izquierda (CCW), -1 derecha (CW)
CIRCLES_PX = [
    (70.6, 74.6, R_STD, +1),    # C1  lazo "o" (270°)
    (101.0, 121.3, R_STD, -1),  # C2  inicio diagonal inferior
    (158.0, 108.2, R_STD, +1),  # C3  fin diagonal inferior
    (171.25, 108.25, R_STD, +1),  # C4  lóbulo inferior derecho
    (135.5, 65.5, R_STD, -1),   # C5  lóbulo central
    (181.0, 44.5, R_STD, +1),   # C6  lóbulo superior derecho
    (106.5, 40.2, R_DIP, +1),   # C7  ola superior (bajada)
    (77.0, 16.6, R_DIP, -1),    # C8  ola superior (fondo)
    (44.3, 45.3, R_STD, +1),    # C9  esquina superior izquierda
    (44.3, 105.5, R_STD, +1),   # C10 esquina inferior izquierda
    (69.7, 105.5, R_STD, +1),   # C11 esquina inferior (sube al cruce)
]


def px_to_world(x_px, y_px):
    return ((x_px - PX_ORIGIN[0]) / PX_PER_M, (PX_ORIGIN[1] - y_px) / PX_PER_M)


def world_to_px(x, y):
    return (x * PX_PER_M + PX_ORIGIN[0], PX_ORIGIN[1] - y * PX_PER_M)


def _circles_world():
    out = []
    for cx, cy, r, s in CIRCLES_PX:
        wx, wy = px_to_world(cx, cy)
        out.append((np.array([wx, wy]), r, s))
    return out


def _tangent(c1, r1, s1, c2, r2, s2):
    """Recta tangente común que sale del círculo 1 (giro s1) y entra al 2 (s2).

    Para el punto p de la trayectoria sobre un círculo con giro s y dirección t,
    el centro es c = p + r*s*n, con n = rot90(t). Entonces
    c2 - c1 = L t + k n, con k = r2 s2 - r1 s1  ->  t = (c2-c1)/(L + i k).
    """
    D = c2 - c1
    k = r2 * s2 - r1 * s1
    d2 = float(D @ D)
    if d2 <= k * k:
        raise ValueError(f"Circulos sin tangente: |D|={math.sqrt(d2):.3f} k={k:.3f}")
    L = math.sqrt(d2 - k * k)
    t = complex(D[0], D[1]) / complex(L, k)
    t = np.array([t.real, t.imag])
    n = np.array([-t[1], t[0]])
    p1 = c1 - r1 * s1 * n
    p2 = c2 - r2 * s2 * n
    return p1, p2, t, L


def build_centerline(ds=0.01):
    """Devuelve dict con s, x, y, yaw, kappa muestreados cada ds (m)."""
    circles = _circles_world()
    n = len(circles)
    tangents = [_tangent(*circles[i], *circles[(i + 1) % n]) for i in range(n)]

    xs, ys, yaws, ks = [], [], [], []

    def emit_line(p_a, p_b, t):
        L = float(np.linalg.norm(p_b - p_a))
        m = max(1, int(round(L / ds)))
        yaw = math.atan2(t[1], t[0])
        for j in range(m):
            p = p_a + (p_b - p_a) * (j / m)
            xs.append(p[0]); ys.append(p[1]); yaws.append(yaw); ks.append(0.0)

    def emit_arc(c, r, s, p_in, p_out):
        a0 = math.atan2(p_in[1] - c[1], p_in[0] - c[0])
        a1 = math.atan2(p_out[1] - c[1], p_out[0] - c[0])
        sweep = (a1 - a0) * s % (2 * math.pi)       # siempre en el sentido del giro
        m = max(1, int(round(r * sweep / ds)))
        for j in range(m):
            a = a0 + s * sweep * (j / m)
            xs.append(c[0] + r * math.cos(a)); ys.append(c[1] + r * math.sin(a))
            yaws.append(a + s * math.pi / 2); ks.append(s / r)
        return sweep

    sweeps = []
    for i in range(n):
        c, r, s = circles[i]
        p_in = tangents[i - 1][1]       # llegada desde la tangente anterior
        p_out = tangents[i][0]          # salida hacia la siguiente tangente
        sweeps.append(emit_arc(c, r, s, p_in, p_out))
        p1, p2, t, _ = tangents[i]
        emit_line(p1, p2, t)

    x = np.array(xs); y = np.array(ys)
    yaw = np.unwrap(np.array(yaws)); kappa = np.array(ks)
    seg = np.hypot(np.diff(x, append=x[0]), np.diff(y, append=y[0]))
    s = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
    total_turn = math.degrees(sum(sw * c[2] for sw, c in zip(sweeps, circles)))
    return {"s": s, "x": x, "y": y, "yaw": yaw, "kappa": kappa,
            "length": float(seg.sum()), "total_turn_deg": total_turn,
            "sweeps_deg": [math.degrees(v) for v in sweeps]}


def offset(cl, d):
    """Curva paralela a distancia d (positivo = izquierda del sentido D)."""
    nx = -np.sin(cl["yaw"]); ny = np.cos(cl["yaw"])
    return cl["x"] + d * nx, cl["y"] + d * ny


def find_crossings(cl, min_sep=3.0):
    """Auto-intersecciones de la línea central (índices i<j de ambos tramos)."""
    x, y, s = cl["x"], cl["y"], cl["s"]
    P = np.stack([x, y], 1)
    step = 5
    idx = np.arange(0, len(x), step)
    out = []
    for a in range(len(idx) - 1):
        i0, i1 = idx[a], idx[a + 1]
        A, B = P[i0], P[i1]
        for b in range(a + 2, len(idx) - 1):
            j0, j1 = idx[b], idx[b + 1]
            if abs(s[j0] - s[i0]) < min_sep or cl["length"] - abs(s[j0] - s[i0]) < min_sep:
                continue
            C, Dp = P[j0], P[j1]
            den = (B[0]-A[0])*(Dp[1]-C[1]) - (B[1]-A[1])*(Dp[0]-C[0])
            if abs(den) < 1e-12:
                continue
            u = ((C[0]-A[0])*(Dp[1]-C[1]) - (C[1]-A[1])*(Dp[0]-C[0])) / den
            v = ((C[0]-A[0])*(B[1]-A[1]) - (C[1]-A[1])*(B[0]-A[0])) / den
            if 0 <= u <= 1 and 0 <= v <= 1:
                out.append((int(i0), int(j0), (A + u * (B - A)).tolist()))
    return out


def min_turn_radius_of_lines(cl):
    k = np.abs(cl["kappa"][cl["kappa"] != 0])
    r_c = 1.0 / k.max()
    return r_c - LANE_W, r_c + LANE_W


# ---------------------------------------------------------------------------
# Render de la textura (vista superior de la carpeta)
# ---------------------------------------------------------------------------
def render_texture(cl, path, m_per_px=0.0025, seed=7):
    import cv2
    W = int(round(MAT_W / m_per_px)); H = int(round(MAT_H / m_per_px))
    SH = 4                                  # sub-pixel shift para antialias

    def to_px(xw, yw):
        u = (xw + MAT_W / 2) / m_per_px
        v = (MAT_H / 2 - yw) / m_per_px
        return np.round(np.stack([u, v], 1) * (1 << SH)).astype(np.int32)

    lines = np.zeros((H, W), np.uint8)
    thick = max(1, int(round(LINE_W / m_per_px)))
    for d in (-LANE_W, 0.0, LANE_W):
        ox, oy = offset(cl, d)
        pts = to_px(ox, oy)
        cv2.polylines(lines, [pts], True, 255, thick, cv2.LINE_AA, SH)

    # Cruces: dentro de la caja (intersección de ambas calzadas) no hay líneas,
    # sólo queda el contorno que forman las líneas exteriores (como el esquema).
    road_half = LANE_W - LINE_W / 2
    win = int(round(2.0 / 0.01))
    for i, j, _ in find_crossings(cl):
        masks = []
        for k0 in (i, j):
            sl = np.arange(k0 - win, k0 + win) % len(cl["x"])
            pts = to_px(cl["x"][sl], cl["y"][sl])
            m = np.zeros((H, W), np.uint8)
            cv2.polylines(m, [pts], False, 255, int(round(2 * road_half / m_per_px)),
                          cv2.LINE_8, SH)
            masks.append(m)
        lines[(masks[0] > 0) & (masks[1] > 0)] = 0

    # Carpeta plástica negra con leve variación de brillo (arrugas / reflejo).
    rng = np.random.default_rng(seed)
    low = cv2.resize(rng.normal(0, 1, (H // 200 + 2, W // 200 + 2)).astype(np.float32),
                     (W, H), interpolation=cv2.INTER_CUBIC)
    base = 28.0 + 6.0 * low
    tape = 235.0
    a = lines.astype(np.float32) / 255.0
    img = base * (1 - a) + tape * a
    img = np.clip(img, 0, 255).astype(np.uint8)   # el ruido fino lo agrega la cámara
    cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    return W, H


def overlay_on_schematic(cl, schematic_path, out_path, scale=6):
    import cv2
    im = cv2.imread(schematic_path)
    big = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    colors = {-LANE_W: (0, 0, 255), 0.0: (0, 160, 0), LANE_W: (255, 0, 0)}
    for d, col in colors.items():
        ox, oy = offset(cl, d)
        u, v = world_to_px(ox, oy)
        pts = np.round(np.stack([u, v], 1) * scale).astype(np.int32)
        cv2.polylines(big, [pts], True, col, 2, cv2.LINE_AA)
    cv2.imwrite(out_path, big)


def export_json(cl, path, ds_out=0.02):
    step = max(1, int(round(ds_out / 0.01)))
    data = {
        "frame": "world", "mat_size_m": [MAT_W, MAT_H],
        "lane_width_m": LANE_W, "line_width_m": LINE_W,
        "length_m": cl["length"], "total_turn_deg": cl["total_turn_deg"],
        "crossings": [c[2] for c in find_crossings(cl)],
        "lanes": {"left_of_D": LANE_W / 2, "right_of_D": -LANE_W / 2},
        "centerline": {k: np.round(cl[k][::step], 5).tolist()
                       for k in ("s", "x", "y", "yaw", "kappa")},
    }
    with open(path, "w") as f:
        json.dump(data, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="directorio de salida (track.json + textura)")
    ap.add_argument("--overlay", help="esquema PNG/JPG para comparar")
    ap.add_argument("--overlay-out", default="overlay.png")
    ap.add_argument("--m-per-px", type=float, default=0.0025)
    a = ap.parse_args()

    cl = build_centerline()
    r_in, r_out = min_turn_radius_of_lines(cl)
    print(f"longitud linea central: {cl['length']:.2f} m  | giro total: "
          f"{cl['total_turn_deg']:.1f} deg | radio min. linea interior {r_in:.2f} m")
    print("arcos (deg):", [round(v, 1) for v in cl["sweeps_deg"]])
    print("cruces:", [[round(v, 3) for v in c[2]] for c in find_crossings(cl)])
    print(f"bbox x [{cl['x'].min():.2f},{cl['x'].max():.2f}]  y [{cl['y'].min():.2f},{cl['y'].max():.2f}]")
    if a.overlay:
        overlay_on_schematic(cl, a.overlay, a.overlay_out)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        export_json(cl, os.path.join(a.out, "track.json"))
        W, H = render_texture(cl, os.path.join(a.out, "track_tmr2026.png"), a.m_per_px)
        print(f"textura {W}x{H} px ({a.m_per_px*1000:.1f} mm/px)")


if __name__ == "__main__":
    main()
