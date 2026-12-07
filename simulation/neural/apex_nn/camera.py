"""
camera.py — Preprocesamiento idéntico al del robot y geometría métrica de la vista de pájaro.

Preprocesamiento (lane_detection_dl/unet_inference_node.py e image_subscriber_dl.cpp):
  frame → resize 320×240 → warpPerspective (persp_* por defecto) → HLS canal L →
  CLAHE(3.0, 8×8) → resize 128×128 → /255.

Geometría: con el modelo pinhole de la cámara simulada (pose y FOV de apex_params.yaml)
se obtiene la homografía entre píxeles de la vista de pájaro y el piso en el marco del
vehículo (base_footprint: centro del eje trasero, x adelante, y izquierda).
"""
import math

import cv2
import numpy as np

PROC_W, PROC_H = 320, 240
NET = 128
PERSP = dict(top_left_pct=16, top_right_pct=84, top_y_pct=80,
             bot_left_pct=0, bot_right_pct=100, bot_y_pct=95)

# Cámara (apex_params.yaml): x respecto al eje trasero, altura del centro óptico,
# inclinación hacia abajo y FOV horizontal en el modo 640×480.
CAM_X, CAM_Y, CAM_Z, CAM_PITCH, HFOV, IMG_W, IMG_H = 0.150, 0.0, 0.1925, 0.020, 1.135, 640, 480


def perspective_matrices(p=PERSP, w=PROC_W, h=PROC_H):
    tl, tr, ty = w * p['top_left_pct'] / 100, w * p['top_right_pct'] / 100, h * p['top_y_pct'] / 100
    bl, br, by = w * p['bot_left_pct'] / 100, w * p['bot_right_pct'] / 100, h * p['bot_y_pct'] / 100
    src = np.float32([[tl, ty], [tr, ty], [bl, by], [br, by]])
    dst = np.float32([[bl, 0], [br, 0], [bl, h], [br, h]])
    return cv2.getPerspectiveTransform(src, dst), cv2.getPerspectiveTransform(dst, src)


M_BE, M_BE_INV = perspective_matrices()
_CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))


def to_proc(frame_bgr):
    return cv2.resize(frame_bgr, (PROC_W, PROC_H))


def birdeye(proc_bgr):
    return cv2.warpPerspective(proc_bgr, M_BE, (PROC_W, PROC_H))


def net_input_from_proc(proc_bgr):
    """320×240 BGR → 128×128 uint8 (L con CLAHE), igual que el robot."""
    be = birdeye(proc_bgr)
    L = cv2.cvtColor(be, cv2.COLOR_BGR2HLS)[:, :, 1]
    return cv2.resize(_CLAHE.apply(L), (NET, NET))


def net_input(frame_bgr):
    return net_input_from_proc(to_proc(frame_bgr))


# ---------------------------------------------------------------- geometría métrica
def _intrinsics():
    f = (IMG_W / 2) / math.tan(HFOV / 2)
    return f, (IMG_W - 1) / 2, (IMG_H - 1) / 2


def proc_to_ground(u, v):
    """Píxel de la imagen 320×240 → punto en el piso (x, y) del marco del vehículo."""
    f, cx, cy = _intrinsics()
    u640, v640 = 2 * np.asarray(u, float) + 0.5, 2 * np.asarray(v, float) + 0.5
    # rayo en el marco de la cámara (x adelante, y izquierda, z arriba)
    d = np.stack([np.ones_like(u640), -(u640 - cx) / f, -(v640 - cy) / f], -1)
    c, s = math.cos(CAM_PITCH), math.sin(CAM_PITCH)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])      # rotación por pitch (nariz abajo)
    d = d @ R.T
    t = -CAM_Z / d[..., 2]
    return CAM_X + t * d[..., 0], CAM_Y + t * d[..., 1]


def _fit_homography():
    """Homografía exacta (el piso es un plano): bird-eye 320×240 ↔ piso (m)."""
    us, vs = np.meshgrid(np.linspace(0, PROC_W - 1, 9), np.linspace(0, PROC_H - 1, 7))
    be = np.stack([us.ravel(), vs.ravel()], -1).astype(np.float32)
    proc = cv2.perspectiveTransform(be[None], M_BE_INV)[0]
    gx, gy = proc_to_ground(proc[:, 0], proc[:, 1])
    g = np.stack([gx, gy], -1).astype(np.float32)
    H, _ = cv2.findHomography(be, g)
    Hi, _ = cv2.findHomography(g, be)
    return H, Hi


H_BE2G, H_G2BE = _fit_homography()


def be_to_ground(u, v):
    p = cv2.perspectiveTransform(np.stack([u, v], -1).astype(np.float32).reshape(1, -1, 2), H_BE2G)[0]
    return p[:, 0], p[:, 1]


def ground_to_be(x, y):
    p = cv2.perspectiveTransform(np.stack([x, y], -1).astype(np.float32).reshape(1, -1, 2), H_G2BE)[0]
    return p[:, 0], p[:, 1]


def be_footprint():
    """Extensión de la vista de pájaro en el piso: (x_min, x_max, ancho)."""
    xb, yb = be_to_ground(np.array([0, PROC_W - 1, 0, PROC_W - 1.0]), np.array([PROC_H - 1, PROC_H - 1, 0, 0.0]))
    return float(xb[:2].mean()), float(xb[2:].mean()), float(abs(yb[0] - yb[1]))
