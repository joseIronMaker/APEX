#!/usr/bin/env python3
"""
birdeye.py — Shared bird-eye transform utilities.
Replicates exactly the perspective transform from image_subscriber.cpp.
Used by auto_labeler_node.py and unet_inference_node.py.
"""

import cv2
import numpy as np

PROC_WIDTH = 320
PROC_HEIGHT = 240

# Default perspective params (must match image_subscriber.cpp defaults)
DEFAULT_PERSP = {
    'top_left_pct': 16,
    'top_right_pct': 84,
    'top_y_pct': 80,
    'bot_left_pct': 0,
    'bot_right_pct': 100,
    'bot_y_pct': 95,
}


def compute_perspective_matrices(persp=None, proc_w=PROC_WIDTH, proc_h=PROC_HEIGHT):
    """Compute forward (to bird-eye) and inverse perspective matrices.

    Replicates the exact C++ logic:
      Source = [(tl,ty), (tr,ty), (bl,by), (br,by)]
      Dest   = [(bl,0),  (br,0),  (bl,proc_h), (br,proc_h)]
    """
    p = persp or DEFAULT_PERSP
    tl = proc_w * p['top_left_pct'] / 100.0
    tr = proc_w * p['top_right_pct'] / 100.0
    ty = proc_h * p['top_y_pct'] / 100.0
    bl = proc_w * p['bot_left_pct'] / 100.0
    br = proc_w * p['bot_right_pct'] / 100.0
    by = proc_h * p['bot_y_pct'] / 100.0

    src = np.float32([[tl, ty], [tr, ty], [bl, by], [br, by]])
    dst = np.float32([[bl, 0], [br, 0], [bl, proc_h], [br, proc_h]])

    M = cv2.getPerspectiveTransform(src, dst)
    M_inv = cv2.getPerspectiveTransform(dst, src)
    return M, M_inv


def warp_to_birdeye(frame_320x240, M):
    """Apply perspective warp to get bird-eye view."""
    h, w = frame_320x240.shape[:2]
    return cv2.warpPerspective(frame_320x240, M, (w, h))


def birdeye_to_binary(birdeye_bgr):
    """Convert bird-eye BGR to binary edge image.

    Simplified version of the C++ Threshold() — uses CLAHE + adaptive threshold.
    Good enough for auto-labeling (only runs when lane_state == BOTH_LINES).
    """
    hls = cv2.cvtColor(birdeye_bgr, cv2.COLOR_BGR2HLS)
    L = hls[:, :, 1]

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    L_clahe = clahe.apply(L)

    binary = cv2.adaptiveThreshold(
        L_clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, blockSize=25, C=-8
    )

    # Clean up noise
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    return binary, L_clahe


def sliding_window_polyfit(binary, n_windows=9, margin=45, minpix=15):
    """Sliding window lane detection + polyfit.

    Returns (left_poly, right_poly, left_ok, right_ok).
    Polynomials: col = poly[0] + poly[1]*row + poly[2]*row^2
    """
    h, w = binary.shape

    # Histogram of bottom half to find lane bases
    hist = np.sum(binary[h // 2:, :], axis=0)
    mid = w // 2
    left_base = np.argmax(hist[:mid])
    right_base = mid + np.argmax(hist[mid:])

    # If bases are too close or too far, bad detection
    if right_base - left_base < w * 0.15:
        return None, None, False, False

    win_h = h // n_windows
    nonzero = binary.nonzero()
    nz_y, nz_x = nonzero[0], nonzero[1]

    left_current = left_base
    right_current = right_base
    left_inds = []
    right_inds = []

    for win in range(n_windows):
        y_lo = h - (win + 1) * win_h
        y_hi = h - win * win_h

        # Left window
        xl_lo = max(0, left_current - margin)
        xl_hi = min(w, left_current + margin)
        good_left = ((nz_y >= y_lo) & (nz_y < y_hi) &
                     (nz_x >= xl_lo) & (nz_x < xl_hi)).nonzero()[0]
        left_inds.append(good_left)
        if len(good_left) > minpix:
            left_current = int(np.mean(nz_x[good_left]))

        # Right window
        xr_lo = max(0, right_current - margin)
        xr_hi = min(w, right_current + margin)
        good_right = ((nz_y >= y_lo) & (nz_y < y_hi) &
                      (nz_x >= xr_lo) & (nz_x < xr_hi)).nonzero()[0]
        right_inds.append(good_right)
        if len(good_right) > minpix:
            right_current = int(np.mean(nz_x[good_right]))

    left_inds = np.concatenate(left_inds)
    right_inds = np.concatenate(right_inds)

    left_ok = len(left_inds) >= 50
    right_ok = len(right_inds) >= 50

    left_poly = None
    right_poly = None

    if left_ok:
        lx, ly = nz_x[left_inds], nz_y[left_inds]
        # poly: col = a + b*row + c*row^2
        coeffs = np.polyfit(ly, lx, 2)  # numpy: highest degree first
        left_poly = np.array([coeffs[2], coeffs[1], coeffs[0]])  # [a, b, c]

    if right_ok:
        rx, ry = nz_x[right_inds], nz_y[right_inds]
        coeffs = np.polyfit(ry, rx, 2)
        right_poly = np.array([coeffs[2], coeffs[1], coeffs[0]])

    return left_poly, right_poly, left_ok, right_ok


def poly_to_mask(left_poly, right_poly, h, w, thickness=7):
    """Generate segmentation mask from polynomials.

    Mask values: 0=background, 1=left_line, 2=right_line
    """
    mask = np.zeros((h, w), dtype=np.uint8)
    rows = np.arange(0, h)

    if left_poly is not None:
        cols = left_poly[0] + left_poly[1] * rows + left_poly[2] * rows * rows
        pts = np.column_stack([cols.astype(np.int32), rows]).reshape(-1, 1, 2)
        cv2.polylines(mask, [pts], False, 1, thickness)

    if right_poly is not None:
        cols = right_poly[0] + right_poly[1] * rows + right_poly[2] * rows * rows
        pts = np.column_stack([cols.astype(np.int32), rows]).reshape(-1, 1, 2)
        cv2.polylines(mask, [pts], False, 2, thickness)

    return mask


def mask_to_polynomials(mask, proc_w=PROC_WIDTH, proc_h=PROC_HEIGHT):
    """Extract polynomials from a segmentation mask (inverse of poly_to_mask).

    Used by the U-Net inference node to convert network output to polynomials.
    """
    h, w = mask.shape[:2]
    scale_x = proc_w / w
    scale_y = proc_h / h

    left_poly, right_poly = None, None
    left_ok, right_ok = False, False

    for class_id in [1, 2]:  # 1=left, 2=right
        ys, xs = np.where(mask == class_id)
        if len(ys) < 30:
            continue

        # For each row, take the centroid of the pixels
        unique_rows = np.unique(ys)
        if len(unique_rows) < 10:
            continue

        centroids_row = []
        centroids_col = []
        for r in unique_rows:
            cols_in_row = xs[ys == r]
            centroids_row.append(r * scale_y)
            centroids_col.append(np.mean(cols_in_row) * scale_x)

        centroids_row = np.array(centroids_row)
        centroids_col = np.array(centroids_col)

        coeffs = np.polyfit(centroids_row, centroids_col, 2)
        poly = np.array([coeffs[2], coeffs[1], coeffs[0]])  # [a, b, c]

        if class_id == 1:
            left_poly, left_ok = poly, True
        else:
            right_poly, right_ok = poly, True

    return left_poly, right_poly, left_ok, right_ok
