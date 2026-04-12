#!/usr/bin/env python3
"""
auto_label_crosswalk.py — Generate bbox pseudo-labels using the classical
frequency-based crosswalk detection logic from crosswalk_detector.cpp.

Input:  128x128 grayscale bird-eye PNGs under data/images/
Output: one .txt per image under data/labels/ with a single line:
            conf cx cy w h       (all normalized 0-1)
        conf=1 if crosswalk detected, conf=0 otherwise.

Parameters replicate crosswalk_detector.cpp defaults (calibrated 2026-04-08).
"""

import os
import argparse
import cv2
import numpy as np

TRANS_THRESH = 12
ROW_THRESH = 25
DENSITY_THRESH = 0.18
ROI_TOP = 20
ROI_BOT = 126
ROI_LEFT = 10
ROI_RIGHT = 118
ADAPTIVE_BLOCK = 25
ADAPTIVE_C = -12


def detect_bbox(gray_128):
    blk = ADAPTIVE_BLOCK if ADAPTIVE_BLOCK % 2 == 1 else ADAPTIVE_BLOCK + 1
    binary = cv2.adaptiveThreshold(
        gray_128, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
        blk, ADAPTIVE_C,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    H, W = binary.shape
    rt = max(0, min(ROI_TOP, H - 1))
    rb = max(rt + 1, min(ROI_BOT, H))
    cl = max(0, min(ROI_LEFT, W - 2))
    cr = max(cl + 2, min(ROI_RIGHT, W))

    row_diff = binary[rt:rb, cl + 1:cr] != binary[rt:rb, cl:cr - 1]
    transitions = row_diff.sum(axis=1)
    high_freq_mask = transitions > TRANS_THRESH
    n_high_freq = int(high_freq_mask.sum())

    roi = binary[rt:rb, cl:cr]
    density = float(np.count_nonzero(roi)) / roi.size if roi.size else 0.0

    if n_high_freq < ROW_THRESH or density < DENSITY_THRESH:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    hf_rows_local = np.where(high_freq_mask)[0]
    ymin = int(hf_rows_local.min() + rt)
    ymax = int(hf_rows_local.max() + rt)

    hf_slice = binary[ymin:ymax + 1, cl:cr]
    cols_any = np.any(hf_slice > 0, axis=0)
    if not cols_any.any():
        return 0.0, 0.0, 0.0, 0.0, 0.0
    xs = np.where(cols_any)[0]
    xmin = int(xs.min() + cl)
    xmax = int(xs.max() + cl)

    cx = ((xmin + xmax) / 2.0) / W
    cy = ((ymin + ymax) / 2.0) / H
    w = max(1, (xmax - xmin)) / W
    h = max(1, (ymax - ymin)) / H
    return 1.0, cx, cy, w, h


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='/home/jose/APEX/crosswalk_training/data')
    parser.add_argument('--force', action='store_true',
                        help='Overwrite existing label files')
    args = parser.parse_args()

    img_dir = os.path.join(args.data, 'images')
    lbl_dir = os.path.join(args.data, 'labels')
    os.makedirs(lbl_dir, exist_ok=True)

    files = sorted(f for f in os.listdir(img_dir) if f.endswith('.png'))
    print(f"Processing {len(files)} images from {img_dir}")

    pos = 0
    neg = 0
    skipped = 0
    for i, f in enumerate(files):
        lbl_path = os.path.join(lbl_dir, f.replace('.png', '.txt'))
        if not args.force and os.path.exists(lbl_path):
            skipped += 1
            continue
        img = cv2.imread(os.path.join(img_dir, f), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        if img.shape != (128, 128):
            img = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)
        conf, cx, cy, w, h = detect_bbox(img)
        with open(lbl_path, 'w') as fp:
            fp.write(f"{conf:.1f} {cx:.4f} {cy:.4f} {w:.4f} {h:.4f}\n")
        if conf > 0:
            pos += 1
        else:
            neg += 1
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(files)}  pos={pos} neg={neg} skipped={skipped}")

    total = pos + neg
    print(f"\nDone. {total} labeled  ({pos} positive, {neg} negative)  skipped={skipped}")
    if total > 0:
        print(f"Positive rate: {100 * pos / total:.1f}%")


if __name__ == '__main__':
    main()
