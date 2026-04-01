#!/usr/bin/env python3
"""
augment_dataset.py — Two-step offline augmentation for lane detection.

Step 1: Horizontal flip with left/right class swap (geometric)
Step 2: Lighting/appearance variations on ALL images (originals + flipped)

Simulates: different times of day, tunnels, fog, camera noise, etc.

Usage:
  python3 augment_dataset.py --data_dir ./data
"""

import os
import argparse
import cv2
import numpy as np


# ============================================================
# Step 1: Geometric — horizontal flip with label swap
# ============================================================
def flip_horizontal(img, mask):
    img_f = cv2.flip(img, 1)
    mask_f = cv2.flip(mask, 1)
    swapped = mask_f.copy()
    swapped[mask_f == 1] = 2
    swapped[mask_f == 2] = 1
    return img_f, swapped


# ============================================================
# Step 2: Lighting/appearance variations
# ============================================================
def adjust_brightness(img, factor):
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def adjust_contrast(img, factor):
    mean = img.mean()
    return np.clip(mean + factor * (img.astype(np.float32) - mean), 0, 255).astype(np.uint8)


def adjust_gamma(img, gamma):
    table = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype(np.uint8)
    return cv2.LUT(img, table)


def add_gaussian_noise(img, sigma):
    noise = np.random.randn(*img.shape) * sigma
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def add_gaussian_blur(img, ksize):
    return cv2.GaussianBlur(img, (ksize, ksize), 0)


LIGHTING_VARIATIONS = [
    # (function,      suffix,    description)
    ('dark',    lambda img: adjust_brightness(img, 0.6)),    # tunnel, night
    ('bright',  lambda img: adjust_brightness(img, 1.4)),    # direct sunlight
    ('lowcon',  lambda img: adjust_contrast(img, 0.6)),      # fog, overcast
    ('highcon', lambda img: adjust_contrast(img, 1.4)),      # harsh shadows
    ('gdark',   lambda img: adjust_gamma(img, 1.5)),         # underexposure
    ('gbright', lambda img: adjust_gamma(img, 0.7)),         # overexposure
    ('noise',   lambda img: add_gaussian_noise(img, 15)),    # sensor noise
    ('blur',    lambda img: add_gaussian_blur(img, 3)),      # vibration, dirty lens
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='./data')
    args = parser.parse_args()

    img_dir = os.path.join(args.data_dir, 'images')
    mask_dir = os.path.join(args.data_dir, 'masks')

    originals = sorted([
        f for f in os.listdir(img_dir)
        if f.endswith('.png') and not f.endswith(':Zone.Identifier')
           and os.path.exists(os.path.join(mask_dir, f))
    ])

    print(f'Found {len(originals)} original images')

    # ----------------------------------------------------------
    # Step 1: Generate flipped versions
    # ----------------------------------------------------------
    print('\n--- Step 1: Horizontal flip with L/R swap ---')
    flip_count = 0
    for i, fname in enumerate(originals):
        img = cv2.imread(os.path.join(img_dir, fname), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(os.path.join(mask_dir, fname), cv2.IMREAD_GRAYSCALE)

        base = fname.replace('.png', '')
        new_name = f'{base}_flip.png'

        fi, fm = flip_horizontal(img, mask)
        cv2.imwrite(os.path.join(img_dir, new_name), fi)
        cv2.imwrite(os.path.join(mask_dir, new_name), fm)
        flip_count += 1

        if (i + 1) % 500 == 0:
            print(f'  Flipped {i+1}/{len(originals)}...')

    print(f'  Generated {flip_count} flipped images')

    # ----------------------------------------------------------
    # Step 2: Apply lighting variations to ALL (originals + flipped)
    # ----------------------------------------------------------
    print('\n--- Step 2: Lighting variations on all images ---')
    all_files = sorted([
        f for f in os.listdir(img_dir)
        if f.endswith('.png') and not f.endswith(':Zone.Identifier')
           and os.path.exists(os.path.join(mask_dir, f))
    ])
    print(f'  Base images for lighting: {len(all_files)}')

    light_count = 0
    for i, fname in enumerate(all_files):
        img = cv2.imread(os.path.join(img_dir, fname), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(os.path.join(mask_dir, fname), cv2.IMREAD_GRAYSCALE)

        base = fname.replace('.png', '')

        for suffix, transform in LIGHTING_VARIATIONS:
            new_name = f'{base}_{suffix}.png'
            aug_img = transform(img)
            cv2.imwrite(os.path.join(img_dir, new_name), aug_img)
            cv2.imwrite(os.path.join(mask_dir, new_name), mask)
            light_count += 1

        if (i + 1) % 500 == 0:
            print(f'  Processed {i+1}/{len(all_files)}...')

    print(f'  Generated {light_count} lighting variations')

    # ----------------------------------------------------------
    # Summary
    # ----------------------------------------------------------
    total = len(originals) + flip_count + light_count
    print(f'\n=== Summary ===')
    print(f'  Originals:           {len(originals):,}')
    print(f'  + Flipped:           {flip_count:,}')
    print(f'  = Base images:       {len(originals) + flip_count:,}')
    print(f'  + Lighting (×8):     {light_count:,}')
    print(f'  = Total dataset:     {total:,}')


if __name__ == '__main__':
    main()
