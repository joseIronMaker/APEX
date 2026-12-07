#!/usr/bin/env python3
"""
augment_extreme.py — Hard-case augmentations for U-Net lane fine-tuning.

Complements augment_dataset.py with extreme variants that cover edge cases:
extreme bright/dark/low-light, lens dirt simulation, and flip-combined
dark/noise. Generates suffixes recognized by train_unet_v4.py base-name
regex so the train/val split correctly groups all variants of the same
underlying image.

Generated suffixes (per original):
  _xbright    extreme glare (×1.8 brightness)
  _xdark      extreme shadow (×0.35 brightness)
  _vlowlight  very low light + sensor noise
  _dirty      simulated lens dirt blobs
  _flipdark   horizontal flip + extreme dark
  _flipnoise  horizontal flip + heavy noise
  _washout     full-sun overexposure (×2.5 + offset 80) — lines vanish into bright floor
  _glare       specular reflection blobs (3 gaussian spots, random position)
  _sungrad     lateral brightness gradient (sun from left or right)
  _xwashout    extreme overexposure (×3.5 + offset 120) — near-white, direct overhead sun
  _bigglare    single large solar reflection blob (r=30-55px) — erases whole lane section
  _stripeglare horizontal bright bands (shiny floor strips reflecting direct sunlight)
  _suncombo    moderate washout (×2.0) + large glare blob — realistic sunny-day combo

Run AFTER augment_dataset.py (no requirement, but typical order):
  python3 tools/augment_dataset.py --data_dir ./data_new_lighting
  python3 tools/augment_extreme.py --data_dir ./data_new_lighting

Multiplies original count by ×13 (e.g. 298 → 3,874 extreme variants added).
"""

import os
import argparse
import random
import cv2
import numpy as np


def adjust_brightness(img, factor):
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def add_gaussian_noise(img, sigma):
    noise = np.random.randn(*img.shape) * sigma
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def washout(img, factor=2.5, offset=80):
    """Global overexposure: simulates full-sun washout (lines disappear into bright floor)."""
    return np.clip(img.astype(np.float32) * factor + offset, 0, 255).astype(np.uint8)


def sun_glare(img, n_blobs=3, max_radius=20):
    """Specular reflection blobs: bright gaussian patches where lines can vanish."""
    out = img.astype(np.float32)
    h, w = out.shape
    for _ in range(n_blobs):
        cx = random.randint(0, w - 1)
        cy = random.randint(0, h - 1)
        r  = random.randint(8, max_radius)
        # gaussian blob
        Y, X = np.ogrid[:h, :w]
        dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
        blob = np.exp(-dist ** 2 / (2 * (r / 2) ** 2)) * 255.0
        out = np.clip(out + blob, 0, 255)
    return out.astype(np.uint8)


def sun_gradient(img):
    """Lateral brightness gradient: simulates sun hitting from one side."""
    h, w = img.shape
    if random.random() < 0.5:
        ramp = np.linspace(1.0, 2.2, w, dtype=np.float32)
    else:
        ramp = np.linspace(2.2, 1.0, w, dtype=np.float32)
    out = img.astype(np.float32) * ramp[np.newaxis, :]
    return np.clip(out, 0, 255).astype(np.uint8)


def extreme_washout(img, factor=3.5, offset=120):
    """Near-white overexposure: direct overhead sun, lane lines almost invisible."""
    return np.clip(img.astype(np.float32) * factor + offset, 0, 255).astype(np.uint8)


def big_solar_reflection(img, min_r=30, max_r=55):
    """Single large specular reflection: pool of sunlight that erases a whole lane section."""
    out = img.astype(np.float32)
    h, w = out.shape
    cx = random.randint(w // 4, 3 * w // 4)
    cy = random.randint(h // 4, 3 * h // 4)
    r  = random.randint(min_r, max_r)
    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    blob = np.exp(-dist ** 2 / (2 * (r / 2.5) ** 2)) * 255.0
    return np.clip(out + blob, 0, 255).astype(np.uint8)


def stripe_glare(img, n_stripes=3):
    """Horizontal bright bands: shiny floor sections reflecting direct sunlight."""
    out = img.astype(np.float32)
    h, w = out.shape
    for _ in range(n_stripes):
        cy     = random.randint(0, h - 1)
        height = random.randint(4, 12)
        gain   = random.uniform(1.8, 3.0)
        y0 = max(0, cy - height // 2)
        y1 = min(h, cy + height // 2)
        out[y0:y1, :] = np.clip(out[y0:y1, :] * gain + 60, 0, 255)
    return out.astype(np.uint8)


def sun_combo(img):
    """Moderate washout + large reflection blob: most realistic sunny-day scenario."""
    mid = np.clip(img.astype(np.float32) * 2.0 + 50, 0, 255).astype(np.uint8)
    return big_solar_reflection(mid, min_r=20, max_r=40)


def add_dirt_patches(img, n=10, max_radius=6):
    out = img.copy()
    h, w = out.shape
    for _ in range(n):
        cx = random.randint(0, w - 1)
        cy = random.randint(0, h - 1)
        r  = random.randint(2, max_radius)
        intensity = random.randint(0, 60)
        cv2.circle(out, (cx, cy), r, intensity, -1)
    return out


def flip_pair(img, mask):
    img_f = cv2.flip(img, 1)
    mask_f = cv2.flip(mask, 1)
    swapped = mask_f.copy()
    swapped[mask_f == 1] = 2
    swapped[mask_f == 2] = 1
    return img_f, swapped


# Variants applied to ORIGINALS only (no flip)
EXTREME = [
    ('xbright',   lambda img: adjust_brightness(img, 1.8)),
    ('xdark',     lambda img: adjust_brightness(img, 0.35)),
    ('vlowlight', lambda img: add_gaussian_noise(adjust_brightness(img, 0.25), 18)),
    ('dirty',     lambda img: add_dirt_patches(img, n=10, max_radius=6)),
    # sunlight simulation
    ('washout',    lambda img: washout(img, factor=2.5, offset=80)),
    ('glare',      lambda img: sun_glare(img, n_blobs=3, max_radius=20)),
    ('sungrad',    lambda img: sun_gradient(img)),
    # extreme solar
    ('xwashout',   lambda img: extreme_washout(img, factor=3.5, offset=120)),
    ('bigglare',   lambda img: big_solar_reflection(img, min_r=30, max_r=55)),
    ('stripeglare',lambda img: stripe_glare(img, n_stripes=3)),
    ('suncombo',   lambda img: sun_combo(img)),
]

# Variants applied to FLIPPED copy of original
COMBO = [
    ('flipdark',  lambda img: adjust_brightness(img, 0.45)),
    ('flipnoise', lambda img: add_gaussian_noise(img, 22)),
]


# Suffixes already present from augment_dataset.py + this tool — used to
# detect "originals" (filenames whose final token is none of these).
KNOWN_SUFFIXES = {
    'flip','dark','bright','lowcon','highcon','gdark','gbright','noise','blur',
    'xbright','xdark','vlowlight','dirty','flipdark','flipnoise',
    'washout','glare','sungrad',
    'xwashout','bigglare','stripeglare','suncombo'
}


def is_original(fname):
    base = fname[:-4]  # strip .png
    parts = base.split('_')
    return parts[-1] not in KNOWN_SUFFIXES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='./data')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    img_dir = os.path.join(args.data_dir, 'images')
    mask_dir = os.path.join(args.data_dir, 'masks')

    all_files = sorted([
        f for f in os.listdir(img_dir)
        if f.endswith('.png') and ':Zone.Identifier' not in f
           and os.path.exists(os.path.join(mask_dir, f))
    ])
    originals = [f for f in all_files if is_original(f)]
    print(f'Found {len(all_files)} files, {len(originals)} originals')

    written = 0
    for i, fname in enumerate(originals):
        img  = cv2.imread(os.path.join(img_dir,  fname), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(os.path.join(mask_dir, fname), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            continue
        base = fname[:-4]

        # 4 extreme variants on the original (mask unchanged)
        for suffix, transform in EXTREME:
            new_name = f'{base}_{suffix}.png'
            cv2.imwrite(os.path.join(img_dir,  new_name), transform(img))
            cv2.imwrite(os.path.join(mask_dir, new_name), mask)
            written += 1

        # 2 combo variants on the flipped pair (mask flipped + L/R swap)
        img_f, mask_f = flip_pair(img, mask)
        for suffix, transform in COMBO:
            new_name = f'{base}_{suffix}.png'
            cv2.imwrite(os.path.join(img_dir,  new_name), transform(img_f))
            cv2.imwrite(os.path.join(mask_dir, new_name), mask_f)
            written += 1

        if (i + 1) % 100 == 0:
            print(f'  Processed {i+1}/{len(originals)}...')

    final_count = len([f for f in os.listdir(img_dir) if f.endswith('.png')])
    print(f'\n=== Summary ===')
    print(f'  Originals processed:  {len(originals):,}')
    print(f'  + Extreme variants:   {written:,}')
    print(f'  = Final dataset:      {final_count:,}')


if __name__ == '__main__':
    main()
