#!/usr/bin/env python3
"""
finetune_unet_v4.py — Warm-start fine-tune of U-Net v4 for new lighting.

Reuses the v4 architecture, composite loss, EMA, and ONNX export from
train_unet_v4.py. The only differences vs full training:

  1. Loads weights from --resume_from into BOTH the live model and the EMA
     copy (so EMA doesn't drift away from a warm start).
  2. Combines a small new-data dir with a sampled subset of the old dataset
     to prevent catastrophic forgetting.
  3. Adds online photometric augmentation (brightness / contrast / gamma)
     so each epoch sees variations of the new lighting condition.
  4. Lower LR, shorter warmup, fewer epochs by default.
  5. Optional --freeze_encoder.

Time budget on a single GPU (RTX 5050-class, AMP, batch 16):
  1000 new + 5000 old sampled, 25 epochs ≈ 80–110 min + ~5 min export.

Usage:
  python3 finetune_unet_v4.py \\
      --resume_from ../v4/output_v41/unet_v4_best.pth \\
      --new_data_dir ~/unet_training/data_new_lighting \\
      --old_data_dir ~/unet_training/data \\
      --old_sample 5000 \\
      --output_dir ~/unet_training/models/v4/output_v41_ft
"""

import os
import re
import copy
import argparse
import math
import random
import subprocess
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset

from unet_model_v4 import LaneUNetV4
from train_unet_v4 import (
    V4CompositeLoss,
    ModelEMA,
    CosineWarmupScheduler,
    compute_per_class_iou,
    export_onnx,
    export_tensorrt,
    _distance_map,
)


# ============================================================
# Dataset with stronger photometric augmentation
# ============================================================
class LaneDatasetFT(Dataset):
    def __init__(self, data_dir, augment=False, photo_strength=1.0,
                 file_subset=None):
        self.img_dir = os.path.join(data_dir, 'images')
        self.mask_dir = os.path.join(data_dir, 'masks')
        self.augment = augment
        self.photo_strength = photo_strength
        if file_subset is not None:
            self.files = sorted(file_subset)
        else:
            self.files = sorted([
                f for f in os.listdir(self.img_dir)
                if f.endswith('.png') and os.path.exists(os.path.join(self.mask_dir, f))
            ])
        if len(self.files) == 0:
            raise RuntimeError(f'No data found in {data_dir}')

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        name = self.files[idx]
        img = cv2.imread(os.path.join(self.img_dir, name), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(os.path.join(self.mask_dir, name), cv2.IMREAD_GRAYSCALE)

        if self.augment:
            img, mask = self._geom_augment(img, mask)
            img = self._photo_augment(img)

        dist = _distance_map(mask)
        img_t  = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)
        mask_t = torch.from_numpy(mask.astype(np.int64))
        dist_t = torch.from_numpy(dist).unsqueeze(0)
        return img_t, mask_t, dist_t

    def _geom_augment(self, img, mask):
        if random.random() > 0.5:
            img = cv2.flip(img, 1)
            mask = cv2.flip(mask, 1)
            swapped = mask.copy()
            swapped[mask == 1] = 2
            swapped[mask == 2] = 1
            mask = swapped
        if random.random() > 0.5:
            h, w = img.shape
            for _ in range(random.randint(1, 3)):
                ph = random.randint(8, 16)
                pw = random.randint(8, 16)
                y = random.randint(0, h - ph)
                x = random.randint(0, w - pw)
                img[y:y+ph, x:x+pw] = 0
        if random.random() > 0.5:
            shift = random.randint(-3, 3)
            if shift != 0:
                M = np.float32([[1, 0, 0], [0, 1, shift]])
                img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]),
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                mask = cv2.warpAffine(mask, M, (mask.shape[1], mask.shape[0]),
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=0,
                                      flags=cv2.INTER_NEAREST)
        return img, mask

    def _photo_augment(self, img):
        # Online lighting jitter — the whole point of this fine-tune.
        s = self.photo_strength
        x = img.astype(np.float32)
        if random.random() < 0.8:
            factor = 1.0 + (random.random() * 2 - 1) * 0.5 * s   # 0.5..1.5
            x = x * factor
        if random.random() < 0.6:
            mean = x.mean()
            factor = 1.0 + (random.random() * 2 - 1) * 0.4 * s   # 0.6..1.4
            x = mean + factor * (x - mean)
        x = np.clip(x, 0, 255).astype(np.uint8)
        if random.random() < 0.6:
            gamma = 1.0 + (random.random() * 2 - 1) * 0.5 * s    # 0.5..1.5
            table = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype(np.uint8)
            x = cv2.LUT(x, table)
        if random.random() < 0.2:
            sigma = random.uniform(3, 12) * s
            noise = np.random.randn(*x.shape) * sigma
            x = np.clip(x.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return x


# ============================================================
# Build train/val splits across new + sampled-old
# ============================================================
AUG_SUFFIXES = (r'_(flip|dark|bright|lowcon|highcon|gdark|gbright|noise|blur'
                r'|xbright|xdark|vlowlight|dirty|flipdark|flipnoise)')


def base_name(fname):
    return re.sub(AUG_SUFFIXES, '', fname.replace('.png', ''))


def split_by_base(files, val_frac=0.15, seed=42):
    rng = random.Random(seed)
    bases = sorted({base_name(f) for f in files})
    rng.shuffle(bases)
    n_val_bases = max(1, int(len(bases) * val_frac))
    val_bases = set(bases[:n_val_bases])
    train, val = [], []
    for f in files:
        (val if base_name(f) in val_bases else train).append(f)
    return train, val


def list_pngs(data_dir):
    img_dir = os.path.join(data_dir, 'images')
    mask_dir = os.path.join(data_dir, 'masks')
    return sorted([
        f for f in os.listdir(img_dir)
        if f.endswith('.png') and os.path.exists(os.path.join(mask_dir, f))
    ])


def sample_old(old_files, n, seed=123):
    if n <= 0 or n >= len(old_files):
        return list(old_files)
    rng = random.Random(seed)
    bases = sorted({base_name(f) for f in old_files})
    rng.shuffle(bases)
    keep_bases = set()
    chosen = []
    for b in bases:
        if len(chosen) >= n:
            break
        keep_bases.add(b)
    # Now pick all files whose base is in keep_bases, then trim.
    pool = [f for f in old_files if base_name(f) in keep_bases]
    rng.shuffle(pool)
    return pool[:n]


# ============================================================
# Fine-tune
# ============================================================
def finetune(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # ---- Build file lists ----
    new_files = list_pngs(args.new_data_dir)
    if args.new_sample > 0 and len(new_files) > args.new_sample:
        random.seed(42)
        new_files = random.sample(new_files, args.new_sample)
    print(f'New samples (new lighting): {len(new_files)}')

    old_files = []
    if args.old_data_dir and args.old_sample > 0:
        all_old = list_pngs(args.old_data_dir)
        old_files = sample_old(all_old, args.old_sample)
        print(f'Old samples mixed in: {len(old_files)} (from {len(all_old)} total)')

    new_train, new_val = split_by_base(new_files, val_frac=0.15, seed=42)
    old_train, old_val = (split_by_base(old_files, val_frac=0.10, seed=43)
                          if old_files else ([], []))
    print(f'Train: {len(new_train)} new + {len(old_train)} old   '
          f'Val: {len(new_val)} new + {len(old_val)} old')

    # ---- Datasets ----
    new_train_ds = LaneDatasetFT(args.new_data_dir, augment=True,
                                 photo_strength=args.photo_strength,
                                 file_subset=new_train)
    new_val_ds   = LaneDatasetFT(args.new_data_dir, augment=False,
                                 file_subset=new_val)
    train_parts = [new_train_ds]
    val_parts = [new_val_ds]
    if old_train:
        train_parts.append(LaneDatasetFT(args.old_data_dir, augment=True,
                                         photo_strength=args.photo_strength * 0.6,
                                         file_subset=old_train))
        val_parts.append(LaneDatasetFT(args.old_data_dir, augment=False,
                                       file_subset=old_val))
    train_ds = ConcatDataset(train_parts) if len(train_parts) > 1 else train_parts[0]
    val_ds   = ConcatDataset(val_parts)   if len(val_parts) > 1   else val_parts[0]

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=args.workers, pin_memory=True,
                              persistent_workers=args.workers > 0)
    val_loader   = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                              num_workers=args.workers, pin_memory=True,
                              persistent_workers=args.workers > 0)

    n_train, n_val = len(train_ds), len(val_ds)
    print(f'Loaders: {n_train} train / {n_val} val   batch={args.batch}')

    # ---- Model + warm start ----
    model = LaneUNetV4(in_channels=1, num_classes=3).to(device)
    state = torch.load(args.resume_from, map_location=device, weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f'Loaded warm-start: {args.resume_from}')
    if missing:    print(f'  missing keys:    {len(missing)}')
    if unexpected: print(f'  unexpected keys: {len(unexpected)}')

    if args.freeze_encoder:
        # Freeze everything matching enc* / inc* / coord* / bottleneck*. Train decoder + heads.
        n_frozen = 0
        for name, p in model.named_parameters():
            if name.startswith(('enc', 'inc', 'coord', 'bottleneck')):
                p.requires_grad_(False)
                n_frozen += p.numel()
        print(f'Encoder frozen: {n_frozen:,} params held fixed')

    ema = ModelEMA(model, decay=args.ema_decay)
    # Initialize EMA from warm-start weights (default ModelEMA copies from model,
    # which is correct here since model already holds warm-start weights).
    print(f'EMA initialized from warm-start (decay={args.ema_decay})')

    # ---- Loss / optim / sched ----
    ce_weights = torch.tensor([0.05, 1.0, 1.0], device=device)
    criterion = V4CompositeLoss(ce_weights,
                                ce_w=args.ce_w, ft_w=args.ft_w,
                                cld_w=args.cld_w, lov_w=args.lov_w)
    print(f'Loss weights: FT={args.ft_w} CE={args.ce_w} clDice={args.cld_w} Lovász={args.lov_w}')

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineWarmupScheduler(optimizer, warmup_epochs=args.warmup,
                                      total_epochs=args.epochs)

    use_amp = args.amp and device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    print(f'AMP: {use_amp}   LR: {args.lr}   warmup: {args.warmup}   epochs: {args.epochs}')

    os.makedirs(args.output_dir, exist_ok=True)
    save_path     = os.path.join(args.output_dir, 'unet_v4_best.pth')
    save_path_ema = os.path.join(args.output_dir, 'unet_v4_ema.pth')

    # Initial baseline IoU on val (before any update) — useful sanity check.
    init_iou = _eval_iou(ema.ema, val_loader, device)
    print(f'Warm-start baseline mean_IoU on val: {init_iou:.4f}')
    best_iou = init_iou
    torch.save(ema.ema.state_dict(), save_path)
    torch.save(model.state_dict(),   save_path_ema)

    patience_counter = 0
    for epoch in range(args.epochs):
        model.train()
        train_loss_seg = 0.0
        train_loss_dist = 0.0
        for imgs, masks, dists in train_loader:
            imgs  = imgs.to(device,  non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            dists = dists.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=use_amp):
                main_out, ds3_out, ds2_out, dist_out = model(imgs)
                loss_seg = criterion(main_out, masks)
                loss_seg = loss_seg + 0.3 * criterion(ds3_out, masks)
                loss_seg = loss_seg + 0.2 * criterion(ds2_out, masks)
                loss_dist = F.l1_loss(dist_out, dists)
                loss = loss_seg + args.dist_weight * loss_dist

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)

            train_loss_seg  += loss_seg.item()  * imgs.size(0)
            train_loss_dist += loss_dist.item() * imgs.size(0)
        train_loss_seg  /= n_train
        train_loss_dist /= n_train

        mean_iou, left_iou, right_iou, val_loss = _eval_full(ema.ema, val_loader, criterion, device)
        scheduler.step()
        lr = optimizer.param_groups[0]['lr']

        print(f'Epoch {epoch+1:3d}/{args.epochs}  '
              f'seg={train_loss_seg:.4f}  dist={train_loss_dist:.4f}  '
              f'val={val_loss:.4f}  '
              f'L={left_iou:.3f}  R={right_iou:.3f}  mean={mean_iou:.3f}  '
              f'lr={lr:.1e}')

        if mean_iou > best_iou:
            best_iou = mean_iou
            torch.save(ema.ema.state_dict(), save_path)
            torch.save(model.state_dict(),   save_path_ema)
            patience_counter = 0
            print(f'  -> New best! mean_IoU={mean_iou:.4f}')
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f'Early stopping at epoch {epoch+1}')
                break

    print(f'\nBest fine-tuned model saved: {save_path} (mean_IoU={best_iou:.4f})')
    return save_path


@torch.no_grad()
def _eval_iou(model, loader, device):
    model.eval()
    ious = {1: [], 2: []}
    for imgs, masks, _d in loader:
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        out = model(imgs)
        pred = out.argmax(dim=1)
        per = compute_per_class_iou(pred, masks)
        ious[1].append(per[1]); ious[2].append(per[2])
    return (float(np.mean(ious[1])) + float(np.mean(ious[2]))) / 2


@torch.no_grad()
def _eval_full(model, loader, criterion, device):
    model.eval()
    ious = {1: [], 2: []}
    val_loss = 0.0
    n = 0
    for imgs, masks, _d in loader:
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        out = model(imgs)
        val_loss += criterion(out, masks).item() * imgs.size(0)
        n += imgs.size(0)
        pred = out.argmax(dim=1)
        per = compute_per_class_iou(pred, masks)
        ious[1].append(per[1]); ious[2].append(per[2])
    left = float(np.mean(ious[1]))
    right = float(np.mean(ious[2]))
    return (left + right) / 2, left, right, val_loss / max(1, n)


def main():
    parser = argparse.ArgumentParser(description='Fine-tune U-Net v4 with new-lighting samples')
    parser.add_argument('--resume_from', required=True,
                        help='Path to warm-start .pth (e.g. output_v41/unet_v4_best.pth)')
    parser.add_argument('--new_data_dir', required=True,
                        help='Dir with images/ and masks/ for the NEW lighting condition')
    parser.add_argument('--old_data_dir', default=None,
                        help='Optional dir with the original dataset (anti-forgetting)')
    parser.add_argument('--new_sample', type=int, default=0,
                        help='Cap new-data files (0=use all)')
    parser.add_argument('--old_sample', type=int, default=5000,
                        help='How many old images to mix in (0 = none)')
    parser.add_argument('--output_dir', required=True)

    parser.add_argument('--epochs',    type=int,   default=25)
    parser.add_argument('--batch',     type=int,   default=16)
    parser.add_argument('--lr',        type=float, default=3e-4)
    parser.add_argument('--warmup',    type=int,   default=2)
    parser.add_argument('--patience',  type=int,   default=8)
    parser.add_argument('--workers',   type=int,   default=4)
    parser.add_argument('--ema_decay', type=float, default=0.998)
    parser.add_argument('--weight_decay', type=float, default=1e-3)

    parser.add_argument('--dist_weight', type=float, default=0.1)
    parser.add_argument('--ft_w',   type=float, default=0.5)
    parser.add_argument('--ce_w',   type=float, default=0.3)
    parser.add_argument('--cld_w',  type=float, default=0.1)
    parser.add_argument('--lov_w',  type=float, default=0.1)

    parser.add_argument('--photo_strength', type=float, default=1.0,
                        help='Photometric augmentation strength (0..1.5 recommended)')
    parser.add_argument('--freeze_encoder', action='store_true',
                        help='Freeze encoder; train decoder + heads only (faster, less forgetting)')

    parser.add_argument('--amp', action='store_true', default=True)
    parser.add_argument('--no_amp', dest='amp', action='store_false')
    parser.add_argument('--no_trt', action='store_true')
    args = parser.parse_args()

    model_path = finetune(args)
    onnx_path = export_onnx(model_path, args.output_dir)
    if not args.no_trt:
        export_tensorrt(onnx_path, args.output_dir)
    print('\nDone!')


if __name__ == '__main__':
    main()
