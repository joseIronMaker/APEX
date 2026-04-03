#!/usr/bin/env python3
"""
train_unet_v3.py — Train U-Net v3 for thin-line lane segmentation.

Changes over v2 training:
  1. Focal Tversky + CE loss (no Dice — FT already covers overlap optimization)
  2. Cutout augmentation (geometry-safe diversity for bird-eye view)
  3. Higher weight decay (5e-3) for regularization
  4. Fixed random seed for reproducible train/val split

Usage:
  python3 train_unet_v3.py --data_dir ~/unet_training/data
  python3 train_unet_v3.py --epochs 80 --batch 16
"""

import os
import re
import argparse
import math
import random
import subprocess
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset

from unet_model_v3 import LaneUNetV3


# ============================================================
# Loss: Focal Tversky + CE
# ============================================================
class FocalTverskyLoss(nn.Module):
    """Focal Tversky — recall-biased for thin structures.
    alpha=0.6 penalizes FN 1.5x more than FP (enough for recall
    without inflating predictions beyond 2-3px ground truth)."""

    def __init__(self, alpha=0.6, beta=0.4, gamma=1.33, smooth=1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = F.softmax(logits, dim=1)
        targets_oh = F.one_hot(targets, num_classes=logits.shape[1])
        targets_oh = targets_oh.permute(0, 3, 1, 2).float()

        loss = 0
        num_classes = 0
        for c in range(1, logits.shape[1]):
            p = probs[:, c].reshape(-1)
            t = targets_oh[:, c].reshape(-1)
            tp = (p * t).sum()
            fp = (p * (1 - t)).sum()
            fn = ((1 - p) * t).sum()
            tversky = (tp + self.smooth) / (tp + self.alpha * fn + self.beta * fp + self.smooth)
            loss += (1 - tversky) ** self.gamma
            num_classes += 1
        return loss / num_classes


class FocalTverskyCELoss(nn.Module):
    """Focal Tversky + CE — two complementary signals.
    - FT: overlap optimization with recall bias (handles class imbalance)
    - CE: stable per-pixel gradients (anchors early training)
    No Dice: FT already subsumes Dice's role with better thin-line behavior."""

    def __init__(self, ce_weights, ft_weight=0.6, ce_weight=0.4):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=ce_weights)
        self.ft = FocalTverskyLoss(alpha=0.6, beta=0.4, gamma=1.33)
        self.ft_weight = ft_weight
        self.ce_weight = ce_weight

    def forward(self, logits, targets):
        return self.ce_weight * self.ce(logits, targets) + self.ft_weight * self.ft(logits, targets)


# ============================================================
# Dataset
# ============================================================
class LaneDataset(Dataset):
    def __init__(self, data_dir, augment=False):
        self.img_dir = os.path.join(data_dir, 'images')
        self.mask_dir = os.path.join(data_dir, 'masks')
        self.augment = augment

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
            img, mask = self._augment(img, mask)

        img_t = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)
        mask_t = torch.from_numpy(mask.astype(np.int64))
        return img_t, mask_t

    def _augment(self, img, mask):
        # Horizontal flip with L/R class swap
        if random.random() > 0.5:
            img = cv2.flip(img, 1)
            mask = cv2.flip(mask, 1)
            swapped = mask.copy()
            swapped[mask == 1] = 2
            swapped[mask == 2] = 1
            mask = swapped

        # Cutout: random rectangular patches set to 0
        # Doesn't distort bird-eye geometry, forces model to reason
        # with partial information — adds diversity without deformation
        if random.random() > 0.5:
            h, w = img.shape
            n_patches = random.randint(1, 3)
            for _ in range(n_patches):
                ph = random.randint(8, 16)
                pw = random.randint(8, 16)
                y = random.randint(0, h - ph)
                x = random.randint(0, w - pw)
                img[y:y+ph, x:x+pw] = 0
                # mask unchanged: model must infer line through occluded region

        # Small vertical shift (1-3px): simulates camera position variation
        # Doesn't deform lane geometry, just translates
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


# ============================================================
# LR Scheduler: Cosine with Linear Warmup
# ============================================================
class CosineWarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=1e-6):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        super().__init__(optimizer)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            factor = self.last_epoch / max(1, self.warmup_epochs)
        else:
            progress = (self.last_epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
            factor = 0.5 * (1 + math.cos(math.pi * progress))
        return [max(self.min_lr, base_lr * factor) for base_lr in self.base_lrs]


# ============================================================
# Training
# ============================================================
def compute_per_class_iou(pred, mask, num_classes=3):
    ious = {}
    for c in range(1, num_classes):
        pred_c = (pred == c)
        mask_c = (mask == c)
        intersection = (pred_c & mask_c).sum().item()
        union = (pred_c | mask_c).sum().item()
        ious[c] = intersection / max(1, union)
    return ious


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # Fixed seed for reproducible train/val split
    random.seed(42)

    # Dataset — split by base image (prevent augmented variants leaking)
    full_ds = LaneDataset(args.data_dir, augment=False)
    aug_suffixes = r'_(flip|dark|bright|lowcon|highcon|gdark|gbright|noise|blur|flipdark|flipnoise)'
    base_names = sorted(set(
        re.sub(aug_suffixes, '', f.replace('.png', '')) for f in full_ds.files
    ))
    random.shuffle(base_names)
    n_val_bases = max(1, int(len(base_names) * 0.2))
    val_bases = set(base_names[:n_val_bases])

    train_idx, val_idx = [], []
    for i, f in enumerate(full_ds.files):
        base = re.sub(aug_suffixes, '', f.replace('.png', ''))
        if base in val_bases:
            val_idx.append(i)
        else:
            train_idx.append(i)

    # Restore randomness for training augmentations
    random.seed()

    train_ds = Subset(full_ds, train_idx)
    val_ds = Subset(full_ds, val_idx)
    full_ds.augment = True
    n_train = len(train_idx)
    n_val = len(val_idx)
    n = len(full_ds)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=2, pin_memory=True)

    print(f'Dataset: {n} total ({n_train} train, {n_val} val)')

    # Model
    model = LaneUNetV3(in_channels=1, num_classes=3).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f'Model: {params:,} params')

    # Focal Tversky + CE loss (no Dice — FT subsumes it)
    ce_weights = torch.tensor([0.05, 1.0, 1.0], device=device)
    criterion = FocalTverskyCELoss(ce_weights, ft_weight=0.6, ce_weight=0.4)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-3)
    scheduler = CosineWarmupScheduler(optimizer, warmup_epochs=5, total_epochs=args.epochs)

    # Training loop
    best_iou = 0.0
    patience_counter = 0
    save_path = os.path.join(args.output_dir, 'unet_v3_best.pth')
    os.makedirs(args.output_dir, exist_ok=True)

    for epoch in range(args.epochs):
        # Train
        model.train()
        full_ds.augment = True
        train_loss = 0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            outputs = model(imgs)

            main_out, ds3_out, ds2_out = outputs
            loss = criterion(main_out, masks)
            loss += 0.3 * criterion(ds3_out, masks)
            loss += 0.2 * criterion(ds2_out, masks)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
        train_loss /= n_train

        # Validate
        model.eval()
        full_ds.augment = False
        val_loss = 0
        total_ious = {1: [], 2: []}
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                out = model(imgs)
                loss = criterion(out, masks)
                val_loss += loss.item() * imgs.size(0)
                pred = out.argmax(dim=1)
                ious = compute_per_class_iou(pred, masks)
                for c in [1, 2]:
                    total_ious[c].append(ious[c])
        val_loss /= n_val

        left_iou = np.mean(total_ious[1])
        right_iou = np.mean(total_ious[2])
        mean_iou = (left_iou + right_iou) / 2

        scheduler.step()
        lr = optimizer.param_groups[0]['lr']

        print(f'Epoch {epoch+1:3d}/{args.epochs}  '
              f'train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  '
              f'left_IoU={left_iou:.3f}  right_IoU={right_iou:.3f}  '
              f'mean_IoU={mean_iou:.3f}  lr={lr:.1e}')

        if mean_iou > best_iou:
            best_iou = mean_iou
            torch.save(model.state_dict(), save_path)
            patience_counter = 0
            print(f'  -> New best! mean_IoU={mean_iou:.4f}')
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f'Early stopping at epoch {epoch+1}')
                break

    print(f'\nBest model saved: {save_path} (mean_IoU={best_iou:.4f})')
    return save_path


# ============================================================
# Export to ONNX + TensorRT
# ============================================================
def export_onnx(model_path, output_dir):
    model = LaneUNetV3(in_channels=1, num_classes=3)
    model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
    model.eval()

    onnx_path = os.path.join(output_dir, 'unet_v3_lane.onnx')
    dummy = torch.randn(1, 1, 128, 128)
    torch.onnx.export(
        model, dummy, onnx_path,
        opset_version=18,
        input_names=['input'],
        output_names=['output']
    )
    print(f'ONNX saved: {onnx_path} ({os.path.getsize(onnx_path)/1024/1024:.1f} MB)')
    return onnx_path


def export_tensorrt(onnx_path, output_dir):
    engine_path = os.path.join(output_dir, 'unet_v3_lane_fp16.engine')
    trtexec = '/usr/src/tensorrt/bin/trtexec'
    if not os.path.exists(trtexec):
        trtexec = 'trtexec'

    cmd = f'{trtexec} --onnx={onnx_path} --saveEngine={engine_path} --fp16'
    print(f'\nConverting to TensorRT FP16...')
    print(f'$ {cmd}')
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)

    if result.returncode == 0:
        size_mb = os.path.getsize(engine_path) / 1024 / 1024
        print(f'TensorRT engine saved: {engine_path} ({size_mb:.1f} MB)')
        for line in result.stdout.split('\n'):
            if 'median' in line.lower() and 'latency' in line.lower():
                print(f'  {line.strip()}')
        return engine_path
    else:
        print(f'TensorRT conversion failed:')
        print(result.stderr[-500:] if result.stderr else 'no error output')
        return None


def main():
    parser = argparse.ArgumentParser(description='Train U-Net v3 for lane segmentation')
    parser.add_argument('--data_dir', default=os.path.expanduser('~/unet_training/data'))
    parser.add_argument('--output_dir', default=os.path.expanduser('~/unet_training/models/v3/output'))
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--lr', type=float, default=3e-3)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--no_trt', action='store_true', help='Skip TensorRT export')
    args = parser.parse_args()

    model_path = train(args)
    onnx_path = export_onnx(model_path, args.output_dir)

    if not args.no_trt:
        export_tensorrt(onnx_path, args.output_dir)

    print('\nDone!')


if __name__ == '__main__':
    main()
