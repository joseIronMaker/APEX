#!/usr/bin/env python3
"""
train_unet_v2.py — Train improved U-Net v2 on bird-eye lane data.

Improvements over v1 training:
  1. Dice + CE combined loss (better for thin structures)
  2. Deep supervision with weighted auxiliary losses
  3. Cosine annealing LR with linear warmup
  4. More augmentations (Gaussian noise, vertical shift)
  5. Per-class IoU tracking

Usage:
  python3 train_unet_v2.py                          # defaults
  python3 train_unet_v2.py --data_dir ~/lane_data   # custom path
  python3 train_unet_v2.py --epochs 80 --batch 16   # custom training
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

from unet_model_v2 import LaneUNetV2


# ============================================================
# Dice + CE Loss
# ============================================================
class DiceCELoss(nn.Module):
    """Combined Dice + weighted CrossEntropy loss.
    Dice handles class imbalance naturally for thin structures.
    CE provides stable gradients early in training."""

    def __init__(self, ce_weights, dice_weight=0.5, ce_weight=0.5, smooth=1.0):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=ce_weights)
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.smooth = smooth

    def forward(self, logits, targets):
        ce_loss = self.ce(logits, targets)

        # Dice loss per class (skip background class 0)
        probs = F.softmax(logits, dim=1)
        targets_oh = F.one_hot(targets, num_classes=logits.shape[1])
        targets_oh = targets_oh.permute(0, 3, 1, 2).float()

        dice_loss = 0
        num_classes = 0
        for c in range(1, logits.shape[1]):  # skip background
            p = probs[:, c].reshape(-1)
            t = targets_oh[:, c].reshape(-1)
            intersection = (p * t).sum()
            dice = (2.0 * intersection + self.smooth) / (p.sum() + t.sum() + self.smooth)
            dice_loss += (1.0 - dice)
            num_classes += 1
        dice_loss /= num_classes

        return self.ce_weight * ce_loss + self.dice_weight * dice_loss


# ============================================================
# Dataset (enhanced augmentations)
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
        # Only flip — brightness/contrast/noise/blur already applied offline
        # by augment_dataset.py. Applying them again would create unrealistic
        # extremes (e.g. double-darkened images).
        if random.random() > 0.5:
            img = cv2.flip(img, 1)
            mask = cv2.flip(mask, 1)
            swapped = mask.copy()
            swapped[mask == 1] = 2
            swapped[mask == 2] = 1
            mask = swapped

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
            # Linear warmup
            factor = self.last_epoch / max(1, self.warmup_epochs)
        else:
            # Cosine decay
            progress = (self.last_epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
            factor = 0.5 * (1 + math.cos(math.pi * progress))
        return [max(self.min_lr, base_lr * factor) for base_lr in self.base_lrs]


# ============================================================
# Training
# ============================================================
def compute_per_class_iou(pred, mask, num_classes=3):
    """Compute IoU for each class."""
    ious = {}
    for c in range(1, num_classes):  # skip background
        pred_c = (pred == c)
        mask_c = (mask == c)
        intersection = (pred_c & mask_c).sum().item()
        union = (pred_c | mask_c).sum().item()
        ious[c] = intersection / max(1, union)
    return ious


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # Dataset — split by base image to prevent data leak between train/val
    # (an image and its augmented variants must stay in the same split)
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

    train_ds = Subset(full_ds, train_idx)
    val_ds = Subset(full_ds, val_idx)
    # Enable augment only for training
    full_ds.augment = True
    # We'll disable augment during validation via a flag
    n_train = len(train_idx)
    n_val = len(val_idx)
    n = len(full_ds)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=2, pin_memory=True)

    print(f'Dataset: {n} total ({n_train} train, {n_val} val)')

    # Model
    model = LaneUNetV2(in_channels=1, num_classes=3).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f'Model: {params:,} params')

    # Dice + CE loss
    ce_weights = torch.tensor([0.1, 1.0, 1.0], device=device)
    criterion = DiceCELoss(ce_weights, dice_weight=0.5, ce_weight=0.5)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = CosineWarmupScheduler(optimizer, warmup_epochs=5, total_epochs=args.epochs)

    # Training loop
    best_iou = 0.0
    patience_counter = 0
    save_path = os.path.join(args.output_dir, 'unet_v2_best.pth')
    os.makedirs(args.output_dir, exist_ok=True)

    for epoch in range(args.epochs):
        # Train
        model.train()
        full_ds.augment = True
        train_loss = 0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            outputs = model(imgs)

            # Main loss + deep supervision
            main_out, ds3_out, ds2_out = outputs
            loss = criterion(main_out, masks)
            loss += 0.3 * criterion(ds3_out, masks)
            loss += 0.2 * criterion(ds2_out, masks)

            optimizer.zero_grad()
            loss.backward()
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
        train_loss /= n_train

        # Validate (no augmentation)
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

        # Save best by IoU (not loss)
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
    model = LaneUNetV2(in_channels=1, num_classes=3)
    model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
    model.eval()

    onnx_path = os.path.join(output_dir, 'unet_v2_lane.onnx')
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
    engine_path = os.path.join(output_dir, 'unet_v2_lane_fp16.engine')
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


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='Train U-Net v2 for lane segmentation')
    parser.add_argument('--data_dir', default=os.path.expanduser('~/lane_data'))
    parser.add_argument('--output_dir', default=os.path.expanduser('~/lane_model'))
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

    print('\nDone! Next steps:')
    print(f'  ros2 run lane_detection unet_inference_node '
          f'--ros-args -p engine_path:={args.output_dir}/unet_v2_lane_fp16.engine')


if __name__ == '__main__':
    main()
