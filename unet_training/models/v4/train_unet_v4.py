#!/usr/bin/env python3
"""
train_unet_v4.py — Train U-Net v4 for thin-line lane segmentation.

Changes over v3 training:
  1. Composite loss: Focal Tversky + CE + clDice + Lovasz-Softmax
  2. Auxiliary distance-transform L1 regression (learns geometry, not pixels)
  3. EMA of weights (decay=0.999) — smoother, better-generalizing model at eval
  4. Distance transform target computed per-sample in the Dataset (cv2 EDT)
  5. Validation and best-model tracking run on the EMA copy
  6. ONNX export from the EMA copy (distance head pruned via eval mode)
  7. Loss weights configurable via CLI (--ft_w, --ce_w, --cld_w, --lov_w)

Trained variants (same architecture, different loss weights):
  V4:   --ft_w 0.4 --cld_w 0.2  → output/           mean_IoU=0.7544
  V4.1: --ft_w 0.5 --cld_w 0.1  → output_v41/       mean_IoU=0.7568

  V4.1 trains with more pixel-precision emphasis (higher FT) and less
  topology pressure (lower clDice). Result: thinner, more accurate lines
  with slightly better generalization (+0.003 IoU, -28% train-val gap).
  Both use the same model architecture (unet_model_v4.py, 1.99M params).

Usage:
  # V4 (original weights):
  python3 train_unet_v4.py --data_dir ~/unet_training/data

  # V4.1 (rebalanced — recommended):
  python3 train_unet_v4.py --ft_w 0.5 --cld_w 0.1 \
      --output_dir ~/unet_training/models/v4/output_v41

Evaluation (V3 vs V4 vs V4.1 on same val, seed=42, 38610 imgs):
  Slice         V3      V4     V4.1
  Normal/clean  0.737   0.667  0.670   ← V3 wins (trained only on clean)
  Extreme       0.563   0.656  0.659   ← V4.1 wins (+9.6% over V3)
  ALL           0.684   0.664  0.667
  Consistency   0.181   0.010  0.011   ← V4/V4.1 are 17x more stable

  V4.1 is recommended for deploy: best overall balance of precision,
  robustness, and generalization. V3 still wins on clean-only conditions.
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
from torch.utils.data import Dataset, DataLoader, Subset

from unet_model_v4 import LaneUNetV4


# ============================================================
# Losses
# ============================================================
class FocalTverskyLoss(nn.Module):
    def __init__(self, alpha=0.6, beta=0.4, gamma=1.33, smooth=1.0):
        super().__init__()
        self.alpha, self.beta, self.gamma, self.smooth = alpha, beta, gamma, smooth

    def forward(self, logits, targets):
        probs = F.softmax(logits, dim=1)
        targets_oh = F.one_hot(targets, num_classes=logits.shape[1])
        targets_oh = targets_oh.permute(0, 3, 1, 2).float()
        loss = 0
        n = 0
        for c in range(1, logits.shape[1]):
            p = probs[:, c].reshape(-1)
            t = targets_oh[:, c].reshape(-1)
            tp = (p * t).sum()
            fp = (p * (1 - t)).sum()
            fn = ((1 - p) * t).sum()
            tversky = (tp + self.smooth) / (tp + self.alpha * fn + self.beta * fp + self.smooth)
            loss += (1 - tversky) ** self.gamma
            n += 1
        return loss / n


# ---------------- clDice ----------------
# Soft skeletonization via iterative soft erosions. See Shit et al. CVPR 2021.
# Preserves line connectivity — critical for thin 2-3px lane segments.

def _soft_erode(x):
    return -F.max_pool2d(-x, kernel_size=3, stride=1, padding=1)

def _soft_dilate(x):
    return F.max_pool2d(x, kernel_size=3, stride=1, padding=1)

def _soft_open(x):
    return _soft_dilate(_soft_erode(x))

def soft_skel(x, n_iter=3):
    x1 = _soft_open(x)
    skel = F.relu(x - x1)
    for _ in range(n_iter):
        x = _soft_erode(x)
        x1 = _soft_open(x)
        delta = F.relu(x - x1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


class ClDiceLoss(nn.Module):
    def __init__(self, n_iter=3, smooth=1.0):
        super().__init__()
        self.n_iter = n_iter
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = F.softmax(logits, dim=1)
        targets_oh = F.one_hot(targets, num_classes=logits.shape[1])
        targets_oh = targets_oh.permute(0, 3, 1, 2).float()
        loss = 0
        n = 0
        for c in range(1, logits.shape[1]):
            p = probs[:, c:c+1]
            t = targets_oh[:, c:c+1]
            sp = soft_skel(p, self.n_iter)
            st = soft_skel(t, self.n_iter)
            tprec = (sp * t).sum() / (sp.sum() + self.smooth)
            tsens = (st * p).sum() / (st.sum() + self.smooth)
            cldice = 2 * tprec * tsens / (tprec + tsens + self.smooth)
            loss += 1 - cldice
            n += 1
        return loss / n


# ---------------- Lovász-Softmax ----------------
# Berman et al. CVPR 2018. Smooth surrogate of IoU, used as a secondary signal.

def _lovasz_grad(gt_sorted):
    p = gt_sorted.numel()
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1 - gt_sorted).float().cumsum(0)
    jacc = 1.0 - intersection / union
    if p > 1:
        jacc[1:p] = jacc[1:p] - jacc[0:-1].clone()
    return jacc


class LovaszSoftmaxLoss(nn.Module):
    def __init__(self, classes=(1, 2)):
        super().__init__()
        self.classes = classes

    def forward(self, logits, targets):
        probs = F.softmax(logits, dim=1)
        b, c, h, w = probs.shape
        probs = probs.permute(0, 2, 3, 1).reshape(-1, c)
        targets = targets.reshape(-1)
        losses = []
        for cls in self.classes:
            fg = (targets == cls).float()
            if fg.sum() == 0:
                continue
            pred = probs[:, cls]
            errors = (fg - pred).abs()
            errors_sorted, perm = torch.sort(errors, 0, descending=True)
            fg_sorted = fg[perm]
            losses.append(torch.dot(errors_sorted, _lovasz_grad(fg_sorted)))
        if not losses:
            return probs.sum() * 0.0
        return torch.stack(losses).mean()


class V4CompositeLoss(nn.Module):
    """Composite segmentation loss. Each term targets a different failure mode:
      - CE:      stable per-pixel gradients, anchors early training
      - FT:      overlap w/ recall bias (alpha=0.6, penalizes FN)
      - clDice:  topology preservation — lines don't break
      - Lovasz:  direct smooth IoU surrogate
    """
    def __init__(self, ce_weights, ce_w=0.3, ft_w=0.4, cld_w=0.2, lov_w=0.1):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=ce_weights)
        self.ft = FocalTverskyLoss(alpha=0.6, beta=0.4, gamma=1.33)
        self.cld = ClDiceLoss(n_iter=3)
        self.lov = LovaszSoftmaxLoss(classes=(1, 2))
        self.ce_w, self.ft_w, self.cld_w, self.lov_w = ce_w, ft_w, cld_w, lov_w

    def forward(self, logits, targets):
        return (self.ce_w  * self.ce(logits, targets)
              + self.ft_w  * self.ft(logits, targets)
              + self.cld_w * self.cld(logits, targets)
              + self.lov_w * self.lov(logits, targets))


# ============================================================
# EMA wrapper
# ============================================================
class ModelEMA:
    # Exponential moving average of weights. Updated every training step.
    # Used for validation and best-model saving — consistently gains 0.5-1.5
    # IoU points vs the live weights on segmentation tasks.
    def __init__(self, model, decay=0.999):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model):
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


# ============================================================
# Dataset — returns (img, mask, distance_map)
# ============================================================
_DIAG_128 = float(np.sqrt(128 ** 2 + 128 ** 2) / 2.0)


def _distance_map(mask_np):
    # Normalized Euclidean distance to nearest lane pixel (any class > 0).
    # cv2.distanceTransform computes distance from each non-zero pixel to the
    # nearest zero pixel — so invert the mask first (lane=0, bg=255).
    if (mask_np > 0).sum() == 0:
        return np.ones_like(mask_np, dtype=np.float32)
    inv = ((mask_np == 0).astype(np.uint8)) * 255
    d = cv2.distanceTransform(inv, cv2.DIST_L2, 3).astype(np.float32)
    d /= _DIAG_128
    return np.clip(d, 0.0, 1.0)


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

        dist = _distance_map(mask)

        img_t  = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)
        mask_t = torch.from_numpy(mask.astype(np.int64))
        dist_t = torch.from_numpy(dist).unsqueeze(0)
        return img_t, mask_t, dist_t

    def _augment(self, img, mask):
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
# Metrics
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


# ============================================================
# Training
# ============================================================
def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    random.seed(42)

    # Reproducible train/val split by base image, preventing augmented variants
    # from leaking between sets. Regex matches all offline-aug suffixes.
    full_ds = LaneDataset(args.data_dir, augment=False)
    aug_suffixes = (r'_(flip|dark|bright|lowcon|highcon|gdark|gbright|noise|blur'
                    r'|xbright|xdark|vlowlight|dirty|flipdark|flipnoise)')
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

    random.seed()

    train_ds = Subset(full_ds, train_idx)
    val_ds   = Subset(full_ds, val_idx)
    full_ds.augment = True
    n_train = len(train_idx)
    n_val   = len(val_idx)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=args.workers, pin_memory=True,
                              persistent_workers=args.workers > 0)
    val_loader   = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                              num_workers=args.workers, pin_memory=True,
                              persistent_workers=args.workers > 0)

    print(f'Dataset: {len(full_ds)} total ({n_train} train, {n_val} val)')

    model = LaneUNetV4(in_channels=1, num_classes=3).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f'Model: {params:,} params')

    ema = ModelEMA(model, decay=args.ema_decay)
    print(f'EMA initialized (decay={args.ema_decay})')

    ce_weights = torch.tensor([0.05, 1.0, 1.0], device=device)
    criterion = V4CompositeLoss(ce_weights,
                                ce_w=args.ce_w, ft_w=args.ft_w,
                                cld_w=args.cld_w, lov_w=args.lov_w)
    print(f'Loss weights: FT={args.ft_w} CE={args.ce_w} clDice={args.cld_w} Lovász={args.lov_w}')

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-3)
    scheduler = CosineWarmupScheduler(optimizer, warmup_epochs=5, total_epochs=args.epochs)

    use_amp = args.amp and device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    print(f'Mixed precision (AMP): {use_amp}')

    best_iou = 0.0
    patience_counter = 0
    save_path     = os.path.join(args.output_dir, 'unet_v4_best.pth')
    save_path_ema = os.path.join(args.output_dir, 'unet_v4_ema.pth')
    os.makedirs(args.output_dir, exist_ok=True)

    for epoch in range(args.epochs):
        # -------- Train --------
        model.train()
        full_ds.augment = True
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            ema.update(model)

            train_loss_seg  += loss_seg.item()  * imgs.size(0)
            train_loss_dist += loss_dist.item() * imgs.size(0)

        train_loss_seg  /= n_train
        train_loss_dist /= n_train

        # -------- Validate on EMA model --------
        ema_model = ema.ema
        ema_model.eval()
        full_ds.augment = False
        val_loss = 0.0
        total_ious = {1: [], 2: []}
        with torch.no_grad():
            for imgs, masks, _dists in val_loader:
                imgs  = imgs.to(device,  non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                out = ema_model(imgs)
                val_loss += criterion(out, masks).item() * imgs.size(0)
                pred = out.argmax(dim=1)
                ious = compute_per_class_iou(pred, masks)
                for c in [1, 2]:
                    total_ious[c].append(ious[c])
        val_loss /= n_val

        left_iou  = float(np.mean(total_ious[1]))
        right_iou = float(np.mean(total_ious[2]))
        mean_iou  = (left_iou + right_iou) / 2

        scheduler.step()
        lr = optimizer.param_groups[0]['lr']

        print(f'Epoch {epoch+1:3d}/{args.epochs}  '
              f'seg={train_loss_seg:.4f}  dist={train_loss_dist:.4f}  '
              f'val={val_loss:.4f}  '
              f'L={left_iou:.3f}  R={right_iou:.3f}  mean={mean_iou:.3f}  '
              f'lr={lr:.1e}')

        if mean_iou > best_iou:
            best_iou = mean_iou
            torch.save(ema_model.state_dict(), save_path)     # eval weights -> deploy
            torch.save(model.state_dict(),     save_path_ema) # live weights  -> resume
            patience_counter = 0
            print(f'  -> New best! mean_IoU={mean_iou:.4f}')
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f'Early stopping at epoch {epoch+1}')
                break

    print(f'\nBest model (EMA weights) saved: {save_path} (mean_IoU={best_iou:.4f})')
    return save_path


# ============================================================
# Export
# ============================================================
def export_onnx(model_path, output_dir):
    model = LaneUNetV4(in_channels=1, num_classes=3)
    model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
    model.eval()  # distance head is inactive; ONNX tracer prunes it

    onnx_path = os.path.join(output_dir, 'unet_v4_lane.onnx')
    dummy = torch.randn(1, 1, 128, 128)
    torch.onnx.export(
        model, dummy, onnx_path,
        opset_version=18,
        input_names=['input'],
        output_names=['output'],
    )
    print(f'ONNX saved: {onnx_path} ({os.path.getsize(onnx_path)/1024/1024:.1f} MB)')
    return onnx_path


def export_tensorrt(onnx_path, output_dir):
    engine_path = os.path.join(output_dir, 'unet_v4_lane_fp16.engine')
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
        print('TensorRT conversion failed:')
        print(result.stderr[-500:] if result.stderr else 'no error output')
        return None


def main():
    parser = argparse.ArgumentParser(description='Train U-Net v4 for lane segmentation')
    parser.add_argument('--data_dir',   default=os.path.expanduser('~/unet_training/data'))
    parser.add_argument('--output_dir', default=os.path.expanduser('~/unet_training/models/v4/output'))
    parser.add_argument('--epochs',    type=int,   default=100)
    parser.add_argument('--batch',     type=int,   default=16)
    parser.add_argument('--lr',        type=float, default=3e-3)
    parser.add_argument('--patience',  type=int,   default=20)
    parser.add_argument('--workers',   type=int,   default=4)
    parser.add_argument('--ema_decay', type=float, default=0.999)
    parser.add_argument('--dist_weight', type=float, default=0.1)
    parser.add_argument('--ft_w',   type=float, default=0.4)
    parser.add_argument('--ce_w',   type=float, default=0.3)
    parser.add_argument('--cld_w',  type=float, default=0.2)
    parser.add_argument('--lov_w',  type=float, default=0.1)
    parser.add_argument('--amp', action='store_true', default=True, help='Mixed precision (FP16) training')
    parser.add_argument('--no_amp', dest='amp', action='store_false', help='Disable mixed precision')
    parser.add_argument('--no_trt', action='store_true', help='Skip TensorRT export')
    args = parser.parse_args()

    model_path = train(args)
    onnx_path = export_onnx(model_path, args.output_dir)

    if not args.no_trt:
        export_tensorrt(onnx_path, args.output_dir)

    print('\nDone!')


if __name__ == '__main__':
    main()
