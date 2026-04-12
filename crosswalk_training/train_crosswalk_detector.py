#!/usr/bin/env python3
"""
train_crosswalk_detector.py — Tiny CNN bbox regressor for crosswalk detection.

Architecture: 4×(Conv+BN+ReLU+MaxPool) → GAP → FC→5 [conf,cx,cy,w,h]
Input: 128×128 grayscale bird-eye
Output: conf + bbox (all sigmoid, normalized 0-1)

Online augmentation heavy on lighting/shadows + small rotation ±8°.
"""

import os
import random
import math
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

DATA_DIR = '/home/jose/APEX/crosswalk_training/data'
MODEL_DIR = '/home/jose/APEX/crosswalk_training/models'
EPOCHS = 120
BATCH_SIZE = 32
LR = 1e-3
LAMBDA_BBOX = 2.0
PATIENCE = 5
SEED = 42

# ── Augmentation helpers ─────────────────────────────────────────

def rand_brightness(img):
    factor = random.uniform(0.4, 1.6)
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)

def rand_contrast(img):
    factor = random.uniform(0.5, 1.5)
    mean = img.mean()
    return np.clip(mean + factor * (img.astype(np.float32) - mean), 0, 255).astype(np.uint8)

def rand_gamma(img):
    gamma = random.uniform(0.5, 2.0)
    table = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype(np.uint8)
    return cv2.LUT(img, table)

def rand_noise(img):
    sigma = random.uniform(3, 20)
    noise = np.random.randn(*img.shape) * sigma
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

def rand_blur(img):
    k = random.choice([3, 5])
    return cv2.GaussianBlur(img, (k, k), 0)

def rand_shadow(img):
    """Random dark band (horizontal or vertical) simulating pole/edge shadows."""
    h, w = img.shape
    out = img.astype(np.float32)
    for _ in range(random.randint(1, 3)):
        if random.random() < 0.5:
            y0 = random.randint(0, h - 10)
            y1 = y0 + random.randint(8, h // 3)
            out[y0:min(y1, h), :] *= random.uniform(0.3, 0.7)
        else:
            x0 = random.randint(0, w - 10)
            x1 = x0 + random.randint(8, w // 3)
            out[:, x0:min(x1, w)] *= random.uniform(0.3, 0.7)
    return np.clip(out, 0, 255).astype(np.uint8)

def rand_gradient_shadow(img):
    """Diagonal gradient shadow simulating angled sunlight."""
    h, w = img.shape
    grad = np.linspace(random.uniform(0.4, 0.8), random.uniform(0.9, 1.0), w).astype(np.float32)
    if random.random() < 0.5:
        grad = grad[::-1]
    mask = np.tile(grad, (h, 1))
    if random.random() < 0.5:
        mask = mask.T[:h, :w]
    return np.clip(img.astype(np.float32) * mask, 0, 255).astype(np.uint8)

def rand_clahe(img):
    clip = random.uniform(1.0, 4.0)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    return clahe.apply(img)

def rotate_bbox(cx, cy, w, h, angle_deg, img_size=128):
    """Rotate axis-aligned bbox corners by angle, return new AABB (normalized)."""
    px = cx * img_size
    py = cy * img_size
    bw = w * img_size
    bh = h * img_size
    corners = np.array([
        [px - bw/2, py - bh/2],
        [px + bw/2, py - bh/2],
        [px + bw/2, py + bh/2],
        [px - bw/2, py + bh/2],
    ])
    rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    center = img_size / 2.0
    corners -= center
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    corners = corners @ rot.T
    corners += center
    x_min, y_min = corners.min(axis=0)
    x_max, y_max = corners.max(axis=0)
    x_min = max(0, x_min); y_min = max(0, y_min)
    x_max = min(img_size, x_max); y_max = min(img_size, y_max)
    new_cx = (x_min + x_max) / 2.0 / img_size
    new_cy = (y_min + y_max) / 2.0 / img_size
    new_w = (x_max - x_min) / img_size
    new_h = (y_max - y_min) / img_size
    return new_cx, new_cy, new_w, new_h


def augment(img, conf, cx, cy, w, h):
    """Apply random augmentation. Returns augmented image and updated bbox."""
    S = 128

    # 1) Rotation ±8°
    if random.random() < 0.5:
        angle = random.uniform(-8, 8)
        M = cv2.getRotationMatrix2D((S/2, S/2), angle, 1.0)
        img = cv2.warpAffine(img, M, (S, S), borderMode=cv2.BORDER_REFLECT_101)
        if conf > 0.5:
            cx, cy, w, h = rotate_bbox(cx, cy, w, h, angle, S)

    # 2) Shift ±15px
    if random.random() < 0.5:
        dx = random.randint(-15, 15)
        dy = random.randint(-15, 15)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        img = cv2.warpAffine(img, M, (S, S), borderMode=cv2.BORDER_REFLECT_101)
        if conf > 0.5:
            cx = cx + dx / S
            cy = cy + dy / S
            cx = max(w/2, min(1 - w/2, cx))
            cy = max(h/2, min(1 - h/2, cy))

    # 3) Horizontal flip
    if random.random() < 0.5:
        img = cv2.flip(img, 1)
        if conf > 0.5:
            cx = 1.0 - cx

    # 4) Lighting — apply 2-4 random transforms
    lighting = [rand_brightness, rand_contrast, rand_gamma, rand_noise,
                rand_blur, rand_shadow, rand_gradient_shadow, rand_clahe]
    n = random.randint(2, 4)
    chosen = random.sample(lighting, n)
    for fn in chosen:
        img = fn(img)

    # Clamp bbox
    if conf > 0.5:
        cx = np.clip(cx, 0.01, 0.99)
        cy = np.clip(cy, 0.01, 0.99)
        w = np.clip(w, 0.01, 1.0)
        h = np.clip(h, 0.01, 1.0)

    return img, conf, cx, cy, w, h


# ── Dataset ──────────────────────────────────────────────────────

class CrosswalkDataset(Dataset):
    def __init__(self, filenames, img_dir, lbl_dir, augment_fn=None):
        self.filenames = filenames
        self.img_dir = img_dir
        self.lbl_dir = lbl_dir
        self.augment_fn = augment_fn

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        img = cv2.imread(os.path.join(self.img_dir, fname), cv2.IMREAD_GRAYSCALE)
        if img.shape != (128, 128):
            img = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)

        lbl_path = os.path.join(self.lbl_dir, fname.replace('.png', '.txt'))
        with open(lbl_path) as f:
            parts = list(map(float, f.readline().split()))
        conf, cx, cy, w, h = parts

        if self.augment_fn:
            img, conf, cx, cy, w, h = self.augment_fn(img, conf, cx, cy, w, h)

        tensor = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)
        target = torch.tensor([conf, cx, cy, w, h], dtype=torch.float32)
        return tensor, target


# ── Model ────────────────────────────────────────────────────────

class TinyCrosswalkNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(128, 5)

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x).flatten(1)
        x = torch.sigmoid(self.fc(x))
        return x


# ── Loss ─────────────────────────────────────────────────────────

def crosswalk_loss(pred, target):
    conf_pred = pred[:, 0]
    conf_gt = target[:, 0]
    bbox_pred = pred[:, 1:]
    bbox_gt = target[:, 1:]

    bce = nn.functional.binary_cross_entropy(conf_pred, conf_gt)

    mask = conf_gt > 0.5
    if mask.any():
        bbox_loss = nn.functional.smooth_l1_loss(bbox_pred[mask], bbox_gt[mask])
    else:
        bbox_loss = torch.tensor(0.0, device=pred.device)

    return bce + LAMBDA_BBOX * bbox_loss


# ── Training ─────────────────────────────────────────────────────

def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    img_dir = os.path.join(DATA_DIR, 'images')
    lbl_dir = os.path.join(DATA_DIR, 'labels')
    os.makedirs(MODEL_DIR, exist_ok=True)

    all_files = sorted([
        f for f in os.listdir(img_dir)
        if f.endswith('.png') and not f.endswith(':Zone.Identifier')
           and os.path.exists(os.path.join(lbl_dir, f.replace('.png', '.txt')))
    ])

    labels_bin = []
    for f in all_files:
        with open(os.path.join(lbl_dir, f.replace('.png', '.txt'))) as fp:
            conf = float(fp.readline().split()[0])
        labels_bin.append(1 if conf > 0 else 0)

    train_files, temp_files, train_y, temp_y = train_test_split(
        all_files, labels_bin, test_size=0.2, stratify=labels_bin, random_state=SEED)
    val_files, test_files, _, _ = train_test_split(
        temp_files, temp_y, test_size=0.5, stratify=temp_y, random_state=SEED)

    pos_train = sum(train_y)
    neg_train = len(train_y) - pos_train
    print(f"Split: train={len(train_files)} (pos={pos_train} neg={neg_train}) "
          f"val={len(val_files)} test={len(test_files)}")

    train_ds = CrosswalkDataset(train_files, img_dir, lbl_dir, augment_fn=augment)
    val_ds = CrosswalkDataset(val_files, img_dir, lbl_dir)
    test_ds = CrosswalkDataset(test_files, img_dir, lbl_dir)

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TinyCrosswalkNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    params = sum(p.numel() for p in model.parameters())
    print(f"Model: {params:,} params  device={device}")

    best_val = float('inf')
    patience_counter = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for imgs, targets in train_dl:
            imgs, targets = imgs.to(device), targets.to(device)
            pred = model(imgs)
            loss = crosswalk_loss(pred, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
        train_loss /= len(train_ds)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for imgs, targets in val_dl:
                imgs, targets = imgs.to(device), targets.to(device)
                pred = model(imgs)
                val_loss += crosswalk_loss(pred, targets).item() * imgs.size(0)
        val_loss /= len(val_ds)

        scheduler.step(val_loss)
        lr_now = optimizer.param_groups[0]['lr']

        if val_loss < best_val:
            best_val = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, 'best.pt'))
            mark = ' *'
        else:
            patience_counter += 1
            mark = ''

        print(f"Epoch {epoch:3d}  train={train_loss:.4f}  val={val_loss:.4f}  "
              f"lr={lr_now:.1e}  pat={patience_counter}{mark}")

        if patience_counter >= PATIENCE:
            print(f"Early stopping at epoch {epoch}")
            break

    # ── Test evaluation ──────────────────────────────────────────
    model.load_state_dict(torch.load(os.path.join(MODEL_DIR, 'best.pt'), weights_only=True))
    model.eval()

    tp = fp = tn = fn = 0
    bbox_errors = []
    with torch.no_grad():
        for imgs, targets in test_dl:
            imgs, targets = imgs.to(device), targets.to(device)
            pred = model(imgs)
            for i in range(pred.size(0)):
                gt_conf = targets[i, 0].item()
                pr_conf = pred[i, 0].item()
                gt_pos = gt_conf > 0.5
                pr_pos = pr_conf > 0.5
                if gt_pos and pr_pos:
                    tp += 1
                    err = (pred[i, 1:] - targets[i, 1:]).abs().mean().item()
                    bbox_errors.append(err)
                elif gt_pos and not pr_pos: fn += 1
                elif not gt_pos and pr_pos: fp += 1
                else: tn += 1

    total = tp + fp + tn + fn
    acc = (tp + tn) / total if total else 0
    prec = tp / (tp + fp) if (tp + fp) else 0
    rec = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
    mean_bbox = np.mean(bbox_errors) if bbox_errors else 0

    print(f"\n=== Test ({total} samples) ===")
    print(f"  TP={tp} FP={fp} TN={tn} FN={fn}")
    print(f"  Accuracy:  {acc:.3f}")
    print(f"  Precision: {prec:.3f}")
    print(f"  Recall:    {rec:.3f}")
    print(f"  F1:        {f1:.3f}")
    print(f"  BBox MAE (positives): {mean_bbox:.4f}")
    print(f"\nSaved: {os.path.join(MODEL_DIR, 'best.pt')}")


if __name__ == '__main__':
    main()
