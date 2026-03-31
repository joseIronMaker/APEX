#!/usr/bin/env python3
"""
train_unet.py — Train U-Net on auto-labeled bird-eye lane data.

Usage:
  python3 train_unet.py                          # defaults
  python3 train_unet.py --data_dir ~/lane_data   # custom path
  python3 train_unet.py --epochs 100 --batch 32  # custom training

After training, exports to ONNX and optionally to TensorRT.
"""

import os
import argparse
import random
import subprocess
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

from unet_model import LaneUNet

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

        # Normalize image to [0, 1]
        img_t = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)
        mask_t = torch.from_numpy(mask.astype(np.int64))

        return img_t, mask_t

    def _augment(self, img, mask):
        # Horizontal flip (swap left/right labels)
        if random.random() > 0.5:
            img = cv2.flip(img, 1)
            mask = cv2.flip(mask, 1)
            # Swap class 1 (left) and 2 (right)
            swapped = mask.copy()
            swapped[mask == 1] = 2
            swapped[mask == 2] = 1
            mask = swapped

        # Brightness jitter
        if random.random() > 0.5:
            factor = random.uniform(0.7, 1.3)
            img = np.clip(img * factor, 0, 255).astype(np.uint8)

        # Small rotation
        if random.random() > 0.5:
            angle = random.uniform(-3, 3)
            h, w = img.shape
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
            mask = cv2.warpAffine(mask, M, (w, h),
                                  flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT,
                                  borderValue=0)

        return img, mask


# ============================================================
# Training
# ============================================================
def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # Dataset
    full_ds = LaneDataset(args.data_dir, augment=True)
    n = len(full_ds)
    n_val = max(1, int(n * 0.2))
    n_train = n - n_val
    train_ds, val_ds = random_split(full_ds, [n_train, n_val])
    val_ds.dataset.augment = False  # no augment for validation

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=2, pin_memory=True)

    print(f'Dataset: {n} total ({n_train} train, {n_val} val)')

    # Model
    model = LaneUNet(in_channels=1, num_classes=3).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f'Model: {params:,} params')

    # Loss with class weights (background is dominant)
    weights = torch.tensor([0.1, 1.0, 1.0], device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5, verbose=True
    )

    # Training loop
    best_val_loss = float('inf')
    patience_counter = 0
    save_path = os.path.join(args.output_dir, 'unet_best.pth')
    os.makedirs(args.output_dir, exist_ok=True)

    for epoch in range(args.epochs):
        # Train
        model.train()
        train_loss = 0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            out = model(imgs)
            loss = criterion(out, masks)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
        train_loss /= n_train

        # Validate
        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                out = model(imgs)
                loss = criterion(out, masks)
                val_loss += loss.item() * imgs.size(0)
                pred = out.argmax(dim=1)
                # IoU for line classes only
                for c in [1, 2]:
                    correct += ((pred == c) & (masks == c)).sum().item()
                    total += ((pred == c) | (masks == c)).sum().item()
        val_loss /= n_val
        iou = correct / max(1, total)

        scheduler.step(val_loss)

        print(f'Epoch {epoch+1:3d}/{args.epochs}  '
              f'train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  '
              f'line_IoU={iou:.3f}  lr={optimizer.param_groups[0]["lr"]:.1e}')

        # Save best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f'Early stopping at epoch {epoch+1}')
                break

    print(f'\nBest model saved: {save_path}')
    return save_path


# ============================================================
# Export to ONNX + TensorRT
# ============================================================
def export_onnx(model_path, output_dir):
    model = LaneUNet(in_channels=1, num_classes=3)
    model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
    model.eval()

    onnx_path = os.path.join(output_dir, 'unet_lane.onnx')
    dummy = torch.randn(1, 1, 128, 128)
    torch.onnx.export(
        model, dummy, onnx_path,
        opset_version=11,
        input_names=['input'],
        output_names=['output']
    )
    print(f'ONNX saved: {onnx_path} ({os.path.getsize(onnx_path)/1024/1024:.1f} MB)')
    return onnx_path


def export_tensorrt(onnx_path, output_dir):
    engine_path = os.path.join(output_dir, 'unet_lane_fp16.engine')

    # Find trtexec
    trtexec = '/usr/src/tensorrt/bin/trtexec'
    if not os.path.exists(trtexec):
        trtexec = 'trtexec'  # hope it's in PATH

    cmd = f'{trtexec} --onnx={onnx_path} --saveEngine={engine_path} --fp16'
    print(f'\nConverting to TensorRT FP16...')
    print(f'$ {cmd}')
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)

    if result.returncode == 0:
        size_mb = os.path.getsize(engine_path) / 1024 / 1024
        print(f'TensorRT engine saved: {engine_path} ({size_mb:.1f} MB)')
        # Extract latency from trtexec output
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
    parser = argparse.ArgumentParser(description='Train U-Net for lane segmentation')
    parser.add_argument('--data_dir', default=os.path.expanduser('~/lane_data'))
    parser.add_argument('--output_dir', default=os.path.expanduser('~/lane_model'))
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--no_trt', action='store_true', help='Skip TensorRT export')
    args = parser.parse_args()

    # Train
    model_path = train(args)

    # Export
    onnx_path = export_onnx(model_path, args.output_dir)

    if not args.no_trt:
        export_tensorrt(onnx_path, args.output_dir)

    print('\nDone! Next steps:')
    print(f'  ros2 run lane_detection unet_inference_node '
          f'--ros-args -p engine_path:={args.output_dir}/unet_lane_fp16.engine')


if __name__ == '__main__':
    main()
