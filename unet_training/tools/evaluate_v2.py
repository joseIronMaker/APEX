#!/usr/bin/env python3
"""
evaluate_v2.py — Generate training metrics, predictions, and V1 vs V2 comparison.
"""

import os
import sys
import re
import numpy as np
import cv2
import torch
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Add model directories to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'models', 'v1'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'models', 'v2'))

from unet_model import LaneUNet
from unet_model_v2 import LaneUNetV2

BASE_DIR = os.path.join(os.path.dirname(__file__), '..')
OUTPUT_DIR = os.path.join(BASE_DIR, 'models', 'v2')
DATA_DIR = os.path.join(BASE_DIR, 'data')
V1_LOG = os.path.join(BASE_DIR, 'models', 'v1', 'training_metrics.png')


def parse_training_log(log_path):
    """Parse training log from the background task output."""
    epochs, train_losses, val_losses = [], [], []
    left_ious, right_ious, mean_ious, lrs = [], [], [], []

    with open(log_path) as f:
        for line in f:
            m = re.match(
                r'Epoch\s+(\d+)/\d+\s+'
                r'train_loss=([\d.]+)\s+val_loss=([\d.]+)\s+'
                r'left_IoU=([\d.]+)\s+right_IoU=([\d.]+)\s+'
                r'mean_IoU=([\d.]+)\s+lr=([\d.e+-]+)',
                line.strip()
            )
            if m:
                epochs.append(int(m.group(1)))
                train_losses.append(float(m.group(2)))
                val_losses.append(float(m.group(3)))
                left_ious.append(float(m.group(4)))
                right_ious.append(float(m.group(5)))
                mean_ious.append(float(m.group(6)))
                lrs.append(float(m.group(7)))

    return {
        'epochs': epochs, 'train_loss': train_losses, 'val_loss': val_losses,
        'left_iou': left_ious, 'right_iou': right_ious, 'mean_iou': mean_ious,
        'lrs': lrs
    }


def plot_training_metrics(data, save_path):
    """Plot training metrics similar to V1 output."""
    fig, axes = plt.subplots(1, 4, figsize=(22, 5))
    fig.suptitle('U-Net V2 — Training Metrics', fontsize=14, fontweight='bold')

    ep = data['epochs']

    # 1. Loss
    ax = axes[0]
    ax.plot(ep, data['train_loss'], 'b-', label='Train Loss', linewidth=2)
    ax.plot(ep, data['val_loss'], 'r-', label='Val Loss', linewidth=2)
    ax.set_title('Training & Validation Loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. IoU per class
    ax = axes[1]
    ax.plot(ep, data['left_iou'], 'g-', label='Left IoU', linewidth=2)
    ax.plot(ep, data['right_iou'], 'r-', label='Right IoU', linewidth=2)
    ax.plot(ep, data['mean_iou'], 'b-', label='Mean IoU', linewidth=2.5)
    best_iou = max(data['mean_iou'])
    best_ep = ep[data['mean_iou'].index(best_iou)]
    ax.axhline(y=best_iou, color='magenta', linestyle='--', alpha=0.7,
               label=f'Best: {best_iou:.4f}')
    ax.axvline(x=best_ep, color='magenta', linestyle=':', alpha=0.5)
    ax.set_title('Line IoU (per class)')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('IoU')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3. Generalization gap
    ax = axes[2]
    gap = [v - t for v, t in zip(data['val_loss'], data['train_loss'])]
    ax.plot(ep, gap, 'm-', linewidth=2)
    ax.set_title('Generalization Gap')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Val Loss - Train Loss')
    ax.grid(True, alpha=0.3)

    # 4. Learning rate
    ax = axes[3]
    ax.plot(ep, data['lrs'], 'orange', linewidth=2)
    ax.set_title('Learning Rate (Cosine Warmup)')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('LR')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {save_path}')


def generate_predictions(model, data_dir, save_path, title, n_samples=8):
    """Generate prediction visualization grid."""
    img_dir = os.path.join(data_dir, 'images')
    mask_dir = os.path.join(data_dir, 'masks')

    # Get only original files (no augmented)
    files = sorted([
        f for f in os.listdir(img_dir)
        if f.endswith('.png') and not re.search(
            r'_(flip|dark|bright|lowcon|highcon|gdark|gbright|noise|blur|flipdark|flipnoise)\.png$', f)
    ])

    # Sample evenly
    step = max(1, len(files) // n_samples)
    samples = files[::step][:n_samples]

    device = next(model.parameters()).device
    fig, axes = plt.subplots(n_samples, 4, figsize=(14, n_samples * 3.2))
    fig.suptitle(title, fontsize=14, fontweight='bold')

    col_titles = ['Input', 'Ground Truth', 'Prediction', 'Overlay']
    for j, t in enumerate(col_titles):
        axes[0, j].set_title(t, fontsize=11)

    for i, fname in enumerate(samples):
        img = cv2.imread(os.path.join(img_dir, fname), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(os.path.join(mask_dir, fname), cv2.IMREAD_GRAYSCALE)

        # Predict
        img_t = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            pred = model(img_t).argmax(dim=1).squeeze().cpu().numpy()

        # Colorize
        def colorize(m):
            c = np.zeros((*m.shape, 3), dtype=np.uint8)
            c[m == 1] = [255, 120, 0]   # left = orange
            c[m == 2] = [0, 150, 255]   # right = blue
            return c

        gt_color = colorize(mask)
        pred_color = colorize(pred)

        img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        overlay = cv2.addWeighted(img_bgr, 0.6, pred_color, 0.4, 0)

        axes[i, 0].imshow(img, cmap='gray')
        axes[i, 1].imshow(gt_color)
        axes[i, 2].imshow(pred_color)
        axes[i, 3].imshow(overlay)

        for j in range(4):
            axes[i, j].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {save_path}')


def benchmark_models():
    """Benchmark V1 vs V2 speed."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    x = torch.randn(1, 1, 128, 128).to(device)

    results = {}
    for name, Model, weights in [
        ('V1', LaneUNet, os.path.join(BASE_DIR, 'models', 'v1', 'unet_best.pth')),
        ('V2', LaneUNetV2, os.path.join(BASE_DIR, 'models', 'v2', 'unet_v2_best.pth')),
    ]:
        model = Model(in_channels=1, num_classes=3).to(device)
        if os.path.exists(weights):
            model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
        model.eval()
        params = sum(p.numel() for p in model.parameters())

        with torch.no_grad():
            for _ in range(100):
                model(x)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(1000):
                model(x)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t1 = time.perf_counter()

        ms = (t1 - t0) / 1000 * 1000
        results[name] = {'ms': ms, 'params': params, 'fps': 1000 / ms}

    return results


def plot_comparison(v1_iou, v2_data, bench, save_path):
    """Create V1 vs V2 comparison chart."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('V1 vs V2 — Full Comparison', fontsize=16, fontweight='bold')

    # 1. IoU comparison
    ax = axes[0]
    v2_best = max(v2_data['mean_iou'])
    v2_left = v2_data['left_iou'][v2_data['mean_iou'].index(v2_best)]
    v2_right = v2_data['right_iou'][v2_data['mean_iou'].index(v2_best)]

    categories = ['Mean IoU', 'Left IoU', 'Right IoU']
    v1_vals = [v1_iou, v1_iou, v1_iou]  # V1 only tracked combined
    v2_vals = [v2_best, v2_left, v2_right]

    x_pos = np.arange(len(categories))
    w = 0.35
    bars1 = ax.bar(x_pos - w/2, v1_vals, w, label='V1', color='#ff6b6b', edgecolor='black')
    bars2 = ax.bar(x_pos + w/2, v2_vals, w, label='V2', color='#4ecdc4', edgecolor='black')

    for bar, val in zip(bars1, v1_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{val:.3f}', ha='center', fontweight='bold', fontsize=11)
    for bar, val in zip(bars2, v2_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{val:.3f}', ha='center', fontweight='bold', fontsize=11)

    ax.set_ylabel('IoU', fontsize=12)
    ax.set_title('Precision (IoU)', fontsize=13)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=12)
    ax.grid(axis='y', alpha=0.3)

    # 2. Speed comparison
    ax = axes[1]
    models = ['V1', 'V2']
    ms_vals = [bench['V1']['ms'], bench['V2']['ms']]
    fps_vals = [bench['V1']['fps'], bench['V2']['fps']]

    x_pos = np.arange(2)
    bars = ax.bar(x_pos, ms_vals, 0.5, color=['#ff6b6b', '#4ecdc4'], edgecolor='black')
    for bar, ms, fps in zip(bars, ms_vals, fps_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f'{ms:.2f}ms\n({fps:.0f} FPS)', ha='center', fontweight='bold', fontsize=11)

    ax.set_ylabel('Latency (ms)', fontsize=12)
    ax.set_title('Speed (PyTorch CUDA)', fontsize=13)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(models)
    ax.grid(axis='y', alpha=0.3)

    # 3. Summary table
    ax = axes[2]
    ax.axis('off')

    improvement = ((v2_best - v1_iou) / v1_iou) * 100
    speed_overhead = ((bench['V2']['ms'] - bench['V1']['ms']) / bench['V1']['ms']) * 100

    table_data = [
        ['Metric', 'V1', 'V2', 'Change'],
        ['Mean IoU', f'{v1_iou:.3f}', f'{v2_best:.4f}', f'+{improvement:.1f}%'],
        ['Left IoU', '—', f'{v2_left:.3f}', ''],
        ['Right IoU', '—', f'{v2_right:.3f}', ''],
        ['Latency', f'{bench["V1"]["ms"]:.2f}ms', f'{bench["V2"]["ms"]:.2f}ms', f'+{speed_overhead:.1f}%'],
        ['FPS', f'{bench["V1"]["fps"]:.0f}', f'{bench["V2"]["fps"]:.0f}', ''],
        ['Params', f'{bench["V1"]["params"]:,}', f'{bench["V2"]["params"]:,}', ''],
        ['Dataset', '~1,600', '50,976', '32x'],
        ['Loss', 'CE', 'Dice+CE', ''],
        ['Best by', 'val_loss', 'mean_IoU', ''],
    ]

    table = ax.table(cellText=table_data, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.0, 1.8)

    # Style header row
    for j in range(4):
        table[0, j].set_facecolor('#2c3e50')
        table[0, j].set_text_props(color='white', fontweight='bold')

    # Highlight IoU row
    for j in range(4):
        table[1, j].set_facecolor('#d5f4e6')

    ax.set_title('Summary', fontsize=13, pad=20)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {save_path}')


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Parse V2 training log
    log_path = '/tmp/claude-1000/-home-josec-unet-training/9df7670b-c606-4731-9ae3-8ddc601254cf/tasks/bbt7i0bgw.output'
    v2_data = parse_training_log(log_path)
    print(f'Parsed {len(v2_data["epochs"])} epochs from training log')

    # 1. Training metrics plot
    plot_training_metrics(v2_data, os.path.join(OUTPUT_DIR, 'training_metrics.png'))

    # 2. Load V2 model and generate predictions
    model_v2 = LaneUNetV2(in_channels=1, num_classes=3).to(device)
    model_v2.load_state_dict(torch.load(os.path.join(BASE_DIR, 'models', 'v2', 'unet_v2_best.pth'), map_location=device, weights_only=True))
    model_v2.eval()

    generate_predictions(model_v2, DATA_DIR,
                         os.path.join(OUTPUT_DIR, 'model_predictions.png'),
                         'U-Net V2 — Model Predictions')

    # 3. Generate prediction for frame498 bright equivalent
    img_dir = os.path.join(DATA_DIR, 'images')
    bright_files = sorted([f for f in os.listdir(img_dir) if '_bright' in f])
    if bright_files:
        # Pick one bright frame for comparison
        fname = bright_files[len(bright_files)//2]
        img = cv2.imread(os.path.join(img_dir, fname), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(os.path.join(DATA_DIR, 'masks', fname), cv2.IMREAD_GRAYSCALE)

        img_t = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            pred = model_v2(img_t).argmax(dim=1).squeeze().cpu().numpy()

        def colorize(m):
            c = np.zeros((*m.shape, 3), dtype=np.uint8)
            c[m == 1] = [255, 120, 0]
            c[m == 2] = [0, 150, 255]
            return c

        img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        fig.suptitle(f'V2 Bright Frame: {fname}', fontsize=12, fontweight='bold', color='red')
        axes[0].imshow(img, cmap='gray'); axes[0].set_title('Input')
        axes[1].imshow(colorize(mask)); axes[1].set_title('Ground Truth')
        axes[2].imshow(colorize(pred)); axes[2].set_title('Prediction')
        overlay = cv2.addWeighted(img_rgb, 0.6, colorize(pred), 0.4, 0)
        axes[3].imshow(overlay); axes[3].set_title('Overlay')
        for ax in axes: ax.axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'pred_bright_sample.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f'Saved: {OUTPUT_DIR}/pred_bright_sample.png')

    # 4. Benchmark and comparison
    print('\nBenchmarking...')
    bench = benchmark_models()
    for name, r in bench.items():
        print(f'  {name}: {r["ms"]:.2f}ms ({r["fps"]:.0f} FPS, {r["params"]:,} params)')

    v1_iou = 0.735  # from V1 training metrics
    plot_comparison(v1_iou, v2_data, bench, os.path.join(OUTPUT_DIR, 'v1_vs_v2_comparison.png'))

    print('\nDone! All outputs in ./output_v2/')


if __name__ == '__main__':
    main()
