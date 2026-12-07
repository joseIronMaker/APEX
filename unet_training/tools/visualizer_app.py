#!/usr/bin/env python3
"""
visualizer_app.py — Web visualizer for UNet lane detection models.
Loads model, runs inference, shows input/GT/prediction/overlay live.

Usage:
  python3 visualizer_app.py
  python3 visualizer_app.py --model v3 --port 8080
"""

import os
import sys
import re
import argparse
import io
import base64
import numpy as np
import cv2
import torch

from flask import Flask, render_template_string, jsonify

# Add model paths
BASE_DIR = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, os.path.join(BASE_DIR, 'models', 'v2'))
sys.path.insert(0, os.path.join(BASE_DIR, 'models', 'v3'))
sys.path.insert(0, os.path.join(BASE_DIR, 'models', 'v4'))

app = Flask(__name__)

# Globals
model = None
device = None
file_list = []
data_dir = ''


def load_model(version):
    global model, device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if version == 'v2':
        from unet_model_v2 import LaneUNetV2
        model = LaneUNetV2(in_channels=1, num_classes=3).to(device)
        weights = os.path.join(BASE_DIR, 'models', 'v2', 'output', 'unet_v2_best.pth')
    elif version == 'v3':
        from unet_model_v3 import LaneUNetV3
        model = LaneUNetV3(in_channels=1, num_classes=3).to(device)
        weights = os.path.join(BASE_DIR, 'models', 'v3', 'output', 'unet_v3_best.pth')
    elif version == 'v4':
        from unet_model_v4 import LaneUNetV4
        model = LaneUNetV4(in_channels=1, num_classes=3).to(device)
        weights = os.path.join(BASE_DIR, 'models', 'v4', 'output', 'unet_v4_best.pth')
    elif version == 'v42ft':
        from unet_model_v4 import LaneUNetV4
        model = LaneUNetV4(in_channels=1, num_classes=3).to(device)
        weights = os.path.join(BASE_DIR, 'models', 'v4', 'output_v42_ft', 'unet_v4_best.pth')
    elif version == 'v43ft':
        from unet_model_v4 import LaneUNetV4
        model = LaneUNetV4(in_channels=1, num_classes=3).to(device)
        weights = os.path.join(BASE_DIR, 'models', 'v4', 'output_v43_ft', 'output_v43_ft', 'unet_v4_best.pth')
    else:
        raise ValueError(f'Unknown version: {version}')

    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    print(f'Loaded {version}: {params:,} params on {device}')


def load_file_list(ddir, filter_type='original'):
    global file_list, data_dir
    data_dir = ddir
    img_dir = os.path.join(ddir, 'images')
    all_files = sorted([
        f for f in os.listdir(img_dir)
        if f.endswith('.png') and os.path.exists(os.path.join(ddir, 'masks', f))
    ])

    if filter_type == 'original':
        file_list = [f for f in all_files if not re.search(
            r'_(flip|dark|bright|lowcon|highcon|gdark|gbright|noise|blur)', f)]
    elif filter_type == 'all':
        file_list = all_files
    else:
        file_list = [f for f in all_files if f'_{filter_type}' in f]

    print(f'Loaded {len(file_list)} files (filter: {filter_type})')


def img_to_b64(img_array, is_color=False):
    if is_color:
        _, buf = cv2.imencode('.png', cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR))
    else:
        _, buf = cv2.imencode('.png', img_array)
    return base64.b64encode(buf).decode()


def colorize_mask(mask):
    c = np.zeros((*mask.shape, 3), dtype=np.uint8)
    c[mask == 1] = [255, 120, 0]
    c[mask == 2] = [0, 150, 255]
    return c


def compute_iou(pred, gt, cls):
    p = (pred == cls)
    g = (gt == cls)
    inter = (p & g).sum()
    union = (p | g).sum()
    return float(inter) / max(1, float(union))


@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE,
                                  total=len(file_list),
                                  model_name=app.config.get('MODEL_VERSION', '?'))


@app.route('/predict/<int:idx>')
def predict(idx):
    if idx < 0 or idx >= len(file_list):
        return jsonify(error='out of range'), 400

    fname = file_list[idx]
    img = cv2.imread(os.path.join(data_dir, 'images', fname), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(os.path.join(data_dir, 'masks', fname), cv2.IMREAD_GRAYSCALE)

    # Inference
    img_t = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = model(img_t).argmax(dim=1).squeeze().cpu().numpy()

    # Colorize
    gt_color = colorize_mask(mask)
    pred_color = colorize_mask(pred)

    # Overlay
    img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    overlay = cv2.addWeighted(img_rgb, 0.6, pred_color, 0.4, 0)

    # IoU
    iou_left = compute_iou(pred, mask, 1)
    iou_right = compute_iou(pred, mask, 2)
    mean_iou = (iou_left + iou_right) / 2

    return jsonify(
        filename=fname,
        idx=idx,
        total=len(file_list),
        input=img_to_b64(img),
        gt=img_to_b64(gt_color, is_color=True),
        pred=img_to_b64(pred_color, is_color=True),
        overlay=img_to_b64(overlay, is_color=True),
        iou_left=round(iou_left, 4),
        iou_right=round(iou_right, 4),
        mean_iou=round(mean_iou, 4),
        left_px=int((mask == 1).sum()),
        right_px=int((mask == 2).sum()),
    )


@app.route('/filter/<ftype>')
def set_filter(ftype):
    load_file_list(data_dir, ftype)
    return jsonify(total=len(file_list), filter=ftype)


HTML_TEMPLATE = r'''<!DOCTYPE html>
<html><head>
<meta charset="UTF-8">
<title>UNet Lane Visualizer</title>
<style>
* { margin:0; padding:0; box-sizing:border-box; }
body { background:#1a1a2e; color:#eee; font-family:'Segoe UI',sans-serif; }
.header { background:#16213e; padding:18px; text-align:center; border-bottom:2px solid #0f3460; }
.header h1 { font-size:1.4em; color:#e94560; }
.header span { color:#888; font-size:0.85em; }
.controls { background:#16213e; padding:12px 20px; display:flex; gap:12px; align-items:center;
            flex-wrap:wrap; justify-content:center; border-bottom:1px solid #0f3460; }
.controls select { background:#1a1a2e; color:#eee; border:1px solid #0f3460; padding:6px 10px; border-radius:4px; }
.controls label { color:#aaa; font-size:0.85em; }
.btn { background:#0f3460; color:white; border:none; padding:8px 18px; border-radius:4px; cursor:pointer; font-size:0.9em; }
.btn:hover { background:#1a4a8a; }
.btn:disabled { opacity:0.3; cursor:not-allowed; }
.btn.accent { background:#e94560; } .btn.accent:hover { background:#c73651; }

.viewer { display:grid; grid-template-columns:repeat(4,1fr); gap:3px; padding:15px; max-width:1400px; margin:0 auto; }
.panel { position:relative; background:#111; border-radius:4px; overflow:hidden; }
.panel img { width:100%; display:block; image-rendering:pixelated; }
.panel .lbl { position:absolute; top:4px; left:4px; background:rgba(0,0,0,0.75); color:#fff;
              padding:2px 8px; border-radius:3px; font-size:0.75em; }

.nav { display:flex; justify-content:center; gap:10px; padding:12px; }
.nav span { line-height:36px; color:#888; min-width:100px; text-align:center; }

.stats { background:#16213e; padding:10px; display:flex; gap:20px; justify-content:center;
         font-size:0.85em; border-top:1px solid #0f3460; flex-wrap:wrap; }
.stats .s { color:#aaa; } .stats .s b { color:#e94560; }
.s-left b { color:#ff7800!important; } .s-right b { color:#0096ff!important; }
.s-iou b { color:#4ecdc4!important; }

.loading { text-align:center; padding:80px; color:#888; }
.loading .spin { display:inline-block; width:28px; height:28px; border:3px solid #333;
                 border-top-color:#e94560; border-radius:50%; animation:sp 0.7s linear infinite; }
@keyframes sp { to { transform:rotate(360deg); } }
</style>
</head><body>

<div class="header">
  <h1>UNet Lane Detection — Live Visualizer</h1>
  <span>Model: <b>{{ model_name }}</b> | {{ total }} images loaded</span>
</div>

<div class="controls">
  <label>Filter:
    <select id="filter" onchange="setFilter(this.value)">
      <option value="original">Originals</option>
      <option value="bright">Bright</option>
      <option value="dark">Dark</option>
      <option value="noise">Noise</option>
      <option value="blur">Blur</option>
      <option value="flip">Flipped</option>
      <option value="lowcon">Low Contrast</option>
      <option value="highcon">High Contrast</option>
      <option value="all">All</option>
    </select>
  </label>
  <button class="btn" onclick="goRandom()">Random</button>
</div>

<div id="viewer" class="viewer">
  <div class="loading"><div class="spin"></div><p>Loading...</p></div>
</div>

<div class="nav">
  <button class="btn" id="bF" onclick="go(0)">|&lt;</button>
  <button class="btn" id="bP" onclick="go(idx-1)">&lt; Prev</button>
  <span id="counter">-</span>
  <button class="btn" id="bN" onclick="go(idx+1)">Next &gt;</button>
  <button class="btn" id="bL" onclick="go(total-1)">&gt;|</button>
</div>

<div class="stats" id="stats">
  <div class="s">File: <b id="sFile">-</b></div>
  <div class="s s-left">Left: <b id="sLeft">-</b>px</div>
  <div class="s s-right">Right: <b id="sRight">-</b>px</div>
  <div class="s s-iou">IoU L: <b id="sIoUL">-</b></div>
  <div class="s s-iou">IoU R: <b id="sIoUR">-</b></div>
  <div class="s s-iou">Mean: <b id="sMean">-</b></div>
</div>

<script>
let idx = 0, total = {{ total }};

function go(i) {
  if (i < 0 || i >= total) return;
  idx = i;
  document.getElementById('viewer').innerHTML = '<div class="loading"><div class="spin"></div></div>';
  fetch('/predict/' + idx).then(r => r.json()).then(d => {
    if (d.error) return;
    total = d.total;
    const v = document.getElementById('viewer');
    v.innerHTML = '';
    [{l:'Input',k:'input'},{l:'Ground Truth',k:'gt'},{l:'Prediction',k:'pred'},{l:'Overlay',k:'overlay'}].forEach(p => {
      const div = document.createElement('div'); div.className = 'panel';
      const img = document.createElement('img'); img.src = 'data:image/png;base64,' + d[p.k];
      const lbl = document.createElement('div'); lbl.className = 'lbl'; lbl.textContent = p.l;
      div.appendChild(img); div.appendChild(lbl); v.appendChild(div);
    });
    document.getElementById('counter').textContent = (idx+1) + ' / ' + total;
    document.getElementById('sFile').textContent = d.filename;
    document.getElementById('sLeft').textContent = d.left_px;
    document.getElementById('sRight').textContent = d.right_px;
    document.getElementById('sIoUL').textContent = d.iou_left.toFixed(4);
    document.getElementById('sIoUR').textContent = d.iou_right.toFixed(4);
    document.getElementById('sMean').textContent = d.mean_iou.toFixed(4);
    document.getElementById('bP').disabled = idx === 0;
    document.getElementById('bF').disabled = idx === 0;
    document.getElementById('bN').disabled = idx >= total - 1;
    document.getElementById('bL').disabled = idx >= total - 1;
  });
}

function goRandom() { go(Math.floor(Math.random() * total)); }

function setFilter(f) {
  fetch('/filter/' + f).then(r => r.json()).then(d => {
    total = d.total;
    idx = 0;
    go(0);
  });
}

document.addEventListener('keydown', e => {
  if (e.key === 'ArrowRight' || e.key === 'd') go(idx+1);
  else if (e.key === 'ArrowLeft' || e.key === 'a') go(idx-1);
  else if (e.key === 'r') goRandom();
});

go(0);
</script>
</body></html>'''


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='v2', choices=['v2', 'v3', 'v4', 'v42ft', 'v43ft'])
    parser.add_argument('--data', default=os.path.join(BASE_DIR, 'data'))
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--filter', default='original')
    args = parser.parse_args()

    load_model(args.model)
    load_file_list(args.data, args.filter)
    app.config['MODEL_VERSION'] = args.model

    print(f'\nOpen http://localhost:{args.port}')
    app.run(host='0.0.0.0', port=args.port, debug=False)
