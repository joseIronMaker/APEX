#!/usr/bin/env python3
"""
bbox_reviewer.py — Visualize and edit crosswalk bbox labels.

Browse 128x128 bird-eye images with bbox overlay. Filter by pos/neg/all.
Click-drag on image to redraw bbox (auto-saves). Keys for fast triage.

Usage: python3 bbox_reviewer.py [data_dir]
Opens at http://localhost:8091
"""

import os
import sys
import json
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
from urllib.parse import urlparse, parse_qs
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from auto_label_crosswalk import detect_bbox

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else '/home/jose/APEX/crosswalk_training/data'
IMG_DIR = os.path.join(DATA_DIR, 'images')
LBL_DIR = os.path.join(DATA_DIR, 'labels')
SCALE = 4
DISPLAY = 128 * SCALE
PORT = 8091


def get_all_files():
    return sorted(f for f in os.listdir(IMG_DIR) if f.endswith('.png'))


def read_label(fname):
    p = os.path.join(LBL_DIR, fname.replace('.png', '.txt'))
    if not os.path.exists(p):
        return [0.0, 0.0, 0.0, 0.0, 0.0]
    try:
        with open(p) as f:
            vals = f.readline().strip().split()
        vals = [float(v) for v in vals[:5]]
        while len(vals) < 5:
            vals.append(0.0)
        return vals
    except Exception:
        return [0.0, 0.0, 0.0, 0.0, 0.0]


def write_label(fname, conf, cx, cy, w, h):
    p = os.path.join(LBL_DIR, fname.replace('.png', '.txt'))
    with open(p, 'w') as f:
        f.write(f"{conf:.1f} {cx:.4f} {cy:.4f} {w:.4f} {h:.4f}\n")


def make_preview(fname):
    img = cv2.imread(os.path.join(IMG_DIR, fname), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    h, w = img.shape
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    vis = cv2.resize(vis, (w * SCALE, h * SCALE), interpolation=cv2.INTER_NEAREST)

    conf, cx, cy, bw, bh = read_label(fname)
    if conf > 0:
        x1 = int((cx - bw / 2) * w * SCALE)
        y1 = int((cy - bh / 2) * h * SCALE)
        x2 = int((cx + bw / 2) * w * SCALE)
        y2 = int((cy + bh / 2) * h * SCALE)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(vis, 'CROSSWALK', (max(x1, 4), max(y1 - 8, 16)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    else:
        cv2.rectangle(vis, (3, 3), (w * SCALE - 3, h * SCALE - 3),
                      (60, 60, 200), 2)
        cv2.putText(vis, 'NO CROSSWALK', (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 100, 220), 2)

    _, jpeg = cv2.imencode('.jpg', vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return jpeg.tobytes()


def get_stats():
    files = get_all_files()
    pos = neg = 0
    for f in files:
        if read_label(f)[0] > 0:
            pos += 1
        else:
            neg += 1
    return {'total': len(files), 'pos': pos, 'neg': neg}


HTML = '''<!DOCTYPE html>
<html><head><meta charset="UTF-8">
<title>Crosswalk BBox Reviewer</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { background: #0d1117; color: #c9d1d9; font-family: 'Segoe UI', monospace;
       display: flex; flex-direction: column; align-items: center; padding: 14px; }
h1 { color: #f0883e; margin-bottom: 6px; font-size: 1.25em; }
.stats { color: #8b949e; margin-bottom: 10px; font-size: 0.9em; }
.stats b { color: #58a6ff; }
.pos { color: #3fb950; }
.neg { color: #f85149; }
.filters { display: flex; gap: 8px; margin-bottom: 8px; }
.fbtn { padding: 6px 14px; background: #21262d; color: #c9d1d9;
        border: 1px solid #30363d; border-radius: 6px; cursor: pointer; font-size: 0.85em; }
.fbtn.active { background: #1f6feb; border-color: #388bfd; color: #fff; }
.info { color: #8b949e; margin-bottom: 4px; font-size: 0.85em; min-height: 1.1em; }
.msg { color: #3fb950; font-weight: bold; font-size: 0.9em; min-height: 1.3em; margin-bottom: 4px; }
.msg.err { color: #f85149; }
.container { position: relative; margin-bottom: 10px; border: 2px solid #30363d; border-radius: 8px; overflow: hidden; }
canvas { display: block; cursor: crosshair; background: #000; }
.controls { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; justify-content: center; margin-bottom: 6px; }
.btn { padding: 8px 16px; border: 2px solid #30363d; border-radius: 6px;
       font-size: 0.9em; cursor: pointer; font-weight: bold; color: #fff; background: #21262d; }
.btn-nav { background: #1f6feb; border-color: #388bfd; }
.btn-pos { background: #238636; border-color: #3fb950; }
.btn-neg { background: #6e7681; border-color: #8b949e; }
.btn-del { background: #da3633; border-color: #f85149; }
.btn:hover { filter: brightness(1.2); }
.counter { color: #f0883e; font-size: 1em; font-weight: bold; min-width: 90px; text-align: center; }
.jump { display: flex; gap: 5px; align-items: center; }
.jump input { width: 66px; background: #0d1117; color: #f0883e; border: 1px solid #30363d;
              border-radius: 4px; text-align: center; font-size: 0.9em; padding: 5px; }
.shortcuts { color: #484f58; font-size: 0.72em; margin-top: 6px; text-align: center; }
kbd { background: #21262d; border: 1px solid #30363d; border-radius: 3px;
      padding: 1px 5px; font-size: 0.85em; color: #8b949e; }
</style></head>
<body>
<h1>Crosswalk BBox Reviewer</h1>
<div class="stats" id="stats">Loading...</div>
<div class="filters">
  <button class="fbtn active" data-mode="all" onclick="setFilter('all', this)">All</button>
  <button class="fbtn" data-mode="pos" onclick="setFilter('pos', this)">Positives</button>
  <button class="fbtn" data-mode="neg" onclick="setFilter('neg', this)">Negatives</button>
</div>
<div class="info" id="info">-</div>
<div class="msg" id="msg"></div>
<div class="container">
  <canvas id="canvas" width="512" height="512"></canvas>
</div>
<div class="controls">
  <button class="btn btn-nav" onclick="go(-1)">&larr; Prev</button>
  <div class="counter" id="counter">-</div>
  <button class="btn btn-nav" onclick="go(1)">Next &rarr;</button>
  <button class="btn btn-pos" onclick="markPos()">Mark POS</button>
  <button class="btn btn-neg" onclick="markNeg()">Mark NEG</button>
  <button class="btn btn-del" onclick="delCurrent()">Delete</button>
  <div class="jump">
    <input type="number" id="jumpInput" min="1" placeholder="#">
    <button class="btn btn-nav" onclick="jumpTo()">Go</button>
  </div>
</div>
<div class="shortcuts">
  <kbd>&larr;</kbd> prev &nbsp; <kbd>&rarr;</kbd> next &nbsp;
  <kbd>P</kbd> mark pos &nbsp; <kbd>N</kbd> mark neg &nbsp;
  <kbd>D</kbd> delete &nbsp; <kbd>F</kbd> cycle filter &nbsp; <kbd>G</kbd> jump
  <br>Click-drag on image to redraw bbox (auto-saves)
</div>

<script>
let files = [];
let idx = 0;
let filterMode = 'all';
let curImage = new Image();
let dragging = false;
let dragStart = null;
let dragEnd = null;
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const W = 512, H = 512;

async function refresh() {
  const r = await fetch('/api/files?filter=' + filterMode);
  files = await r.json();
  if (idx >= files.length) idx = Math.max(0, files.length - 1);
  if (idx < 0) idx = 0;
  await loadStats();
  show();
}

async function loadStats() {
  const r = await fetch('/api/stats');
  const s = await r.json();
  document.getElementById('stats').innerHTML =
    'Total: <b>' + s.total + '</b> &nbsp; ' +
    'Pos: <span class="pos">' + s.pos + '</span> &nbsp; ' +
    'Neg: <span class="neg">' + s.neg + '</span>';
}

function setFilter(mode, btn) {
  filterMode = mode;
  document.querySelectorAll('.fbtn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  idx = 0;
  refresh();
}

function show() {
  if (files.length === 0) {
    ctx.fillStyle = '#0d1117';
    ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = '#8b949e';
    ctx.font = '20px monospace';
    ctx.fillText('No images in filter', 160, H/2);
    document.getElementById('counter').textContent = '0 / 0';
    document.getElementById('info').textContent = '-';
    return;
  }
  document.getElementById('counter').textContent = (idx+1) + ' / ' + files.length;
  document.getElementById('info').textContent = files[idx];
  curImage = new Image();
  curImage.onload = () => { ctx.drawImage(curImage, 0, 0, W, H); };
  curImage.src = '/api/preview?f=' + encodeURIComponent(files[idx]) + '&t=' + Date.now();
}

function go(delta) {
  if (files.length === 0) return;
  idx += delta;
  if (idx < 0) idx = 0;
  if (idx >= files.length) idx = files.length - 1;
  show();
}

function jumpTo() {
  let v = parseInt(document.getElementById('jumpInput').value);
  if (v >= 1 && v <= files.length) { idx = v - 1; show(); }
}

function msg(text, err) {
  const el = document.getElementById('msg');
  el.textContent = text;
  el.className = err ? 'msg err' : 'msg';
  setTimeout(() => { el.textContent = ''; }, 1800);
}

async function markPos() {
  if (files.length === 0) return;
  const cur = files[idx];
  const r = await fetch('/api/mark_pos', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({file: cur})
  });
  const d = await r.json();
  if (d.ok) {
    msg(d.detected ? 'POS (auto bbox)' : 'POS (placeholder — click-drag to fix)');
    await loadStats();
    if (filterMode === 'neg') {
      // item left the list
      files.splice(idx, 1);
      if (idx >= files.length) idx = Math.max(0, files.length - 1);
    }
    show();
  } else {
    msg('Error: ' + (d.error || ''), true);
  }
}

async function markNeg() {
  if (files.length === 0) return;
  const cur = files[idx];
  const r = await fetch('/api/mark_neg', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({file: cur})
  });
  const d = await r.json();
  if (d.ok) {
    msg('NEG');
    await loadStats();
    if (filterMode === 'pos') {
      files.splice(idx, 1);
      if (idx >= files.length) idx = Math.max(0, files.length - 1);
    }
    show();
  }
}

async function delCurrent() {
  if (files.length === 0) return;
  const cur = files[idx];
  if (!confirm('Delete ' + cur + '?')) return;
  const r = await fetch('/api/delete', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({file: cur})
  });
  const d = await r.json();
  if (d.ok) {
    msg('Deleted');
    files.splice(idx, 1);
    if (idx >= files.length) idx = Math.max(0, files.length - 1);
    await loadStats();
    show();
  }
}

canvas.addEventListener('mousedown', (e) => {
  if (files.length === 0) return;
  const rect = canvas.getBoundingClientRect();
  dragStart = {x: e.clientX - rect.left, y: e.clientY - rect.top};
  dragEnd = {...dragStart};
  dragging = true;
});
canvas.addEventListener('mousemove', (e) => {
  if (!dragging) return;
  const rect = canvas.getBoundingClientRect();
  dragEnd = {x: e.clientX - rect.left, y: e.clientY - rect.top};
  ctx.drawImage(curImage, 0, 0, W, H);
  ctx.strokeStyle = '#f0883e';
  ctx.lineWidth = 3;
  ctx.strokeRect(dragStart.x, dragStart.y,
                 dragEnd.x - dragStart.x, dragEnd.y - dragStart.y);
});
canvas.addEventListener('mouseup', async () => {
  if (!dragging) return;
  dragging = false;
  const x1 = Math.max(0, Math.min(W, Math.min(dragStart.x, dragEnd.x)));
  const y1 = Math.max(0, Math.min(H, Math.min(dragStart.y, dragEnd.y)));
  const x2 = Math.max(0, Math.min(W, Math.max(dragStart.x, dragEnd.x)));
  const y2 = Math.max(0, Math.min(H, Math.max(dragStart.y, dragEnd.y)));
  if (x2 - x1 < 8 || y2 - y1 < 8) { show(); return; }
  const cx = ((x1 + x2) / 2) / W;
  const cy = ((y1 + y2) / 2) / H;
  const bw = (x2 - x1) / W;
  const bh = (y2 - y1) / H;
  const r = await fetch('/api/set_bbox', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({file: files[idx], cx, cy, w: bw, h: bh})
  });
  const d = await r.json();
  if (d.ok) {
    msg('BBox saved');
    await loadStats();
    if (filterMode === 'neg') {
      files.splice(idx, 1);
      if (idx >= files.length) idx = Math.max(0, files.length - 1);
    }
    show();
  } else {
    msg('Save error', true);
    show();
  }
});

document.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT') return;
  if (e.key === 'ArrowLeft') go(-1);
  else if (e.key === 'ArrowRight') go(1);
  else if (e.key === 'p' || e.key === 'P') markPos();
  else if (e.key === 'n' || e.key === 'N') markNeg();
  else if (e.key === 'd' || e.key === 'D') delCurrent();
  else if (e.key === 'g' || e.key === 'G') { e.preventDefault(); document.getElementById('jumpInput').focus(); }
  else if (e.key === 'f' || e.key === 'F') {
    const modes = ['all', 'pos', 'neg'];
    const next = modes[(modes.indexOf(filterMode) + 1) % 3];
    const btn = document.querySelector('.fbtn[data-mode="' + next + '"]');
    setFilter(next, btn);
  }
});

refresh();
</script>
</body></html>
'''


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        if parsed.path == '/':
            self._html(HTML)
        elif parsed.path == '/api/files':
            mode = qs.get('filter', ['all'])[0]
            all_files = get_all_files()
            if mode == 'pos':
                files = [f for f in all_files if read_label(f)[0] > 0]
            elif mode == 'neg':
                files = [f for f in all_files if read_label(f)[0] <= 0]
            else:
                files = all_files
            self._json(files)
        elif parsed.path == '/api/stats':
            self._json(get_stats())
        elif parsed.path == '/api/preview':
            fname = qs.get('f', [''])[0]
            data = make_preview(fname)
            if data:
                try:
                    self.send_response(200)
                    self.send_header('Content-Type', 'image/jpeg')
                    self.send_header('Content-Length', str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_response(404)
                self.end_headers()
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        length = int(self.headers.get('Content-Length', 0))
        body = json.loads(self.rfile.read(length)) if length else {}

        if self.path == '/api/mark_pos':
            fname = body.get('file', '')
            img = cv2.imread(os.path.join(IMG_DIR, fname), cv2.IMREAD_GRAYSCALE)
            if img is None:
                self._json({'ok': False, 'error': 'read fail'})
                return
            conf, cx, cy, w, h = detect_bbox(img)
            if conf > 0:
                detected = True
            else:
                prev = read_label(fname)
                if prev[0] > 0:
                    cx, cy, w, h = prev[1], prev[2], prev[3], prev[4]
                else:
                    cx, cy, w, h = 0.5, 0.65, 0.65, 0.25
                detected = False
            write_label(fname, 1.0, cx, cy, w, h)
            self._json({'ok': True, 'detected': detected})

        elif self.path == '/api/mark_neg':
            fname = body.get('file', '')
            write_label(fname, 0.0, 0.0, 0.0, 0.0, 0.0)
            self._json({'ok': True})

        elif self.path == '/api/set_bbox':
            fname = body.get('file', '')
            cx = float(body.get('cx', 0))
            cy = float(body.get('cy', 0))
            w = float(body.get('w', 0))
            h = float(body.get('h', 0))
            write_label(fname, 1.0, cx, cy, w, h)
            self._json({'ok': True})

        elif self.path == '/api/delete':
            fname = body.get('file', '')
            try:
                img_p = os.path.join(IMG_DIR, fname)
                lbl_p = os.path.join(LBL_DIR, fname.replace('.png', '.txt'))
                if os.path.exists(img_p):
                    os.remove(img_p)
                if os.path.exists(lbl_p):
                    os.remove(lbl_p)
                self._json({'ok': True})
            except Exception as e:
                self._json({'ok': False, 'error': str(e)})
        else:
            self.send_response(404)
            self.end_headers()

    def _html(self, content):
        enc = content.encode()
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(enc)))
        self.end_headers()
        self.wfile.write(enc)

    def _json(self, data):
        enc = json.dumps(data).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(enc)))
        self.end_headers()
        self.wfile.write(enc)

    def log_message(self, *args):
        pass


class ThreadedServer(ThreadingMixIn, HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


if __name__ == '__main__':
    s = get_stats()
    print(f"BBox Reviewer: {s['total']} images ({s['pos']} pos, {s['neg']} neg) in {DATA_DIR}")
    print(f"Open http://localhost:{PORT}")
    print("Keys: <- prev | -> next | P pos | N neg | D del | F filter | G jump")
    ThreadedServer(('0.0.0.0', PORT), Handler).serve_forever()
