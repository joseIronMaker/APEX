#!/usr/bin/env python3
"""
Label Reviewer — QC tool for auto-labeled lane data.
Browse images+masks, delete bad pairs with confirmation.
Usage: python3 label_reviewer.py [data_dir]
Opens at http://localhost:8090
"""

import os
import sys
import json
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
import cv2
import numpy as np
from io import BytesIO

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "/home/jose/APEX/unet_training/lane_data"
IMG_DIR = os.path.join(DATA_DIR, "images")
MASK_DIR = os.path.join(DATA_DIR, "masks")

def get_file_list():
    files = sorted(f for f in os.listdir(IMG_DIR) if f.endswith(".png"))
    return files

def make_preview(fname):
    img = cv2.imread(os.path.join(IMG_DIR, fname), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(os.path.join(MASK_DIR, fname), cv2.IMREAD_GRAYSCALE)
    if img is None or mask is None:
        return None

    h, w = img.shape
    img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    # Colorize mask
    mask_color = np.zeros((h, w, 3), dtype=np.uint8)
    mask_color[mask == 1] = (0, 255, 0)
    mask_color[mask == 2] = (0, 0, 255)

    # Overlay
    overlay = cv2.addWeighted(img_bgr, 0.5, mask_color, 0.5, 0)

    # Scale up 3x for visibility
    scale = 3
    img_big = cv2.resize(img_bgr, (w*scale, h*scale), interpolation=cv2.INTER_NEAREST)
    mask_big = cv2.resize(mask_color, (w*scale, h*scale), interpolation=cv2.INTER_NEAREST)
    overlay_big = cv2.resize(overlay, (w*scale, h*scale), interpolation=cv2.INTER_NEAREST)

    combined = np.hstack([img_big, mask_big, overlay_big])
    _, jpeg = cv2.imencode('.jpg', combined, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return jpeg.tobytes()

HTML = '''<!DOCTYPE html>
<html><head><meta charset="UTF-8">
<title>Label Reviewer</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { background: #0d1117; color: #c9d1d9; font-family: 'Segoe UI', monospace;
       display: flex; flex-direction: column; align-items: center; padding: 16px; }
h1 { color: #f0883e; margin-bottom: 12px; }
.info { color: #8b949e; margin-bottom: 8px; font-size: 0.9em; }
.preview { border: 2px solid #30363d; border-radius: 8px; margin-bottom: 12px; max-width: 100%; }
.labels { display: flex; gap: 0; margin-bottom: 12px; width: 1152px; max-width: 100%; }
.labels span { flex: 1; text-align: center; color: #8b949e; font-size: 0.8em; }
.controls { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; justify-content: center; }
.btn { padding: 10px 28px; border: 2px solid #30363d; border-radius: 8px;
       font-size: 1em; cursor: pointer; font-weight: bold; color: #fff; }
.btn-nav { background: #1f6feb; border-color: #388bfd; }
.btn-nav:hover { background: #388bfd; }
.btn-del { background: #da3633; border-color: #f85149; }
.btn-del:hover { background: #f85149; }
.btn-del.confirm { background: #f0883e; border-color: #f0883e; animation: pulse 0.5s; }
@keyframes pulse { 0%,100% { transform: scale(1); } 50% { transform: scale(1.05); } }
.counter { color: #f0883e; font-size: 1.1em; font-weight: bold; min-width: 120px; text-align: center; }
.filename { color: #8b949e; font-size: 0.85em; }
.deleted-msg { color: #f85149; font-weight: bold; font-size: 1em; min-height: 1.5em; margin-bottom: 8px; }
.jump { display: flex; gap: 6px; align-items: center; }
.jump input { width: 70px; background: #0d1117; color: #f0883e; border: 1px solid #30363d;
              border-radius: 4px; text-align: center; font-size: 0.9em; padding: 6px; }
.jump button { padding: 6px 12px; }
kbd { background: #21262d; border: 1px solid #30363d; border-radius: 3px;
      padding: 2px 6px; font-size: 0.8em; color: #8b949e; }
.shortcuts { color: #484f58; font-size: 0.75em; margin-top: 12px; }
</style></head>
<body>
<h1>Label Reviewer</h1>
<div class="info" id="info">Loading...</div>
<div class="deleted-msg" id="delMsg"></div>
<img class="preview" id="preview" src="" alt="preview" />
<div class="labels"><span>Original</span><span>Mask (green=L, red=R)</span><span>Overlay</span></div>
<div class="controls">
  <button class="btn btn-nav" onclick="go(-1)">&larr; Prev</button>
  <div class="counter" id="counter">-</div>
  <button class="btn btn-nav" onclick="go(1)">Next &rarr;</button>
  <button class="btn btn-del" id="delBtn" onclick="delCurrent()">Delete</button>
  <div class="jump">
    <input type="number" id="jumpInput" min="1" placeholder="#">
    <button class="btn btn-nav jump" onclick="jumpTo()">Go</button>
  </div>
</div>
<div class="shortcuts">
  <kbd>&larr;</kbd> prev &nbsp; <kbd>&rarr;</kbd> next &nbsp; <kbd>D</kbd> delete &nbsp; <kbd>G</kbd> go to #
</div>

<script>
let files = [];
let idx = 0;
let confirmDelete = false;
let totalDeleted = 0;

async function loadFiles() {
  const r = await fetch('/api/files');
  files = await r.json();
  idx = 0;
  show();
}

function show() {
  if (files.length === 0) {
    document.getElementById('info').textContent = 'No images found';
    return;
  }
  if (idx < 0) idx = 0;
  if (idx >= files.length) idx = files.length - 1;
  confirmDelete = false;
  let btn = document.getElementById('delBtn');
  btn.textContent = 'Delete';
  btn.className = 'btn btn-del';
  document.getElementById('delMsg').textContent = '';
  document.getElementById('counter').textContent = (idx+1) + ' / ' + files.length;
  document.getElementById('info').textContent = files[idx] + (totalDeleted ? '  (deleted: ' + totalDeleted + ')' : '');
  document.getElementById('preview').src = '/api/preview?f=' + files[idx] + '&t=' + Date.now();
}

function go(delta) {
  idx += delta;
  show();
}

function jumpTo() {
  let v = parseInt(document.getElementById('jumpInput').value);
  if (v >= 1 && v <= files.length) { idx = v - 1; show(); }
}

async function delCurrent() {
  if (!confirmDelete) {
    confirmDelete = true;
    let btn = document.getElementById('delBtn');
    btn.textContent = 'Confirm?';
    btn.className = 'btn btn-del confirm';
    return;
  }
  const fname = files[idx];
  const r = await fetch('/api/delete', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({file: fname})
  });
  const d = await r.json();
  if (d.ok) {
    files.splice(idx, 1);
    totalDeleted++;
    document.getElementById('delMsg').textContent = 'Deleted: ' + fname;
    if (idx >= files.length) idx = files.length - 1;
    show();
    document.getElementById('delMsg').textContent = 'Deleted: ' + fname;
  }
}

document.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT') return;
  if (e.key === 'ArrowLeft') go(-1);
  else if (e.key === 'ArrowRight') go(1);
  else if (e.key === 'd' || e.key === 'D') delCurrent();
  else if (e.key === 'g' || e.key === 'G') document.getElementById('jumpInput').focus();
});

loadFiles();
</script>
</body></html>'''


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            self._html(HTML)
        elif self.path == '/api/files':
            self._json(get_file_list())
        elif self.path.startswith('/api/preview'):
            fname = self.path.split('f=')[1].split('&')[0] if 'f=' in self.path else ''
            data = make_preview(fname)
            if data:
                self.send_response(200)
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', len(data))
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_response(404)
                self.end_headers()
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        length = int(self.headers.get('Content-Length', 0))
        body = json.loads(self.rfile.read(length)) if length else {}

        if self.path == '/api/delete':
            fname = body.get('file', '')
            img_path = os.path.join(IMG_DIR, fname)
            mask_path = os.path.join(MASK_DIR, fname)
            try:
                if os.path.exists(img_path): os.remove(img_path)
                if os.path.exists(mask_path): os.remove(mask_path)
                self._json({'ok': True})
            except Exception as e:
                self._json({'ok': False, 'error': str(e)})
        else:
            self.send_response(404)
            self.end_headers()

    def _html(self, content):
        self.send_response(200)
        self.send_header('Content-Type', 'text/html')
        self.end_headers()
        self.wfile.write(content.encode())

    def _json(self, data):
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def log_message(self, *args):
        pass


class ThreadedServer(ThreadingMixIn, HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


if __name__ == '__main__':
    port = 8090
    print(f"Label Reviewer: {len(get_file_list())} images in {DATA_DIR}")
    print(f"Open http://localhost:{port}")
    print("Keys: ← prev | → next | D delete | G jump")
    ThreadedServer(('0.0.0.0', port), Handler).serve_forever()
