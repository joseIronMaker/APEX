#!/usr/bin/env python3
"""
Signals web server — port 8086.
Prueba 1: Lane detection + YOLO stop sign + classical crosswalk.
Two MJPEG streams (lane + traffic debug) + START/STOP + CW/CCW + param tuning.
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, UInt8
from cv_bridge import CvBridge
import cv2
import json
import os
from rcl_interfaces.srv import SetParameters
from rcl_interfaces.msg import Parameter as RosParameter, ParameterValue, ParameterType
import threading
import socket
import time
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn

bridge = CvBridge()

# Frame buffers
_lane_buf = [None]
_lane_id = [0]
lane_lock = threading.Lock()

_traffic_buf = [None]
_traffic_id = [0]
traffic_lock = threading.Lock()

_crosswalk_buf = [None]
_crosswalk_id = [0]
crosswalk_lock = threading.Lock()

# Detection state
detect_state = {'event': 0, 'stop_sign': False, 'crosswalk': False,
                'stop_count': 0, 'cross_count': 0}
detect_lock = threading.Lock()

ros_node = None

HTML_PAGE = '''<!DOCTYPE html>
<html><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>APEX Prueba 1 — Señales</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { background: #0d1117; color: #c9d1d9; font-family: 'Segoe UI', monospace;
       display: flex; flex-direction: column; align-items: center; padding: 8px; }
h1 { color: #f0883e; font-size: 1.2em; padding: 8px 0; }

.nav-bar { width: 100%; max-width: 960px; background: #161b22; border: 1px solid #30363d;
           border-radius: 8px; padding: 12px; display: flex; align-items: center;
           justify-content: center; gap: 16px; margin-bottom: 8px; flex-wrap: wrap; }
.start-btn { padding: 10px 32px; background: #238636; color: #fff; border: 2px solid #2ea043;
             border-radius: 8px; font-size: 1em; cursor: pointer; font-weight: bold; }
.start-btn:hover { background: #2ea043; }
.stop-btn { padding: 10px 32px; background: #da3633; color: #fff; border: 2px solid #f85149;
            border-radius: 8px; font-size: 1em; cursor: pointer; font-weight: bold; }
.stop-btn:hover { background: #f85149; }
.dir-btn { padding: 10px 20px; background: #1f6feb; color: #fff; border: 2px solid #388bfd;
           border-radius: 8px; font-size: 1em; cursor: pointer; font-weight: bold; }
.dir-btn:hover { background: #388bfd; }
.dir-btn.ccw { background: #6e40c9; border-color: #8b5cf6; }
.dir-btn.ccw:hover { background: #8b5cf6; }
.motors-btn { padding: 10px 20px; background: #6e7681; color: #fff; border: 2px solid #8b949e;
              border-radius: 8px; font-size: 1em; cursor: pointer; font-weight: bold; }
.motors-btn:hover { background: #8b949e; }
.motors-btn.armed { background: #da3633; border-color: #f85149;
                    animation: pulse-warn 1s infinite; }
.motors-btn.armed:hover { background: #f85149; }
@keyframes pulse-warn { 0%,100%{box-shadow:0 0 0 0 rgba(248,81,73,.7);} 50%{box-shadow:0 0 0 8px rgba(248,81,73,0);} }
.nav-status { font-size: 1.1em; font-weight: bold; min-width: 110px; text-align: center; }
.nav-status.stopped { color: #f85149; }
.nav-status.running { color: #3fb950; }

/* Detection status */
.detect-bar { width: 100%; max-width: 960px; background: #161b22; border: 1px solid #30363d;
              border-radius: 8px; padding: 10px 16px; margin-bottom: 8px;
              display: flex; justify-content: space-around; flex-wrap: wrap; gap: 8px; }
.detect-item { text-align: center; min-width: 120px; }
.detect-label { font-size: 0.75em; color: #8b949e; }
.detect-val { font-size: 1.3em; font-weight: bold; font-family: monospace; }
.detect-val.none { color: #484f58; }
.detect-val.active { color: #f85149; animation: pulse 0.5s infinite alternate; }
.detect-val.ok { color: #3fb950; }
@keyframes pulse { from { opacity: 1; } to { opacity: 0.5; } }

.fsm-badge { display: inline-block; padding: 4px 14px; border-radius: 12px;
             font-size: 0.9em; font-weight: bold; }
.fsm-badge.DRIVING { background: #238636; color: #fff; }
.fsm-badge.STOPPING { background: #da3633; color: #fff; }
.fsm-badge.WAITING { background: #9e6a03; color: #fff; }
.fsm-badge.RESUMING { background: #1f6feb; color: #fff; }

.streams { width: 100%; max-width: 960px; display: flex; gap: 8px; margin-bottom: 8px; }
.stream-box { flex: 1; min-width: 0; }
.stream-box img { width: 100%; border: 2px solid #30363d; border-radius: 6px;
                  display: block; background: #161b22; min-height: 120px; }
.stream-title { color: #8b949e; font-size: 0.75em; text-align: center; padding: 2px 0; }

.panel { width: 100%; max-width: 960px; background: #161b22;
         border: 1px solid #30363d; border-radius: 8px; padding: 16px; }
.panel h2 { color: #f0883e; font-size: 0.95em; margin-bottom: 12px;
            border-bottom: 1px solid #30363d; padding-bottom: 6px; }
.param-group { margin-bottom: 10px; }
.param-group label { display: flex; justify-content: space-between;
                     font-size: 0.85em; margin-bottom: 4px; color: #8b949e; }
.param-group label span.val { color: #f0883e; font-weight: bold; font-size: 1.1em; }
.slider-row { display: flex; align-items: center; gap: 8px; }
.slider-row input[type=range] { flex: 1; height: 6px; -webkit-appearance: none;
                    background: #30363d; border-radius: 3px; outline: none; }
.slider-row input[type=range]::-webkit-slider-thumb { -webkit-appearance: none; width: 16px;
    height: 16px; border-radius: 50%; background: #f0883e; cursor: pointer; }
.slider-row input[type=number] { width: 72px; background: #0d1117; color: #f0883e;
    border: 1px solid #30363d; border-radius: 4px; text-align: center;
    font-size: 0.85em; padding: 4px; }
.hint { color: #484f58; font-size: 0.7em; margin-top: 2px; font-style: italic; }
.status { font-size: 0.85em; color: #3fb950; margin-top: 10px; min-height: 1.2em;
          text-align: center; font-weight: bold; }
@media (max-width: 640px) { .streams { flex-direction: column; } }
</style></head>
<body>
<h1>APEX Prueba 1 — Señales de Transito</h1>

<div class="nav-bar">
  <button class="start-btn" onclick="navControl('start')">START</button>
  <div class="nav-status stopped" id="navStatus">STOPPED</div>
  <button class="stop-btn" onclick="navControl('stop')">STOP</button>
  <div style="border-left: 2px solid #30363d; height: 30px; margin: 0 4px;"></div>
  <button class="motors-btn" id="motorsBtn" onclick="toggleMotors()" title="Gate cmd_vel: SAFE = robot quieto, ARMED = robot puede moverse">&#x1F512; MOTORS SAFE</button>
  <div style="border-left: 2px solid #30363d; height: 30px; margin: 0 4px;"></div>
  <button class="dir-btn" id="dirBtn" onclick="toggleDirection()">CW &#x27F3;</button>
</div>

<div style="width:100%;max-width:960px;font-size:.78em;color:#8b949e;text-align:center;margin-bottom:8px;">
  <strong>START</strong> activa el FSM (deteccion + luces). <strong>MOTORS</strong> es un toggle separado:
  el robot solo se mueve si START + MOTORS estan ambos activos.
</div>

<div class="detect-bar">
  <div class="detect-item">
    <div class="detect-label">ESTADO</div>
    <div><span class="fsm-badge DRIVING" id="fsmBadge">DRIVING</span></div>
  </div>
  <div class="detect-item">
    <div class="detect-label">STOP SIGN</div>
    <div class="detect-val none" id="d_stop">0 / 5</div>
  </div>
  <div class="detect-item">
    <div class="detect-label">CROSSWALK</div>
    <div class="detect-val none" id="d_cross">0 / 5</div>
  </div>
  <div class="detect-item">
    <div class="detect-label">DETECCION</div>
    <div class="detect-val none" id="d_event">---</div>
  </div>
</div>

<div class="streams">
  <div class="stream-box">
    <div class="stream-title">Lane Detection (U-Net)</div>
    <img src="/stream_lane" alt="Lane" />
  </div>
  <div class="stream-box">
    <div class="stream-title">Traffic Detection (YOLO + CV)</div>
    <img src="/stream_traffic" alt="Traffic" />
  </div>
</div>

<div class="panel">
  <h2>Parameters</h2>

  <div class="param-group">
    <label>Max Speed (m/s) <span class="val" id="v_max_speed">0.25</span></label>
    <div class="slider-row">
      <input type="range" id="max_speed" min="0.05" max="0.4" step="0.01" value="0.25"
             oninput="setParam('master',this,'max_speed')">
      <input type="number" id="n_max_speed" min="0.05" max="0.4" step="0.01" value="0.25"
             onchange="syncParam('master','max_speed',this.value)">
    </div>
  </div>

  <div class="param-group">
    <label>Steer Bias <span class="val" id="v_steer_bias">-0.04</span></label>
    <div class="slider-row">
      <input type="range" id="steer_bias" min="-0.15" max="0.15" step="0.005" value="-0.04"
             oninput="setParam('master',this,'steer_bias')">
      <input type="number" id="n_steer_bias" min="-0.15" max="0.15" step="0.005" value="-0.04"
             onchange="syncParam('master','steer_bias',this.value)">
    </div>
  </div>

  <div class="param-group">
    <label>Wait Time (s) <span class="val" id="v_wait_time">5.00</span></label>
    <div class="slider-row">
      <input type="range" id="wait_time" min="3.0" max="8.0" step="0.5" value="5.00"
             oninput="setParam('master',this,'wait_time')">
      <input type="number" id="n_wait_time" min="3.0" max="8.0" step="0.1" value="5.00"
             onchange="syncParam('master','wait_time',this.value)">
    </div>
    <div class="hint">Segundos detenido ante señal (reglamento: 5s minimo)</div>
  </div>

  <div class="param-group">
    <label>Cooldown (s) <span class="val" id="v_cooldown_time">5.00</span></label>
    <div class="slider-row">
      <input type="range" id="cooldown_time" min="2.0" max="10.0" step="0.5" value="5.00"
             oninput="setParam('master',this,'cooldown_time')">
      <input type="number" id="n_cooldown_time" min="2.0" max="10.0" step="0.1" value="5.00"
             onchange="syncParam('master','cooldown_time',this.value)">
    </div>
    <div class="hint">Segundos ignorando detecciones despues de reanudar</div>
  </div>

  <div class="param-group">
    <label>YOLO Confidence <span class="val" id="v_yolo_conf_thresh">0.15</span></label>
    <div class="slider-row">
      <input type="range" id="yolo_conf_thresh" min="0.1" max="0.9" step="0.05" value="0.15"
             oninput="setParam('traffic',this,'yolo_conf_thresh')">
      <input type="number" id="n_yolo_conf_thresh" min="0.1" max="0.9" step="0.01" value="0.15"
             onchange="syncParam('traffic','yolo_conf_thresh',this.value)">
    </div>
    <div class="hint">Umbral confianza YOLO para stop sign (bajar si no detecta)</div>
  </div>

  <div class="param-group">
    <label>Sign Min Area % <span class="val" id="v_sign_min_area_pct">0.30</span></label>
    <div class="slider-row">
      <input type="range" id="sign_min_area_pct" min="0.1" max="3.0" step="0.05" value="0.30"
             oninput="setParam('traffic',this,'sign_min_area_pct')">
      <input type="number" id="n_sign_min_area_pct" min="0.1" max="3.0" step="0.01" value="0.30"
             onchange="syncParam('traffic','sign_min_area_pct',this.value)">
    </div>
    <div class="hint">% minimo de area del bbox YOLO (bajar = detecta mas lejos / mas chico)</div>
  </div>

  <div class="param-group">
    <label>Lost Sight Time (s) <span class="val" id="v_lost_sight_time">2.00</span></label>
    <div class="slider-row">
      <input type="range" id="lost_sight_time" min="0.5" max="4.0" step="0.1" value="2.00"
             oninput="setParam('master',this,'lost_sight_time')">
      <input type="number" id="n_lost_sight_time" min="0.5" max="4.0" step="0.1" value="2.00"
             onchange="syncParam('master','lost_sight_time',this.value)">
    </div>
    <div class="hint">Sin ver la senal por X seg en APPROACHING -> stop YA (la pasaste)</div>
  </div>

  <div class="param-group">
    <label>Crosswalk Distance Target (m) <span class="val" id="v_crosswalk_distance_target">0.14</span></label>
    <div class="slider-row">
      <input type="range" id="crosswalk_distance_target" min="0.08" max="0.50" step="0.01" value="0.14"
             oninput="setParam('master',this,'crosswalk_distance_target')">
      <input type="number" id="n_crosswalk_distance_target" min="0.08" max="0.50" step="0.01" value="0.14"
             onchange="syncParam('master','crosswalk_distance_target',this.value)">
    </div>
    <div class="hint">Distancia (m) a la que se dispara el STOP en cebra. Mas bajo = mas cerca del cruce</div>
  </div>

  <div class="param-group">
    <label>Cross Trans Thresh <span class="val" id="v_trans_thresh">12</span></label>
    <div class="slider-row">
      <input type="range" id="trans_thresh" min="4" max="20" step="1" value="12"
             oninput="setParam('crosswalk',this,'trans_thresh')">
      <input type="number" id="n_trans_thresh" min="4" max="20" step="1" value="12"
             onchange="syncParam('crosswalk','trans_thresh',this.value)">
    </div>
    <div class="hint">Min transiciones blanco-negro/fila para contar como franja (subir = mas estricto)</div>
  </div>

  <div class="param-group">
    <label>Cross Row Thresh <span class="val" id="v_row_thresh">25</span></label>
    <div class="slider-row">
      <input type="range" id="row_thresh" min="5" max="60" step="1" value="25"
             oninput="setParam('crosswalk',this,'row_thresh')">
      <input type="number" id="n_row_thresh" min="5" max="60" step="1" value="25"
             onchange="syncParam('crosswalk','row_thresh',this.value)">
    </div>
    <div class="hint">Min filas con patron de cebra para confirmar (subir = menos falsos)</div>
  </div>

  <div class="param-group">
    <label>Cross Adaptive C <span class="val" id="v_adaptive_c">-12</span></label>
    <div class="slider-row">
      <input type="range" id="adaptive_c" min="-20" max="0" step="1" value="-12"
             oninput="setParam('crosswalk',this,'adaptive_c')">
      <input type="number" id="n_adaptive_c" min="-20" max="0" step="1" value="-12"
             onchange="syncParam('crosswalk','adaptive_c',this.value)">
    </div>
    <div class="hint">Bias del threshold adaptativo (mas negativo = mas estricto, menos blanco falso)</div>
  </div>

  <div class="status" id="status"></div>
</div>

<script>
let debounce = {};
let currentCW = true;
let motorsArmed = false;

function navControl(action) {
  let st = document.getElementById('navStatus');
  fetch('/nav_control', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({action: action})
  })
  .then(r => r.json())
  .then(d => {
    if (d.ok) {
      let run = (action === 'start');
      st.textContent = run ? 'RUNNING' : 'STOPPED';
      st.className = 'nav-status ' + (run ? 'running' : 'stopped');
    }
  }).catch(() => {});
}

function toggleMotors() {
  let nw = !motorsArmed;
  let msg = nw
    ? 'ARMAR MOTORES?\\n\\nEl robot podra moverse cuando el FSM corra.\\nAsegurate de que la pista este despejada.'
    : 'Desarmar motores (SAFE)?';
  if (!confirm(msg)) return;
  fetch('/set_motors', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({armed: nw})
  }).then(r => r.json()).then(d => {
    if (d.ok) {
      motorsArmed = nw;
      let btn = document.getElementById('motorsBtn');
      btn.textContent = nw ? '\\u26A1 MOTORS ARMED' : '\\uD83D\\uDD12 MOTORS SAFE';
      btn.className = 'motors-btn ' + (nw ? 'armed' : '');
    }
  }).catch(() => {});
}

function toggleDirection() {
  let nw = !currentCW;
  if (!confirm('Cambiar a ' + (nw ? 'CW' : 'CCW') + '?')) return;
  fetch('/set_direction', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({clockwise: nw})
  }).then(r => r.json()).then(d => {
    if (d.ok) {
      currentCW = nw;
      let btn = document.getElementById('dirBtn');
      btn.textContent = nw ? 'CW \\u27F3' : 'CCW \\u27F2';
      btn.className = nw ? 'dir-btn' : 'dir-btn ccw';
      if (d.steer_bias !== undefined) syncParam('master', 'steer_bias', d.steer_bias);
    }
  }).catch(() => {});
}

function syncParam(target, name, value) {
  let el = document.getElementById(name);
  let nel = document.getElementById('n_' + name);
  let vel = document.getElementById('v_' + name);
  if (el) el.value = value;
  if (nel) nel.value = value;
  if (vel) vel.textContent = parseFloat(value).toFixed(name.includes('thresh') && parseFloat(value)>10 ? 0 : 2);
  clearTimeout(debounce[name]);
  debounce[name] = setTimeout(() => {
    fetch('/set_param', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({target: target, name: name, value: parseFloat(value)})
    }).then(r => r.json()).then(d => {
      let st = document.getElementById('status');
      st.textContent = d.ok ? '\\u2713 ' + name + ' = ' + value : '\\u2717 error';
      st.style.color = d.ok ? '#3fb950' : '#f85149';
    }).catch(() => {});
  }, 150);
}
function setParam(target, el, name) { syncParam(target, name, el.value); }

function pollDetections() {
  fetch('/get_detections').then(r => r.json()).then(d => {
    let evEl = document.getElementById('d_event');
    let names = {0: '---', 1: 'STOP SIGN', 2: 'CROSSWALK'};
    evEl.textContent = names[d.event] || '---';
    evEl.className = 'detect-val ' + (d.event > 0 ? 'active' : 'none');

    let stopEl = document.getElementById('d_stop');
    stopEl.textContent = d.stop_count + ' / 5';
    stopEl.className = 'detect-val ' + (d.stop_count >= 3 ? 'ok' : 'none');

    let crossEl = document.getElementById('d_cross');
    crossEl.textContent = d.cross_count + ' / 5';
    crossEl.className = 'detect-val ' + (d.cross_count >= 3 ? 'ok' : 'none');

    if (d.fsm_state) {
      let badge = document.getElementById('fsmBadge');
      badge.textContent = d.fsm_state;
      badge.className = 'fsm-badge ' + d.fsm_state;
    }
  }).catch(() => {});
}
setInterval(pollDetections, 300);
</script>
</body></html>'''


# ============================================================
# HTTP Handler
# ============================================================
class MJPEGHandler(BaseHTTPRequestHandler):
    def _serve_stream(self, buf, lock, fid):
        self.send_response(200)
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
        self.send_header('Cache-Control', 'no-cache')
        self.end_headers()
        self.connection.settimeout(5.0)
        try:
            last_sent = -1
            while True:
                with lock:
                    frame = buf[0]
                    cur_id = fid[0]
                if frame is None or cur_id == last_sent:
                    time.sleep(0.03)
                    continue
                last_sent = cur_id
                _, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                data = jpeg.tobytes()
                self.wfile.write(b'--frame\r\n')
                self.wfile.write(b'Content-Type: image/jpeg\r\n')
                self.wfile.write(('Content-Length: %d\r\n\r\n' % len(data)).encode())
                self.wfile.write(data)
                self.wfile.write(b'\r\n')
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, socket.timeout, OSError):
            pass

    def do_GET(self):
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate, max-age=0')
            self.send_header('Pragma', 'no-cache')
            self.send_header('Expires', '0')
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode())
        elif self.path == '/stream_lane':
            self._serve_stream(_lane_buf, lane_lock, _lane_id)
        elif self.path == '/stream_traffic':
            self._serve_stream(_traffic_buf, traffic_lock, _traffic_id)
        elif self.path == '/get_detections':
            with detect_lock:
                d = dict(detect_state)
            d['fsm_state'] = ros_node.fsm_state if ros_node else 'DRIVING'
            self._json(d)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        length = int(self.headers.get('Content-Length', 0))
        body = self.rfile.read(length) if length else b'{}'
        try:
            data = json.loads(body) if body else {}
        except Exception:
            data = {}

        if self.path == '/nav_control':
            start = data.get('action') == 'start'
            # Only toggle FSM. Motors are gated separately by motors_armed.
            ok, _ = ros_node.set_node_param('/master_control', 'enabled', start)
            self._json({'ok': ok})

        elif self.path == '/set_motors':
            armed = bool(data.get('armed', False))
            ok, _ = ros_node.set_node_param('/master_control', 'motors_armed', armed)
            self._json({'ok': ok, 'armed': armed})

        elif self.path == '/set_param':
            target = data.get('target', 'master')
            name = data.get('name', '')
            value = data.get('value', 0)
            target_to_node = {
                'master':    '/master_control',
                'traffic':   '/traffic_detector',
                'crosswalk': '/crosswalk_detector',
            }
            node_name = target_to_node.get(target, '/master_control')
            ok, msg = ros_node.set_node_param(node_name, name, value)
            self._json({'ok': ok, 'message': msg})

        elif self.path == '/set_direction':
            cw = data.get('clockwise', True)
            ok, _ = ros_node.set_node_param('/master_control', 'clockwise', cw)
            new_bias = None
            if ok:
                new_bias = ros_node._cw_bias if cw else ros_node._ccw_bias
                ros_node.set_node_param('/master_control', 'steer_bias', new_bias)
            self._json({'ok': ok, 'steer_bias': new_bias})

        else:
            self.send_response(404)
            self.end_headers()

    def _json(self, data, code=200):
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def log_message(self, format, *args):
        pass


class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


# ============================================================
# ROS Node
# ============================================================
class SignalsNode(Node):
    def __init__(self):
        super().__init__('signals_server')
        self.fsm_state = 'DRIVING'
        self._cw_bias = -0.04
        self._ccw_bias = 0.08
        self._param_clients = {}

        self.create_subscription(Image, '/lane_detection/debug_image', self._lane_cb, 5)
        self.create_subscription(Image, '/traffic/debug_image', self._traffic_cb, 5)
        # Crosswalk debug from the new crosswalk_detector node — drawn as a
        # picture-in-picture overlay on top of the traffic stream below.
        self.create_subscription(Image, '/traffic/crosswalk_debug', self._crosswalk_cb, 5)
        self.create_subscription(UInt8, '/traffic/event', self._event_cb, 10)
        self.create_subscription(Bool, '/traffic/stop_sign', self._stop_cb, 10)
        self.create_subscription(Bool, '/traffic/crosswalk', self._cross_cb, 10)

        self._lock = threading.Lock()
        self.get_logger().info('Signals server on port 8086')

    def _get_client(self, node_name):
        if node_name not in self._param_clients:
            self._param_clients[node_name] = self.create_client(
                SetParameters, f'{node_name}/set_parameters')
        return self._param_clients[node_name]

    def set_node_param(self, node_name, name, value):
        client = self._get_client(node_name)
        if not client.wait_for_service(timeout_sec=1.0):
            return False, f'{node_name} not available'
        req = SetParameters.Request()
        p = RosParameter()
        p.name = name
        pv = ParameterValue()
        if isinstance(value, bool):
            pv.type = ParameterType.PARAMETER_BOOL
            pv.bool_value = value
        elif isinstance(value, int):
            pv.type = ParameterType.PARAMETER_INTEGER
            pv.integer_value = value
        else:
            pv.type = ParameterType.PARAMETER_DOUBLE
            pv.double_value = float(value)
        p.value = pv
        req.parameters = [p]
        future = client.call_async(req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=2.0)
        if future.result() and future.result().results[0].successful:
            return True, 'ok'
        return False, 'failed'

    def _lane_cb(self, msg):
        try:
            img = bridge.imgmsg_to_cv2(msg, 'bgr8')
            with lane_lock:
                _lane_buf[0] = img
                _lane_id[0] += 1
        except Exception:
            pass

    def _traffic_cb(self, msg):
        try:
            img = bridge.imgmsg_to_cv2(msg, 'bgr8')
            # Picture-in-picture: paste latest crosswalk debug into corner
            with crosswalk_lock:
                cw = _crosswalk_buf[0]
            if cw is not None:
                # Resize to ~30% of traffic width and paste TOP-LEFT
                pip_w = max(80, img.shape[1] // 3)
                pip_h = int(cw.shape[0] * pip_w / cw.shape[1])
                pip = cv2.resize(cw, (pip_w, pip_h))
                y0 = 4
                x0 = 4
                if y0 + pip_h < img.shape[0] and x0 + pip_w < img.shape[1]:
                    img[y0:y0+pip_h, x0:x0+pip_w] = pip
                    cv2.rectangle(img,
                                  (x0-1, y0-1), (x0+pip_w, y0+pip_h),
                                  (0, 255, 255), 1)
            with traffic_lock:
                _traffic_buf[0] = img
                _traffic_id[0] += 1
        except Exception:
            pass

    def _crosswalk_cb(self, msg):
        try:
            img = bridge.imgmsg_to_cv2(msg, 'bgr8')
            with crosswalk_lock:
                _crosswalk_buf[0] = img
                _crosswalk_id[0] += 1
        except Exception:
            pass

    def _event_cb(self, msg):
        with detect_lock:
            detect_state['event'] = msg.data

    def _stop_cb(self, msg):
        with detect_lock:
            prev = detect_state['stop_sign']
            detect_state['stop_sign'] = msg.data
            # Count rising edges (false→true)
            if msg.data and not prev:
                detect_state['stop_count'] += 1
                self.fsm_state = 'STOPPING'
            elif not msg.data and prev:
                self.fsm_state = 'DRIVING'

    def _cross_cb(self, msg):
        with detect_lock:
            prev = detect_state['crosswalk']
            detect_state['crosswalk'] = msg.data
            if msg.data and not prev:
                detect_state['cross_count'] += 1
                self.fsm_state = 'STOPPING'
            elif not msg.data and prev:
                self.fsm_state = 'DRIVING'


def main():
    global ros_node
    rclpy.init()
    ros_node = SignalsNode()

    spin_thread = threading.Thread(target=rclpy.spin, args=(ros_node,), daemon=True)
    spin_thread.start()

    server = ThreadedHTTPServer(('0.0.0.0', 8086), MJPEGHandler)
    ros_node.get_logger().info('HTTP server started on 0.0.0.0:8086')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    server.server_close()
    ros_node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
