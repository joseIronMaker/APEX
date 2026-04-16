#!/usr/bin/env python3
"""
Parking web server — port 8085.
Two MJPEG streams (lane + LiDAR) + parking param tuning + state display + START/STOP.

Sets params on /master_parking/set_parameters.
Saves/loads from ~/.config/apex/parking_params.json
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Vector3
from std_msgs.msg import UInt8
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

CONFIG_FILE = os.path.expanduser('~/.config/apex/parking_params.json')

bridge = CvBridge()

# Frame buffers
_lane_buf = [None]
_lane_id = [0]
lane_lock = threading.Lock()

_lidar_buf = [None]
_lidar_id = [0]
lidar_lock = threading.Lock()

# Live data
obstacle_data = {'front': 999.0, 'left': 999.0, 'right': 999.0}
obstacle_lock = threading.Lock()
park_state = [0]  # ParkState enum value
park_state_lock = threading.Lock()

STATE_NAMES = {0: 'SCANNING', 1: 'PASSING', 2: 'PULL_OUT', 3: 'DRIVE_IN', 4: 'PARKED'}

ros_node = None

# ============================================================
# HTML
# ============================================================
HTML_PAGE = '''<!DOCTYPE html>
<html><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>APEX Parking</title>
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
.dir-btn { padding: 8px 14px; background: #1f6feb; color: #fff; border: 2px solid #388bfd;
           border-radius: 8px; font-size: 0.85em; cursor: pointer; font-weight: bold; }
.dir-btn:hover { background: #388bfd; }
.dir-btn.ccw { background: #6e40c9; border-color: #8b5cf6; }
.dir-btn.ccw:hover { background: #8b5cf6; }
.scan-btn { padding: 8px 14px; background: #f0883e; color: #fff; border: 2px solid #d29922;
            border-radius: 8px; font-size: 0.85em; cursor: pointer; font-weight: bold; }
.scan-btn:hover { background: #d29922; }
.scan-btn.left { background: #8b5cf6; border-color: #a371f7; }
.scan-btn.left:hover { background: #a371f7; }
.dir-label { font-size: 0.65em; color: #8b949e; text-align: center; margin-bottom: 2px; }
.nav-status { font-size: 1.1em; font-weight: bold; min-width: 110px; text-align: center; }
.nav-status.stopped { color: #f85149; }
.nav-status.running { color: #3fb950; }

/* Toggle switch */
.toggle-row { display: flex; align-items: center; gap: 10px; }
.toggle-label { font-size: 0.85em; color: #8b949e; }
.toggle-label.active { color: #3fb950; }
.toggle { position: relative; width: 48px; height: 26px; cursor: pointer; }
.toggle input { opacity: 0; width: 0; height: 0; }
.toggle .slider { position: absolute; top: 0; left: 0; right: 0; bottom: 0;
                  background: #da3633; border-radius: 13px; transition: 0.3s; }
.toggle .slider:before { content: ''; position: absolute; width: 20px; height: 20px;
    left: 3px; bottom: 3px; background: #fff; border-radius: 50%; transition: 0.3s; }
.toggle input:checked + .slider { background: #238636; }
.toggle input:checked + .slider:before { transform: translateX(22px); }

/* State + distances row */
.info-row { width: 100%; max-width: 960px; display: flex; gap: 8px; margin-bottom: 8px; }
.state-box { flex: 1; background: #161b22; border: 1px solid #30363d; border-radius: 8px;
             padding: 14px; text-align: center; }
.state-label { font-size: 0.75em; color: #8b949e; }
.state-val { font-size: 1.6em; font-weight: bold; font-family: monospace; margin-top: 4px; }
.state-val.SCANNING { color: #f0883e; }
.state-val.PASSING { color: #9e6a03; }
.state-val.PULL_OUT { color: #1f6feb; }
.state-val.DRIVE_IN { color: #6e40c9; }
.state-val.PARKED { color: #3fb950; }

.distances { flex: 2; background: #161b22; border: 1px solid #30363d;
             border-radius: 8px; padding: 10px 16px;
             display: flex; justify-content: space-around; align-items: center; flex-wrap: wrap; gap: 8px; }
.dist-item { text-align: center; min-width: 80px; }
.dist-label { font-size: 0.75em; color: #8b949e; }
.dist-val { font-size: 1.4em; font-weight: bold; font-family: monospace; }
.dist-val.close { color: #f85149; }
.dist-val.mid { color: #f0883e; }
.dist-val.far { color: #3fb950; }

.streams { width: 100%; max-width: 960px; display: flex; gap: 8px; margin-bottom: 8px; }
.stream-box { flex: 1; min-width: 0; }
.stream-box img { width: 100%; border: 2px solid #30363d; border-radius: 6px;
                  display: block; background: #161b22; min-height: 120px; }
.stream-title { color: #8b949e; font-size: 0.75em; text-align: center; padding: 2px 0; }

.panel { width: 100%; max-width: 960px; background: #161b22;
         border: 1px solid #30363d; border-radius: 8px; padding: 16px; }
.panel h2 { color: #f0883e; font-size: 0.95em; margin-bottom: 12px;
            border-bottom: 1px solid #30363d; padding-bottom: 6px; }
.param-group { margin-bottom: 12px; }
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
.save-btn { width: 100%; margin-top: 12px; padding: 10px; background: #238636;
            color: #fff; border: 1px solid #2ea043; border-radius: 6px;
            font-size: 0.9em; cursor: pointer; font-weight: bold; }
.save-btn:hover { background: #2ea043; }
.save-btn.saved { background: #1f6feb; border-color: #388bfd; }

@media (max-width: 640px) {
  .streams { flex-direction: column; }
  .info-row { flex-direction: column; }
  .nav-bar { gap: 10px; }
}
</style></head>
<body>
<h1>APEX Parking</h1>

<div class="nav-bar">
  <div class="toggle-row">
    <span class="toggle-label" id="procLabel">LANE OFF</span>
    <label class="toggle">
      <input type="checkbox" id="procToggle" onchange="toggleProcessing(this.checked)">
      <span class="slider"></span>
    </label>
  </div>
  <button class="start-btn" onclick="navControl('start')">START</button>
  <div class="nav-status stopped" id="navStatus">STOPPED</div>
  <button class="stop-btn" onclick="navControl('stop')">STOP</button>
  <div style="border-left: 2px solid #30363d; height: 30px; margin: 0 4px;"></div>
  <div style="display:flex; gap:8px;">
    <div><div class="dir-label">SENTIDO</div>
      <button class="dir-btn" id="dirBtn" onclick="toggleDirection()">Horario &#x27F3;</button></div>
    <div><div class="dir-label">DETECTAR</div>
      <button class="scan-btn" id="scanBtn" onclick="toggleScanSide()">Derecha &#x25B6;</button></div>
  </div>
</div>

<div class="info-row">
  <div class="state-box">
    <div class="state-label">PARKING STATE</div>
    <div class="state-val SCANNING" id="parkState">SCANNING</div>
  </div>
  <div class="distances">
    <div class="dist-item">
      <div class="dist-label">FRONT</div>
      <div class="dist-val far" id="d_front">--</div>
    </div>
    <div class="dist-item">
      <div class="dist-label">LEFT</div>
      <div class="dist-val far" id="d_left">--</div>
    </div>
    <div class="dist-item">
      <div class="dist-label">RIGHT</div>
      <div class="dist-val far" id="d_right">--</div>
    </div>
  </div>
</div>

<div class="streams">
  <div class="stream-box">
    <div class="stream-title">Lane Detection</div>
    <img src="/stream_lane" alt="Lane" />
  </div>
  <div class="stream-box">
    <div class="stream-title">LiDAR Object Detection</div>
    <img src="/stream_lidar" alt="LiDAR" />
  </div>
</div>

<script>
function toggleProcessing(enabled) {
  let label = document.getElementById('procLabel');
  fetch('/toggle_processing', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({enabled: enabled})
  })
  .then(r => r.json())
  .then(d => {
    if (d.ok) {
      label.textContent = enabled ? 'LANE ON' : 'LANE OFF';
      label.className = 'toggle-label' + (enabled ? ' active' : '');
    }
  })
  .catch(() => { label.textContent = 'ERROR'; });
}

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
      let running = (action === 'start');
      st.textContent = running ? 'RUNNING' : 'STOPPED';
      st.className = 'nav-status ' + (running ? 'running' : 'stopped');
    } else { st.textContent = 'ERROR'; st.className = 'nav-status stopped'; }
  })
  .catch(() => { st.textContent = 'ERROR'; st.className = 'nav-status stopped'; });
}


let currentCW = true;
let currentSR = true;
function toggleDirection() {
  let newCW = !currentCW;
  let name = newCW ? 'HORARIO (bias derecha)' : 'ANTIHORARIO (bias izquierda)';
  if (!confirm('Cambiar sentido a ' + name + '?')) return;
  fetch('/set_direction', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({clockwise: newCW})
  })
  .then(r => r.json())
  .then(d => {
    if (d.ok) {
      currentCW = newCW;
      let btn = document.getElementById('dirBtn');
      btn.textContent = newCW ? 'Horario \\u27F3' : 'Antihorario \\u27F2';
      btn.className = newCW ? 'dir-btn' : 'dir-btn ccw';
      document.getElementById('status').textContent = '\\u2713 Sentido: ' + (newCW ? 'Horario' : 'Antihorario');
      document.getElementById('status').style.color = '#3fb950';
    }
  })
  .catch(() => { document.getElementById('status').textContent = 'Cambio de sentido fallo'; });
}
function toggleScanSide() {
  let newSR = !currentSR;
  let name = newSR ? 'DERECHA' : 'IZQUIERDA';
  if (!confirm('Detectar por ' + name + '?\\n\\nCambia el lado de escaneo y la direccion del arco.')) return;
  fetch('/set_scan_side', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({scan_right: newSR})
  })
  .then(r => r.json())
  .then(d => {
    if (d.ok) {
      currentSR = newSR;
      let btn = document.getElementById('scanBtn');
      btn.textContent = newSR ? 'Derecha \\u25B6' : '\\u25C0 Izquierda';
      btn.className = newSR ? 'scan-btn' : 'scan-btn left';
      document.getElementById('status').textContent = '\\u2713 Detectar: ' + (newSR ? 'Derecha' : 'Izquierda');
      document.getElementById('status').style.color = '#3fb950';
    }
  })
  .catch(() => { document.getElementById('status').textContent = 'Cambio de lado fallo'; });
}

function distColor(d) {
  if (d < 0.2) return 'close';
  if (d < 0.5) return 'mid';
  return 'far';
}

const stateNames = {0: 'SCANNING', 1: 'PASSING', 2: 'PULL_OUT', 3: 'DRIVE_IN', 4: 'PARKED'};

function pollStatus() {
  fetch('/get_distances')
    .then(r => r.json())
    .then(d => {
      for (const key of ['front','left','right']) {
        let el = document.getElementById('d_' + key);
        let v = d[key];
        if (v > 10) { el.textContent = '>10m'; el.className = 'dist-val far'; }
        else { el.textContent = v.toFixed(2) + 'm'; el.className = 'dist-val ' + distColor(v); }
      }
    }).catch(() => {});
  fetch('/get_state')
    .then(r => r.json())
    .then(d => {
      let el = document.getElementById('parkState');
      let name = stateNames[d.state] || 'UNKNOWN';
      el.textContent = name;
      el.className = 'state-val ' + name;
    }).catch(() => {});
}
setInterval(pollStatus, 250);

// Load current params on page load
fetch('/get_params').then(r => r.json()).then(params => {
  for (const [name, val] of Object.entries(params)) {
    let el = document.getElementById(name);
    if (el) el.value = val;
    let valSpan = document.getElementById('v_' + name);
    if (valSpan) valSpan.textContent = parseFloat(val).toFixed(2);
    let n = document.getElementById('n_' + name);
    if (n) n.value = val;
  }
});
fetch('/get_nav_state').then(r => r.json()).then(d => {
  let st = document.getElementById('navStatus');
  st.textContent = d.enabled ? 'RUNNING' : 'STOPPED';
  st.className = 'nav-status ' + (d.enabled ? 'running' : 'stopped');
  if (d.clockwise !== undefined) {
    currentCW = d.clockwise;
    let btn = document.getElementById('dirBtn');
    btn.textContent = currentCW ? 'Horario \\u27F3' : 'Antihorario \\u27F2';
    btn.className = currentCW ? 'dir-btn' : 'dir-btn ccw';
  }
  if (d.scan_right !== undefined) {
    currentSR = d.scan_right;
    let sb = document.getElementById('scanBtn');
    sb.textContent = currentSR ? 'Derecha \\u25B6' : '\\u25C0 Izquierda';
    sb.className = currentSR ? 'scan-btn' : 'scan-btn left';
  }
});
</script>
</body></html>'''


class MJPEGHandler(BaseHTTPRequestHandler):
    def _serve_stream(self, frame_ref, lock_ref, id_ref):
        self.send_response(200)
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
        self.send_header('Cache-Control', 'no-cache')
        self.end_headers()
        self.connection.settimeout(5.0)
        try:
            last_sent = -1
            while True:
                with lock_ref:
                    frame = frame_ref[0]
                    fid = id_ref[0]
                if frame is None or fid == last_sent:
                    time.sleep(0.03)
                    continue
                last_sent = fid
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
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode())

        elif self.path == '/stream_lane':
            self._serve_stream(_lane_buf, lane_lock, _lane_id)

        elif self.path == '/stream_lidar':
            self._serve_stream(_lidar_buf, lidar_lock, _lidar_id)

        elif self.path == '/get_params':
            self._json_response(ros_node.get_current_params())

        elif self.path == '/get_nav_state':
            self._json_response({'enabled': ros_node.nav_enabled, 'clockwise': ros_node.clockwise, 'scan_right': ros_node.scan_right})

        elif self.path == '/get_distances':
            with obstacle_lock:
                d = dict(obstacle_data)
            self._json_response(d)

        elif self.path == '/get_state':
            with park_state_lock:
                s = park_state[0]
            self._json_response({'state': s})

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

        if self.path == '/set_param':
            try:
                ok, msg = ros_node.set_remote_param(data['name'], data['value'])
                self._json_response({'ok': ok, 'message': msg})
            except Exception as e:
                self._json_response({'ok': False, 'error': str(e)}, 400)

        elif self.path == '/toggle_processing':
            try:
                ok, msg = ros_node.set_processing_enabled(data.get('enabled', False))
                self._json_response({'ok': ok, 'message': msg})
            except Exception as e:
                self._json_response({'ok': False, 'error': str(e)}, 400)

        elif self.path == '/nav_control':
            try:
                ok, msg = ros_node.set_nav_enabled(data['action'] == 'start')
                self._json_response({'ok': ok, 'message': msg})
            except Exception as e:
                self._json_response({'ok': False, 'error': str(e)}, 400)

        elif self.path == '/set_direction':
            try:
                ok, msg = ros_node.set_direction(data.get('clockwise', True))
                self._json_response({'ok': ok, 'message': msg})
            except Exception as e:
                self._json_response({'ok': False, 'error': str(e)}, 400)

        elif self.path == '/set_scan_side':
            try:
                ok, msg = ros_node.set_scan_side(data.get('scan_right', True))
                self._json_response({'ok': ok, 'message': msg})
            except Exception as e:
                self._json_response({'ok': False, 'error': str(e)}, 400)

        elif self.path == '/save_config':
            try:
                params = ros_node.get_current_params()
                os.makedirs(os.path.dirname(CONFIG_FILE), exist_ok=True)
                with open(CONFIG_FILE, 'w') as f:
                    json.dump(params, f, indent=2)
                self._json_response({'ok': True, 'message': f'Saved to {CONFIG_FILE}'})
            except Exception as e:
                self._json_response({'ok': False, 'message': str(e)}, 500)

        else:
            self.send_response(404)
            self.end_headers()

    def _json_response(self, data, code=200):
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def log_message(self, format, *args):
        pass


class ParkingServerNode(Node):
    PARAM_NAMES = ['min_gap', 'approach_speed', 'turn_steer',
                   'pause_time', 'k_center',
                   'pullout_max_time', 'target_depth', 'scan_dist_max',
                   'max_speed', 'steer_bias']

    def __init__(self):
        super().__init__('parking_server')
        self.nav_enabled = False
        self.clockwise = True
        self.scan_right = True
        self._param_cache = {
            'min_gap': 0.15, 'approach_speed': 0.20, 'turn_steer': 0.85,
            'pause_time': 0.4, 'k_center': 0.50,
            'pullout_max_time': 8.0, 'target_depth': 0.12,
            'scan_dist_max': 0.60, 'max_speed': 0.25,
        }

        # NOTE: Saved config disabled — params come ONLY from source code defaults
        # in MasterParking.cpp declare_parameter() calls. Web UI is read-only
        # (no tuning sliders) to avoid conflicts.

        # Subscriptions
        self.create_subscription(Image, '/lane_detection/debug_image', self._lane_cb, 5)
        self.create_subscription(Image, '/object_detection/debug_image', self._lidar_cb, 5)
        self.create_subscription(Vector3, '/obstacle_summary', self._obstacle_cb, 5)
        self.create_subscription(UInt8, '/master_parking/state', self._state_cb, 5)

        # Service clients
        self._param_client = self.create_client(
            SetParameters, '/master_parking/set_parameters')
        self._lane_param_client = self.create_client(
            SetParameters, '/line_detection/set_parameters')
        self._lock = threading.Lock()

        self.get_logger().info('Parking server on port 8085 (read-only: params from source code)')

    def _lane_cb(self, msg):
        try:
            cv_image = bridge.imgmsg_to_cv2(msg, 'bgr8')
            with lane_lock:
                _lane_buf[0] = cv_image
                _lane_id[0] += 1
        except Exception as e:
            self.get_logger().error(f'lane cv_bridge error: {e}')

    def _lidar_cb(self, msg):
        try:
            cv_image = bridge.imgmsg_to_cv2(msg, 'bgr8')
            with lidar_lock:
                _lidar_buf[0] = cv_image
                _lidar_id[0] += 1
        except Exception as e:
            self.get_logger().error(f'lidar cv_bridge error: {e}')

    def _obstacle_cb(self, msg):
        with obstacle_lock:
            obstacle_data['front'] = msg.x
            obstacle_data['left'] = msg.y
            obstacle_data['right'] = msg.z

    def _state_cb(self, msg):
        with park_state_lock:
            park_state[0] = msg.data

    def _make_param(self, name, value):
        p = RosParameter()
        p.name = name
        pv = ParameterValue()
        pv.type = ParameterType.PARAMETER_DOUBLE
        pv.double_value = float(value)
        p.value = pv
        return p

    def _call_set_params(self, params):
        with self._lock:
            if not self._param_client.wait_for_service(timeout_sec=1.0):
                return False, 'service not available'
            req = SetParameters.Request()
            req.parameters = params
            future = self._param_client.call_async(req)
            start = self.get_clock().now()
            while not future.done():
                rclpy.spin_once(self, timeout_sec=0.05)
                elapsed = (self.get_clock().now() - start).nanoseconds / 1e9
                if elapsed > 2.0:
                    return False, 'timeout'
            result = future.result()
            if result and result.results:
                ok = all(r.successful for r in result.results)
                return ok, 'ok' if ok else 'rejected'
            return False, 'no result'

    def set_remote_param(self, name, value):
        if name not in set(self.PARAM_NAMES):
            return False, f'Unknown: {name}'
        try:
            param = self._make_param(name, value)
            ok, msg = self._call_set_params([param])
            if ok:
                self._param_cache[name] = value
            return ok, msg
        except Exception as e:
            return False, str(e)

    def set_processing_enabled(self, enabled):
        try:
            p = RosParameter()
            p.name = 'processing_enabled'
            pv = ParameterValue()
            pv.type = ParameterType.PARAMETER_BOOL
            pv.bool_value = enabled
            p.value = pv
            ok, msg = self._call_set_params_on(self._lane_param_client, [p])
            return ok, msg
        except Exception as e:
            return False, str(e)

    def _call_set_params_on(self, client, params):
        with self._lock:
            if not client.wait_for_service(timeout_sec=1.0):
                return False, 'service unavailable'
            req = SetParameters.Request()
            req.parameters = params
            future = client.call_async(req)
            start = self.get_clock().now()
            while not future.done():
                rclpy.spin_once(self, timeout_sec=0.05)
                elapsed = (self.get_clock().now() - start).nanoseconds / 1e9
                if elapsed > 2.0:
                    return False, 'timeout'
            result = future.result()
            if result and result.results:
                ok = all(r.successful for r in result.results)
                return ok, 'ok' if ok else 'rejected'
            return False, 'no result'

    def set_nav_enabled(self, enabled):
        try:
            # Set enabled on master_parking
            p = RosParameter()
            p.name = 'enabled'
            pv = ParameterValue()
            pv.type = ParameterType.PARAMETER_BOOL
            pv.bool_value = enabled
            p.value = pv
            ok, msg = self._call_set_params([p])
            if ok:
                self.nav_enabled = enabled
            # Also toggle processing_enabled on lane_detection
            self.set_processing_enabled(enabled)
            # On STOP: publish zero velocity to stop wheels
            if not enabled:
                try:
                    if not hasattr(self, '_cmd_pub'):
                        from geometry_msgs.msg import Twist
                        self._cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
                    from geometry_msgs.msg import Twist
                    for _ in range(5):
                        self._cmd_pub.publish(Twist())
                except Exception:
                    pass
            return ok, msg
        except Exception as e:
            return False, str(e)

    def set_direction(self, clockwise):
        try:
            p = RosParameter()
            p.name = 'clockwise'
            pv = ParameterValue()
            pv.type = ParameterType.PARAMETER_BOOL
            pv.bool_value = clockwise
            p.value = pv
            ok, msg = self._call_set_params([p])
            if ok:
                self.clockwise = clockwise
            return ok, msg
        except Exception as e:
            return False, str(e)

    def set_scan_side(self, scan_right):
        try:
            p = RosParameter()
            p.name = 'scan_right'
            pv = ParameterValue()
            pv.type = ParameterType.PARAMETER_BOOL
            pv.bool_value = scan_right
            p.value = pv
            ok, msg = self._call_set_params([p])
            if ok:
                self.scan_right = scan_right
            return ok, msg
        except Exception as e:
            return False, str(e)

    def get_current_params(self):
        return dict(self._param_cache)


def main(args=None):
    global ros_node
    rclpy.init(args=args)
    ros_node = ParkingServerNode()

    class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
        allow_reuse_address = True
        daemon_threads = True
        def server_bind(self):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            super().server_bind()

    server = ThreadedHTTPServer(('0.0.0.0', 8085), MJPEGHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    try:
        rclpy.spin(ros_node)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        ros_node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
