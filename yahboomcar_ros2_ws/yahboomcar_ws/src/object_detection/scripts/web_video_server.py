#!/usr/bin/env python3
"""
MJPEG web server + parameter tuning UI for object detection.
Subscribes to /object_detection/debug_image and serves MJPEG on port 8082.
Provides sliders that update ROS2 parameters on the object_detection_pcl node in real time.
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import json
import os
from rcl_interfaces.srv import SetParameters
from rcl_interfaces.msg import Parameter as RosParameter, ParameterValue, ParameterType
import threading
import socket
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn

CONFIG_FILE = os.path.expanduser('~/.config/apex/object_detection_params.json')

bridge = CvBridge()
latest_frame = None
frame_id = 0
frame_lock = threading.Lock()
ros_node = None

# ============================================================
# HTML + JS for the web UI with parameter sliders
# ============================================================
HTML_PAGE = '''<!DOCTYPE html>
<html><head><title>APEX Object Detection</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { background: #0d1117; color: #c9d1d9; font-family: 'Segoe UI', monospace;
       display: flex; flex-direction: column; align-items: center; min-height: 100vh; }
h1 { color: #f0883e; font-size: 1.1em; padding: 10px 0 5px; }
.container { display: flex; flex-wrap: wrap; justify-content: center;
             gap: 12px; width: 100%; max-width: 1200px; padding: 0 10px; }
.video-panel { flex: 1; min-width: 400px; }
.video-panel img { width: 100%; border: 2px solid #30363d; border-radius: 6px; }
.controls { flex: 0 0 350px; background: #161b22; border: 1px solid #30363d;
            border-radius: 6px; padding: 12px; max-height: 90vh; overflow-y: auto; }
.controls h2 { color: #f0883e; font-size: 0.9em; margin-bottom: 10px;
               border-bottom: 1px solid #30363d; padding-bottom: 6px; }
.param-group { margin-bottom: 8px; }
.param-group label { display: flex; justify-content: space-between;
                     font-size: 0.8em; margin-bottom: 2px; color: #8b949e; }
.param-group label span.val { color: #f0883e; font-weight: bold; }
.slider-row { display: flex; align-items: center; gap: 6px; }
.slider-row input[type=range] { flex: 1; height: 6px; -webkit-appearance: none;
                    background: #30363d; border-radius: 3px; outline: none; }
.slider-row input[type=range]::-webkit-slider-thumb { -webkit-appearance: none; width: 14px;
    height: 14px; border-radius: 50%; background: #f0883e; cursor: pointer; }
.slider-row input[type=number] { width: 62px; background: #0d1117; color: #f0883e;
    border: 1px solid #30363d; border-radius: 3px; text-align: center;
    font-size: 0.8em; padding: 2px; }
.section-label { color: #58a6ff; font-size: 0.8em; margin: 10px 0 4px;
                 font-weight: bold; }
.save-btn { width: 100%; margin-top: 12px; padding: 8px; background: #238636;
            color: #fff; border: 1px solid #2ea043; border-radius: 6px;
            font-size: 0.85em; cursor: pointer; font-weight: bold;
            transition: all 0.3s ease; }
.save-btn:hover { background: #2ea043; }
.save-btn.saving { background: #6e40c9; border-color: #8957e5; }
.save-btn.saved { background: #1f6feb; border-color: #388bfd; }
.save-btn.error { background: #da3633; border-color: #f85149; }
.status { font-size: 0.85em; color: #3fb950; margin-top: 8px; min-height: 1.4em;
          padding: 4px 8px; border-radius: 4px; text-align: center; font-weight: bold; }
.status.show { background: #161b22; border: 1px solid #30363d; }
.toggle-row { display: flex; align-items: center; gap: 8px; margin-bottom: 8px; }
.toggle-row label { font-size: 0.8em; color: #8b949e; flex: 1; }
.toggle-row input[type=checkbox] { width: 18px; height: 18px; accent-color: #f0883e; }
</style></head>
<body>
<h1>APEX Object Detection - LiDAR</h1>
<div class="container">
  <div class="video-panel">
    <img src="/stream" alt="Object Detection Stream" />
  </div>
  <div class="controls">
    <h2>Parameter Tuning</h2>

    <div class="section-label">Range Filter</div>
    <div class="param-group">
      <label>Range Min (m) <span class="val" id="v_range_min">0.1</span></label>
      <div class="slider-row">
        <input type="range" id="range_min" min="0.01" max="2.0" step="0.01" value="0.1"
               oninput="updateParam(this, 'range_min', 'double')">
        <input type="number" id="n_range_min" min="0.01" max="2.0" step="0.01" value="0.1"
               onchange="syncParam('range_min', this.value, 'double')">
      </div>
    </div>
    <div class="param-group">
      <label>Range Max (m) <span class="val" id="v_range_max">2.0</span></label>
      <div class="slider-row">
        <input type="range" id="range_max" min="0.5" max="25.0" step="0.5" value="2.0"
               oninput="updateParam(this, 'range_max', 'double')">
        <input type="number" id="n_range_max" min="0.5" max="25.0" step="0.1" value="2.0"
               onchange="syncParam('range_max', this.value, 'double')">
      </div>
    </div>

    <div class="section-label">Angle ROI</div>
    <div class="param-group">
      <label>Initial Angle (deg) <span class="val" id="v_initial_angle">70</span></label>
      <div class="slider-row">
        <input type="range" id="initial_angle" min="0" max="360" step="1" value="70"
               oninput="updateParam(this, 'initial_angle', 'double')">
        <input type="number" id="n_initial_angle" min="0" max="360" step="1" value="70"
               onchange="syncParam('initial_angle', this.value, 'double')">
      </div>
    </div>
    <div class="param-group">
      <label>End Angle (deg) <span class="val" id="v_end_angle">290</span></label>
      <div class="slider-row">
        <input type="range" id="end_angle" min="0" max="360" step="1" value="290"
               oninput="updateParam(this, 'end_angle', 'double')">
        <input type="number" id="n_end_angle" min="0" max="360" step="1" value="290"
               onchange="syncParam('end_angle', this.value, 'double')">
      </div>
    </div>

    <div class="section-label">Clustering (PCL Euclidean)</div>
    <div class="param-group">
      <label>Cluster Tolerance (m) <span class="val" id="v_cluster_tolerance">0.1</span></label>
      <div class="slider-row">
        <input type="range" id="cluster_tolerance" min="0.01" max="1.0" step="0.01" value="0.1"
               oninput="updateParam(this, 'cluster_tolerance', 'double')">
        <input type="number" id="n_cluster_tolerance" min="0.01" max="1.0" step="0.01" value="0.1"
               onchange="syncParam('cluster_tolerance', this.value, 'double')">
      </div>
    </div>
    <div class="param-group">
      <label>Min Cluster Size <span class="val" id="v_min_cluster_size">30</span></label>
      <div class="slider-row">
        <input type="range" id="min_cluster_size" min="1" max="100" step="1" value="30"
               oninput="updateParam(this, 'min_cluster_size', 'int')">
        <input type="number" id="n_min_cluster_size" min="1" max="100" step="1" value="30"
               onchange="syncParam('min_cluster_size', this.value, 'int')">
      </div>
    </div>
    <div class="param-group">
      <label>Max Cluster Size <span class="val" id="v_max_cluster_size">10000</span></label>
      <div class="slider-row">
        <input type="range" id="max_cluster_size" min="10" max="50000" step="100" value="10000"
               oninput="updateParam(this, 'max_cluster_size', 'int')">
        <input type="number" id="n_max_cluster_size" min="10" max="50000" step="10" value="10000"
               onchange="syncParam('max_cluster_size', this.value, 'int')">
      </div>
    </div>

    <div class="section-label">Visualization</div>
    <div class="param-group">
      <label>Sector Size (deg) <span class="val" id="v_sector_size_deg">10</span></label>
      <div class="slider-row">
        <input type="range" id="sector_size_deg" min="5" max="90" step="5" value="10"
               oninput="updateParam(this, 'sector_size_deg', 'int')">
        <input type="number" id="n_sector_size_deg" min="5" max="90" step="1" value="10"
               onchange="syncParam('sector_size_deg', this.value, 'int')">
      </div>
    </div>

    <div class="section-label">Filters</div>
    <div class="toggle-row">
      <label>Voxel Grid Filter</label>
      <input type="checkbox" id="use_voxel_filter"
             onchange="syncParam('use_voxel_filter', this.checked, 'bool')">
    </div>
    <div class="param-group">
      <label>Voxel Leaf Size (m) <span class="val" id="v_voxel_leaf_size">0.02</span></label>
      <div class="slider-row">
        <input type="range" id="voxel_leaf_size" min="0.005" max="0.1" step="0.005" value="0.02"
               oninput="updateParam(this, 'voxel_leaf_size', 'double')">
        <input type="number" id="n_voxel_leaf_size" min="0.005" max="0.1" step="0.001" value="0.02"
               onchange="syncParam('voxel_leaf_size', this.value, 'double')">
      </div>
    </div>
    <div class="toggle-row">
      <label>Statistical Outlier Filter</label>
      <input type="checkbox" id="use_outlier_filter" checked
             onchange="syncParam('use_outlier_filter', this.checked, 'bool')">
    </div>
    <div class="param-group">
      <label>Outlier Mean K <span class="val" id="v_outlier_mean_k">10</span></label>
      <div class="slider-row">
        <input type="range" id="outlier_mean_k" min="2" max="50" step="1" value="10"
               oninput="updateParam(this, 'outlier_mean_k', 'int')">
        <input type="number" id="n_outlier_mean_k" min="2" max="50" step="1" value="10"
               onchange="syncParam('outlier_mean_k', this.value, 'int')">
      </div>
    </div>
    <div class="param-group">
      <label>Outlier StdDev <span class="val" id="v_outlier_stddev">0.5</span></label>
      <div class="slider-row">
        <input type="range" id="outlier_stddev" min="0.1" max="3.0" step="0.1" value="0.5"
               oninput="updateParam(this, 'outlier_stddev', 'double')">
        <input type="number" id="n_outlier_stddev" min="0.1" max="3.0" step="0.05" value="0.5"
               onchange="syncParam('outlier_stddev', this.value, 'double')">
      </div>
    </div>

    <div class="status" id="status"></div>
    <button class="save-btn" id="saveBtn" onclick="saveConfig()">Save Configuration</button>
  </div>
</div>

<script>
let debounceTimers = {};

function syncParam(name, value, type) {
  let slider = document.getElementById(name);
  let numInput = document.getElementById('n_' + name);
  let valSpan = document.getElementById('v_' + name);

  if (type === 'bool') {
    // For checkboxes, value is already boolean
    let boolVal = (typeof value === 'boolean') ? value : (value === 'true');
    if (slider && slider.type === 'checkbox') slider.checked = boolVal;
    if (valSpan) valSpan.textContent = boolVal ? 'ON' : 'OFF';
  } else {
    if (slider) slider.value = value;
    if (numInput) numInput.value = value;
    if (valSpan) valSpan.textContent = value;
  }

  clearTimeout(debounceTimers[name]);
  debounceTimers[name] = setTimeout(() => {
    let val;
    if (type === 'bool') {
      val = (typeof value === 'boolean') ? value : (value === 'true');
    } else if (type === 'double') {
      val = parseFloat(value);
    } else {
      val = parseInt(value);
    }
    fetch('/set_param', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({name: name, value: val, type: type})
    })
    .then(r => r.json())
    .then(d => {
      let st = document.getElementById('status');
      if (d.ok) {
        st.textContent = '\\u2713 ' + name + ' = ' + val;
        st.style.color = '#3fb950';
        fetch('/save_config', { method: 'POST' });
      } else {
        st.textContent = '\\u2717 ' + (d.message || d.error || 'unknown error');
        st.style.color = '#f85149';
      }
    })
    .catch(e => {
      document.getElementById('status').textContent = 'Connection error';
    });
  }, 150);
}

function updateParam(el, name, type) {
  syncParam(name, el.value, type);
}

function saveConfig() {
  let st = document.getElementById('status');
  let btn = document.getElementById('saveBtn');
  btn.className = 'save-btn saving';
  btn.textContent = 'Saving...';
  st.textContent = '';
  st.className = 'status';
  fetch('/save_config', { method: 'POST' })
    .then(r => r.json())
    .then(d => {
      if (d.ok) {
        btn.className = 'save-btn saved';
        btn.textContent = '\\u2713 Saved!';
        st.textContent = 'Configuration saved successfully';
        st.style.color = '#3fb950';
        st.className = 'status show';
      } else {
        btn.className = 'save-btn error';
        btn.textContent = '\\u2717 Failed';
        st.textContent = d.message || 'Unknown error';
        st.style.color = '#f85149';
        st.className = 'status show';
      }
      setTimeout(() => {
        btn.className = 'save-btn';
        btn.textContent = 'Save Configuration';
      }, 3000);
    })
    .catch(e => {
      btn.className = 'save-btn error';
      btn.textContent = '\\u2717 Error';
      st.textContent = 'Connection error';
      st.style.color = '#f85149';
      st.className = 'status show';
      setTimeout(() => {
        btn.className = 'save-btn';
        btn.textContent = 'Save Configuration';
      }, 3000);
    });
}

// On load, fetch current parameter values from the node
fetch('/get_params')
  .then(r => r.json())
  .then(params => {
    for (const [name, val] of Object.entries(params)) {
      let el = document.getElementById(name);
      if (el) {
        if (el.type === 'checkbox') {
          el.checked = !!val;
        } else {
          el.value = val;
        }
      }
      let valSpan = document.getElementById('v_' + name);
      if (valSpan) {
        if (el && el.type === 'checkbox') {
          valSpan.textContent = val ? 'ON' : 'OFF';
        } else {
          valSpan.textContent = val;
        }
      }
      let numEl = document.getElementById('n_' + name);
      if (numEl) numEl.value = val;
    }
  });
</script>
</body></html>'''


class MJPEGHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode())

        elif self.path == '/stream':
            self.send_response(200)
            self.send_header('Content-Type',
                             'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-cache')
            self.end_headers()
            self.connection.settimeout(5.0)
            try:
                import time
                last_sent_id = -1
                while True:
                    with frame_lock:
                        frame = latest_frame
                        fid = frame_id
                    if frame is None or fid == last_sent_id:
                        time.sleep(0.03)
                        continue
                    last_sent_id = fid
                    _, jpeg = cv2.imencode('.jpg', frame,
                                           [cv2.IMWRITE_JPEG_QUALITY, 70])
                    data = jpeg.tobytes()
                    self.wfile.write(b'--frame\r\n')
                    self.wfile.write(b'Content-Type: image/jpeg\r\n')
                    self.wfile.write(('Content-Length: %d\r\n\r\n' % len(data)).encode())
                    self.wfile.write(data)
                    self.wfile.write(b'\r\n')
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, socket.timeout,
                    OSError):
                pass

        elif self.path == '/get_params':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            params = ros_node.get_current_params()
            self.wfile.write(json.dumps(params).encode())

        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == '/set_param':
            length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(length)
            try:
                data = json.loads(body)
                name = data['name']
                value = data['value']
                ptype = data.get('type', 'int')
                ok, msg = ros_node.set_remote_param(name, value, ptype)
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'ok': ok, 'message': msg}).encode())
            except Exception as e:
                self.send_response(400)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'ok': False, 'error': str(e)}).encode())
        elif self.path == '/save_config':
            try:
                params = ros_node.get_current_params()
                os.makedirs(os.path.dirname(CONFIG_FILE), exist_ok=True)
                with open(CONFIG_FILE, 'w') as f:
                    json.dump(params, f, indent=2)
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'ok': True, 'message': f'Saved to {CONFIG_FILE}'}).encode())
            except Exception as e:
                self.send_response(500)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'ok': False, 'message': str(e)}).encode())
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        pass


class WebVideoNode(Node):
    def __init__(self):
        super().__init__('object_detection_web_server')
        self.subscription = self.create_subscription(
            Image, '/object_detection/debug_image', self.image_cb, 5)
        self.get_logger().info('Object detection web server listening on port 8083')
        # In-memory cache of param values
        self._param_cache = {
            'range_min': 0.1, 'range_max': 2.0,
            'initial_angle': 70.0, 'end_angle': 290.0,
            'cluster_tolerance': 0.1,
            'min_cluster_size': 30, 'max_cluster_size': 10000,
            'use_voxel_filter': False, 'voxel_leaf_size': 0.02,
            'use_outlier_filter': True,
            'outlier_mean_k': 10, 'outlier_stddev': 0.5,
            'sector_size_deg': 10,
        }
        # ROS2 service client
        self._param_client = self.create_client(
            SetParameters, '/object_detection_pcl/set_parameters')
        self._lock = threading.Lock()
        # Load saved config after 3 seconds
        self.create_timer(3.0, self._load_saved_config_once)
        self._config_loaded = False

    def _load_saved_config_once(self):
        if self._config_loaded:
            return
        self._config_loaded = True
        if not os.path.exists(CONFIG_FILE):
            self.get_logger().info(f'No saved config at {CONFIG_FILE}')
            return
        try:
            with open(CONFIG_FILE) as f:
                saved = json.load(f)
            self.get_logger().info(f'Loading saved config from {CONFIG_FILE}')
            type_map = {
                'range_min': 'double', 'range_max': 'double',
                'initial_angle': 'double', 'end_angle': 'double',
                'cluster_tolerance': 'double',
                'voxel_leaf_size': 'double', 'outlier_stddev': 'double',
                'use_voxel_filter': 'bool', 'use_outlier_filter': 'bool',
            }
            for name, value in saved.items():
                ptype = type_map.get(name, 'int')
                ok, msg = self.set_remote_param(name, value, ptype)
                if ok:
                    self.get_logger().info(f'  Restored {name} = {value}')
                else:
                    self.get_logger().warn(f'  Failed to restore {name}: {msg}')
        except Exception as e:
            self.get_logger().error(f'Error loading saved config: {e}')

    def image_cb(self, msg):
        global latest_frame, frame_id
        try:
            cv_image = bridge.imgmsg_to_cv2(msg, 'bgr8')
            with frame_lock:
                latest_frame = cv_image
                frame_id += 1
        except Exception as e:
            self.get_logger().error(f'cv_bridge error: {e}')

    def set_remote_param(self, name, value, ptype='int'):
        """Set a parameter on object_detection_pcl via native ROS2 service."""
        allowed = {
            'range_min', 'range_max', 'initial_angle', 'end_angle',
            'cluster_tolerance', 'min_cluster_size', 'max_cluster_size',
            'use_voxel_filter', 'voxel_leaf_size',
            'use_outlier_filter', 'outlier_mean_k', 'outlier_stddev',
            'sector_size_deg', 'show_fps',
        }
        if name not in allowed:
            return False, f'Unknown param: {name}'
        try:
            p = RosParameter()
            p.name = name
            pv = ParameterValue()
            if ptype == 'bool':
                pv.type = ParameterType.PARAMETER_BOOL
                pv.bool_value = bool(value) if isinstance(value, bool) else str(value).lower() == 'true'
            elif ptype == 'double':
                pv.type = ParameterType.PARAMETER_DOUBLE
                pv.double_value = float(value)
            else:
                pv.type = ParameterType.PARAMETER_INTEGER
                pv.integer_value = int(value)
            p.value = pv

            with self._lock:
                if not self._param_client.wait_for_service(timeout_sec=1.0):
                    return False, 'service not available'
                req = SetParameters.Request()
                req.parameters = [p]
                future = self._param_client.call_async(req)
                start = self.get_clock().now()
                while not future.done():
                    rclpy.spin_once(self, timeout_sec=0.05)
                    elapsed = (self.get_clock().now() - start).nanoseconds / 1e9
                    if elapsed > 2.0:
                        return False, 'timeout'
                result = future.result()
                if result and result.results and result.results[0].successful:
                    self.get_logger().info(f'param OK: {name} = {value}')
                    self._param_cache[name] = value
                    return True, 'ok'
                return False, 'rejected'
        except Exception as e:
            self.get_logger().error(f'set_remote_param error: {e}')
            return False, str(e)

    def get_current_params(self):
        """Return in-memory param cache."""
        return dict(self._param_cache)


def main(args=None):
    global ros_node
    rclpy.init(args=args)
    ros_node = WebVideoNode()

    class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
        allow_reuse_address = True
        daemon_threads = True
        def server_bind(self):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            super().server_bind()

    server = ThreadedHTTPServer(('0.0.0.0', 8083), MJPEGHandler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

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
