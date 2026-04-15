#!/usr/bin/env python3
"""
Teleop web server — port 8087.
Remote control for the robot via web browser.
Keyboard (WASD/arrows) + touch buttons.
Publishes /cmd_vel (Twist) directly.
Safety: auto-stop when no input for 0.5s.
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
import threading
import time
import json
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn

ros_node = None

HTML_PAGE = '''<!DOCTYPE html>
<html><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1, user-scalable=no">
<title>APEX Teleop</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { background: #0d1117; color: #c9d1d9; font-family: 'Segoe UI', monospace;
       display: flex; flex-direction: column; align-items: center; padding: 12px;
       touch-action: manipulation; user-select: none; -webkit-user-select: none; }
h1 { color: #f0883e; font-size: 1.3em; padding: 10px 0; }

.status-bar { width: 100%; max-width: 500px; background: #161b22; border: 1px solid #30363d;
              border-radius: 8px; padding: 12px; margin-bottom: 10px; text-align: center; }
.speed-label { font-size: 1.2em; font-weight: bold; color: #3fb950; }
.cmd-label { font-size: 0.85em; color: #8b949e; margin-top: 4px; }

.controls { display: grid; grid-template-columns: 100px 100px 100px;
            grid-template-rows: 100px 100px 100px; gap: 8px;
            margin: 16px 0; }
.btn { border: 2px solid #30363d; border-radius: 12px; font-size: 1.5em;
       cursor: pointer; display: flex; align-items: center; justify-content: center;
       transition: all 0.1s; -webkit-tap-highlight-color: transparent; }
.btn:active, .btn.active { transform: scale(0.95); }
.btn-up    { grid-column: 2; grid-row: 1; background: #238636; border-color: #2ea043; color: #fff; }
.btn-down  { grid-column: 2; grid-row: 3; background: #da3633; border-color: #f85149; color: #fff; }
.btn-left  { grid-column: 1; grid-row: 2; background: #1f6feb; border-color: #388bfd; color: #fff; }
.btn-right { grid-column: 3; grid-row: 2; background: #1f6feb; border-color: #388bfd; color: #fff; }
.btn-stop  { grid-column: 2; grid-row: 2; background: #6e40c9; border-color: #8b5cf6; color: #fff;
             font-size: 1em; }
.btn-up:active, .btn-up.active       { background: #2ea043; }
.btn-down:active, .btn-down.active   { background: #f85149; }
.btn-left:active, .btn-left.active   { background: #388bfd; }
.btn-right:active, .btn-right.active { background: #388bfd; }

.slider-group { width: 100%; max-width: 500px; background: #161b22;
                border: 1px solid #30363d; border-radius: 8px; padding: 14px; margin-bottom: 8px; }
.slider-group label { display: flex; justify-content: space-between;
                      font-size: 0.85em; margin-bottom: 6px; color: #8b949e; }
.slider-group label span { color: #f0883e; font-weight: bold; }
.slider-group input[type=range] { width: 100%; height: 6px; -webkit-appearance: none;
                    background: #30363d; border-radius: 3px; outline: none; }
.slider-group input[type=range]::-webkit-slider-thumb { -webkit-appearance: none; width: 18px;
    height: 18px; border-radius: 50%; background: #f0883e; cursor: pointer; }

.hint { color: #484f58; font-size: 0.75em; text-align: center; margin-top: 8px; }
</style></head>
<body>
<h1>APEX Teleop</h1>

<div class="status-bar">
  <div class="speed-label" id="speedLabel">STOPPED</div>
  <div class="cmd-label" id="cmdLabel">v=0.00 w=0.00</div>
</div>

<div class="controls">
  <div class="btn btn-up" id="btnUp">W</div>
  <div class="btn btn-left" id="btnLeft">A</div>
  <div class="btn btn-stop" id="btnStop">STOP</div>
  <div class="btn btn-right" id="btnRight">D</div>
  <div class="btn btn-down" id="btnDown">S</div>
</div>

<div class="slider-group">
  <label>Max Speed (m/s) <span id="vSpeed">0.25</span></label>
  <input type="range" id="maxSpeed" min="0.05" max="0.50" step="0.05" value="0.25"
         oninput="document.getElementById('vSpeed').textContent=this.value">
</div>

<div class="slider-group">
  <label>Max Steer (rad/s) <span id="vSteer">0.50</span></label>
  <input type="range" id="maxSteer" min="0.1" max="1.5" step="0.05" value="0.50"
         oninput="document.getElementById('vSteer').textContent=this.value">
</div>

<div class="hint">Keyboard: WASD or arrows. Touch: press and hold buttons.</div>

<script>
let linear = 0, angular = 0;
let sending = false;
const keys = {};

function getSpeed() { return parseFloat(document.getElementById('maxSpeed').value); }
function getSteer() { return parseFloat(document.getElementById('maxSteer').value); }

function update() {
  let v = 0, w = 0;
  if (keys['w'] || keys['arrowup'])    v += getSpeed();
  if (keys['s'] || keys['arrowdown'])  v -= getSpeed();
  if (keys['a'] || keys['arrowleft'])  w += getSteer();
  if (keys['d'] || keys['arrowright']) w -= getSteer();
  // Diagonal: keep both v and w
  linear = v; angular = w;
  sendCmd();
}

function sendCmd() {
  let sl = document.getElementById('speedLabel');
  let cl = document.getElementById('cmdLabel');
  if (linear === 0 && angular === 0) {
    sl.textContent = 'STOPPED';
    sl.style.color = '#f85149';
  } else {
    sl.textContent = 'MOVING';
    sl.style.color = '#3fb950';
  }
  cl.textContent = 'v=' + linear.toFixed(2) + ' w=' + angular.toFixed(2);

  if (sending) return;
  sending = true;
  fetch('/cmd', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({linear: linear, angular: angular})
  }).then(() => { sending = false; }).catch(() => { sending = false; });
}

// Keyboard
document.addEventListener('keydown', e => {
  let k = e.key.toLowerCase();
  if (['w','a','s','d','arrowup','arrowdown','arrowleft','arrowright'].includes(k)) {
    e.preventDefault();
    if (!keys[k]) { keys[k] = true; update(); }
  }
  if (k === ' ') { e.preventDefault(); Object.keys(keys).forEach(k => keys[k] = false); linear=0; angular=0; sendCmd(); }
});
document.addEventListener('keyup', e => {
  let k = e.key.toLowerCase();
  if (keys[k]) { keys[k] = false; update(); }
});

// Touch/mouse buttons
function bindBtn(id, key) {
  let el = document.getElementById(id);
  function down(e) { e.preventDefault(); keys[key] = true; el.classList.add('active'); update(); }
  function up(e) { e.preventDefault(); keys[key] = false; el.classList.remove('active'); update(); }
  el.addEventListener('mousedown', down);
  el.addEventListener('mouseup', up);
  el.addEventListener('mouseleave', up);
  el.addEventListener('touchstart', down, {passive: false});
  el.addEventListener('touchend', up, {passive: false});
  el.addEventListener('touchcancel', up, {passive: false});
}
bindBtn('btnUp', 'w');
bindBtn('btnDown', 's');
bindBtn('btnLeft', 'a');
bindBtn('btnRight', 'd');
document.getElementById('btnStop').addEventListener('mousedown', () => {
  Object.keys(keys).forEach(k => keys[k] = false);
  document.querySelectorAll('.btn').forEach(b => b.classList.remove('active'));
  linear = 0; angular = 0; sendCmd();
});
document.getElementById('btnStop').addEventListener('touchstart', e => {
  e.preventDefault();
  Object.keys(keys).forEach(k => keys[k] = false);
  document.querySelectorAll('.btn').forEach(b => b.classList.remove('active'));
  linear = 0; angular = 0; sendCmd();
}, {passive: false});

// Safety: keep-alive every 200ms, auto-stop after 500ms server-side
setInterval(() => { if (linear !== 0 || angular !== 0) sendCmd(); }, 200);
</script>
</body></html>'''


class TeleopHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode())
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == '/cmd':
            length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(length) if length else b'{}'
            try:
                data = json.loads(body)
            except Exception:
                data = {}
            v = float(data.get('linear', 0))
            w = float(data.get('angular', 0))
            if ros_node:
                ros_node.set_cmd(v, w)
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(b'{"ok":true}')
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        pass


class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


class TeleopNode(Node):
    def __init__(self):
        super().__init__('teleop_server')
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.last_cmd_time = time.time()
        self.linear = 0.0
        self.angular = 0.0
        self._lock = threading.Lock()

        # Safety timer: stop if no command in 0.5s
        self.create_timer(0.1, self._safety_check)
        self.get_logger().info('Teleop server on port 8087')

    def set_cmd(self, v, w):
        with self._lock:
            self.linear = v
            self.angular = w
            self.last_cmd_time = time.time()
        twist = Twist()
        twist.linear.x = v
        twist.angular.z = w
        self.cmd_vel_pub.publish(twist)

    def _safety_check(self):
        with self._lock:
            elapsed = time.time() - self.last_cmd_time
            if elapsed > 0.5 and (self.linear != 0.0 or self.angular != 0.0):
                self.linear = 0.0
                self.angular = 0.0
                twist = Twist()
                self.cmd_vel_pub.publish(twist)
                self.get_logger().warn('Safety stop: no input for 0.5s')


def main():
    global ros_node
    rclpy.init()
    ros_node = TeleopNode()

    spin_thread = threading.Thread(target=rclpy.spin, args=(ros_node,), daemon=True)
    spin_thread.start()

    server = ThreadedHTTPServer(('0.0.0.0', 8087), TeleopHandler)
    ros_node.get_logger().info('HTTP server started on 0.0.0.0:8087')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass

    # Stop on exit
    twist = Twist()
    ros_node.cmd_vel_pub.publish(twist)
    server.server_close()
    ros_node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
