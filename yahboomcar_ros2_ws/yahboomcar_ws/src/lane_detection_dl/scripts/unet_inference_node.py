#!/usr/bin/env python3
"""
unet_inference_node.py — U-Net lane detection with TensorRT.

Drop-in replacement for image_subscriber.cpp (classical detector).
Replicates the full state machine: BOTH/ONE/NO_LINES/RECOVERING,
one-line inference, inertial navigation, recovery blending, adaptive width.

Publishes the same topics with the same formats — Master.cpp sees no difference.

Usage:
  python3 unet_inference_node.py --ros-args \
      -p engine_path:=$HOME/lane_model/unet_lane_fp16.engine \
      -p processing_enabled:=true
"""

import os
import math
import numpy as np
import cv2
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # noqa: F401

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rcl_interfaces.msg import SetParametersResult
from sensor_msgs.msg import Image
from geometry_msgs.msg import Vector3
from std_msgs.msg import UInt8, Float32, Int16
from cv_bridge import CvBridge

from birdeye import (
    PROC_WIDTH, PROC_HEIGHT, DEFAULT_PERSP,
    compute_perspective_matrices, warp_to_birdeye,
    mask_to_polynomials,
)

NET_SIZE = 128

# Lane states — identical to image_subscriber.cpp enum
BOTH_LINES = 0
ONE_LINE = 1
NO_LINES = 2
RECOVERING = 3


# ============================================================
# TensorRT Engine Wrapper
# ============================================================
class TRTEngine:
    def __init__(self, engine_path):
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, 'rb') as f:
            runtime = trt.Runtime(logger)
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()
        self.inputs = []
        self.outputs = []

        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = self.engine.get_tensor_shape(name)
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            device_mem = cuda.mem_alloc(int(np.prod(shape)) * np.dtype(dtype).itemsize)
            self.context.set_tensor_address(name, int(device_mem))
            host_mem = cuda.pagelocked_empty(int(np.prod(shape)), dtype)
            entry = {'host': host_mem, 'device': device_mem, 'shape': shape}
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.append(entry)
            else:
                self.outputs.append(entry)

    def infer(self, input_data):
        np.copyto(self.inputs[0]['host'], input_data.ravel())
        cuda.memcpy_htod_async(self.inputs[0]['device'], self.inputs[0]['host'], self.stream)
        self.context.execute_async_v3(stream_handle=self.stream.handle)
        cuda.memcpy_dtoh_async(self.outputs[0]['host'], self.outputs[0]['device'], self.stream)
        self.stream.synchronize()
        return self.outputs[0]['host'].reshape(self.outputs[0]['shape'])


# ============================================================
# Helper: evaluate polynomial at row
# ============================================================
def poly_at(poly, row):
    return poly[0] + poly[1] * row + poly[2] * row * row


# ============================================================
# Inference Node — Full state machine matching image_subscriber.cpp
# ============================================================
class UNetInferenceNode(Node):
    def __init__(self):
        super().__init__('line_detection')

        # --- Parameters (same names & defaults as image_subscriber.cpp) ---
        # Static params (matching classical detector interface)
        self.declare_parameter('engine_path', '')
        self.declare_parameter('processing_enabled', False)
        self.declare_parameter('enable_web_view', True)       # compat with classical
        self.declare_parameter('headless', True)              # compat with classical
        # Control params (shared with classical)
        self.declare_parameter('lane_width_px', 235)
        self.declare_parameter('smooth_alpha', 0.6)
        self.declare_parameter('recovery_blend_frames', 10)
        self.declare_parameter('max_inertial_frames', 90)
        self.declare_parameter('inertial_straighten_rate', 0.005)
        self.declare_parameter('center_offset_px', 24)
        for k, v in DEFAULT_PERSP.items():
            self.declare_parameter(f'persp_{k}', v)

        engine_path = self.get_parameter('engine_path').value
        self.processing_enabled = self.get_parameter('processing_enabled').value
        self.publish_debug = self.get_parameter('enable_web_view').value
        self.lane_width_px = self.get_parameter('lane_width_px').value
        self.smooth_alpha = self.get_parameter('smooth_alpha').value
        self.recovery_blend_frames = self.get_parameter('recovery_blend_frames').value
        self.max_inertial_frames = self.get_parameter('max_inertial_frames').value
        self.inertial_straighten_rate = self.get_parameter('inertial_straighten_rate').value
        self.center_offset_px = self.get_parameter('center_offset_px').value

        # Perspective transform
        persp = {k: self.get_parameter(f'persp_{k}').value for k in DEFAULT_PERSP}
        self.M, self.M_inv = compute_perspective_matrices(persp)

        # CLAHE
        self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

        # Load TensorRT engine
        if not engine_path or not os.path.exists(engine_path):
            self.get_logger().error(f'Engine not found: {engine_path}')
            raise FileNotFoundError(engine_path)
        self.trt_engine = TRTEngine(engine_path)
        self.get_logger().info(f'U-Net engine loaded: {engine_path}')

        # --- State (mirrors image_subscriber.cpp) ---
        self.bridge = CvBridge()
        self.lane_state = NO_LINES
        self.prev_lane_state = NO_LINES

        # Smoothed polynomials
        self.poly_left_smooth = None
        self.poly_right_smooth = None
        self.has_smooth_left = False
        self.has_smooth_right = False

        # Last known good values
        self.poly_left_last = np.zeros(3)
        self.poly_right_last = np.zeros(3)

        # Control state
        self.last_cte = 0.0
        self.last_heading = 0.0
        self.last_curvature = 0.0
        self.last_good_angle = 90.0
        self.last_good_distance = 0.0

        # Counters
        self.frames_no_lines = 0
        self.frames_recovering = 0
        self.frames_one_line = 0
        self.confidence = 0.0

        # Adaptive width
        self.width_ema = float(self.lane_width_px)
        self.has_width_history = False

        self.processing_busy = False

        # --- Publishers (same topics as image_subscriber.cpp) ---
        self.control_ref_pub = self.create_publisher(Vector3, '/lane_detection/control_ref', 10)
        self.lane_state_pub = self.create_publisher(UInt8, '/lane_detection/lane_state', 10)
        self.confidence_pub = self.create_publisher(Float32, '/lane_detection/confidence', 10)
        self.center_pub = self.create_publisher(Int16, '/distance_center_line', 10)
        self.angle_pub = self.create_publisher(UInt8, '/angle_line_now', 10)
        if self.publish_debug:
            self.debug_pub = self.create_publisher(Image, '/lane_detection/debug_image', 10)

        # --- Subscriber (same QoS as image_subscriber.cpp) ---
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST, depth=1
        )
        self.create_subscription(Image,
            '/ascamera_hp60c/camera_publisher/rgb0/image',
            self.image_cb, sensor_qos)

        self.add_on_set_parameters_callback(self.param_cb)
        self.get_logger().info('U-Net lane detection ready (full state machine)')

    # ============================================================
    # Parameter callback
    # ============================================================
    def param_cb(self, params):
        for p in params:
            if p.name == 'processing_enabled':
                self.processing_enabled = p.value
                self.get_logger().info(f'Processing {"ENABLED" if p.value else "DISABLED"}')
            elif p.name == 'lane_width_px':
                self.lane_width_px = p.value
            elif p.name == 'smooth_alpha':
                self.smooth_alpha = p.value
            elif p.name == 'recovery_blend_frames':
                self.recovery_blend_frames = p.value
            elif p.name == 'max_inertial_frames':
                self.max_inertial_frames = p.value
            elif p.name == 'inertial_straighten_rate':
                self.inertial_straighten_rate = p.value
            elif p.name == 'center_offset_px':
                self.center_offset_px = p.value
            elif p.name == 'enable_web_view':
                self.publish_debug = p.value
            self.get_logger().info(f"Parameter '{p.name}' updated")
        return SetParametersResult(successful=True)

    # ============================================================
    # Main callback
    # ============================================================
    def image_cb(self, msg):
        if not self.processing_enabled or self.processing_busy:
            return
        self.processing_busy = True
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            self.process_frame(frame)
        except Exception as e:
            self.get_logger().error(f'Error: {e}')
        finally:
            self.processing_busy = False

    # ============================================================
    # Process frame
    # ============================================================
    def process_frame(self, frame):
        proc = cv2.resize(frame, (PROC_WIDTH, PROC_HEIGHT))
        birdeye = warp_to_birdeye(proc, self.M)

        # Preprocess: HLS L channel + CLAHE (same as C++)
        hls = cv2.cvtColor(birdeye, cv2.COLOR_BGR2HLS)
        L_clahe = self.clahe.apply(hls[:, :, 1])

        # U-Net inference
        net_input = cv2.resize(L_clahe, (NET_SIZE, NET_SIZE)).astype(np.float32) / 255.0
        output = self.trt_engine.infer(net_input)
        mask = np.argmax(output[0], axis=0).astype(np.uint8)

        # Extract polynomials from segmentation mask
        left_poly, right_poly, left_ok, right_ok = mask_to_polynomials(mask)

        # --- Update lane state (same logic as C++ update_lane_state) ---
        self.update_lane_state(left_ok, right_ok)

        # --- Smooth polynomials (EMA, same as C++ smooth_polynomial) ---
        alpha = self.smooth_alpha
        if left_ok and left_poly is not None:
            if self.has_smooth_left:
                self.poly_left_smooth = alpha * left_poly + (1 - alpha) * self.poly_left_smooth
            else:
                self.poly_left_smooth = left_poly.copy()
                self.has_smooth_left = True

        if right_ok and right_poly is not None:
            if self.has_smooth_right:
                self.poly_right_smooth = alpha * right_poly + (1 - alpha) * self.poly_right_smooth
            else:
                self.poly_right_smooth = right_poly.copy()
                self.has_smooth_right = True

        # Working polynomials for this frame
        dl = self.poly_left_smooth if self.has_smooth_left else self.poly_left_last
        dr = self.poly_right_smooth if self.has_smooth_right else self.poly_right_last

        # --- Crossing guard (same as C++) ---
        if dl is not None and dr is not None:
            for cr in [PROC_HEIGHT - 1, PROC_HEIGHT // 2, PROC_HEIGHT // 4, 0]:
                if poly_at(dr, cr) < poly_at(dl, cr) + 10:
                    # Lines cross — infer right from left
                    dr = np.array([dl[0] + self.get_effective_width(), dl[1], dl[2]])
                    self.has_smooth_right = False
                    right_ok = False
                    break

        # --- State-dependent processing (same switch as C++) ---
        have_valid_polys = False

        if self.lane_state == BOTH_LINES:
            if dl is not None and dr is not None:
                self.update_adaptive_width(dl, dr)
                self.compute_and_publish_control(dl, dr)
                have_valid_polys = True

        elif self.lane_state == ONE_LINE:
            ew = self.get_effective_width()
            if left_ok and not right_ok and dl is not None:
                dr = np.array([dl[0] + ew, dl[1], dl[2]])
            elif right_ok and not left_ok and dr is not None:
                dl = np.array([dr[0] - ew, dr[1], dr[2]])
            if dl is not None and dr is not None:
                self.compute_and_publish_control(dl, dr)
                have_valid_polys = True

        elif self.lane_state == NO_LINES:
            self.navigate_inertial()
            have_valid_polys = False

        elif self.lane_state == RECOVERING:
            if dl is not None and dr is not None:
                self.compute_and_publish_control(dl, dr)
                # Blend with last good values
                self.blend_recovery()
                have_valid_polys = True

        # Save last polynomials
        if dl is not None:
            self.poly_left_last = dl.copy()
        if dr is not None:
            self.poly_right_last = dr.copy()

        # --- Publish confidence ---
        self.confidence = self.compute_confidence(left_ok, right_ok)
        conf_msg = Float32()
        conf_msg.data = float(self.confidence)
        self.confidence_pub.publish(conf_msg)

        # --- Publish lane state ---
        state_msg = UInt8()
        state_msg.data = self.lane_state
        self.lane_state_pub.publish(state_msg)

        # --- Debug image ---
        if self.publish_debug:
            self.publish_debug_image(birdeye, mask, dl, dr)

    # ============================================================
    # State machine (replicates C++ update_lane_state)
    # ============================================================
    def update_lane_state(self, left_ok, right_ok):
        self.prev_lane_state = self.lane_state

        if left_ok and right_ok:
            if self.lane_state == NO_LINES:
                self.lane_state = RECOVERING
                self.frames_recovering = 0
            else:
                self.lane_state = BOTH_LINES
            self.frames_no_lines = 0
            self.frames_one_line = 0

        elif left_ok or right_ok:
            self.frames_one_line += 1
            if self.lane_state == NO_LINES:
                self.lane_state = RECOVERING
                self.frames_recovering = 0
            elif self.frames_one_line > 15:
                self.lane_state = NO_LINES
                self.frames_no_lines = 0
            else:
                self.lane_state = ONE_LINE

        else:
            self.frames_no_lines += 1
            if self.frames_no_lines > 5:
                self.lane_state = NO_LINES

        # RECOVERING → BOTH transition
        if self.lane_state == RECOVERING:
            self.frames_recovering += 1
            if self.frames_recovering >= self.recovery_blend_frames:
                self.lane_state = BOTH_LINES

    # ============================================================
    # Control reference (replicates C++ publish_control_ref)
    # ============================================================
    def compute_and_publish_control(self, dl, dr):
        center_cam = PROC_WIDTH / 2.0
        half_width = PROC_WIDTH / 2.0
        bot_row = PROC_HEIGHT - 1

        # CTE (same formula as C++)
        center_lines_bot = (poly_at(dl, bot_row) + poly_at(dr, bot_row)) / 2.0
        cte = float(np.clip((center_cam - center_lines_bot) / half_width, -1.0, 1.0))

        # Heading (same formula as C++)
        near_row = PROC_HEIGHT - 1
        far_row = int(PROC_HEIGHT * 0.4)
        center_near = (poly_at(dl, near_row) + poly_at(dr, near_row)) / 2.0
        center_far = (poly_at(dl, far_row) + poly_at(dr, far_row)) / 2.0
        lane_dx = center_far - center_near
        lane_dy = -(far_row - near_row)
        heading = float(np.clip(-math.atan2(lane_dx, -lane_dy) / 0.7854, -1.0, 1.0))
        self.last_heading = 0.4 * heading + 0.6 * self.last_heading

        # Curvature (same formula as C++)
        avg_c = 0.5 * (dl[2] + dr[2])
        curvature = float(np.clip(-avg_c / 0.003, -1.0, 1.0))
        self.last_curvature = 0.4 * curvature + 0.6 * self.last_curvature

        self.last_cte = cte
        self.last_good_angle = 90.0 + math.degrees(math.atan2(abs(lane_dx), abs(lane_dy)))
        self.last_good_distance = center_cam - center_lines_bot

        # Publish control_ref
        ref = Vector3()
        ref.x = cte
        ref.y = self.last_heading
        ref.z = self.last_curvature
        self.control_ref_pub.publish(ref)

        # Legacy topics
        center_msg = Int16()
        center_msg.data = int(center_cam - center_lines_bot)
        self.center_pub.publish(center_msg)

        angle_msg = UInt8()
        angle_msg.data = int(np.clip(self.last_good_angle, 0, 180))
        self.angle_pub.publish(angle_msg)

    # ============================================================
    # Inertial navigation (replicates C++ navigate_inertial)
    # ============================================================
    def navigate_inertial(self):
        blend = min(1.0, self.frames_no_lines * self.inertial_straighten_rate)

        # CTE decays, heading and curvature preserved (for curves)
        inertial_cte = self.last_cte * (1.0 - blend)

        ref = Vector3()
        ref.x = inertial_cte
        ref.y = self.last_heading
        ref.z = self.last_curvature
        self.control_ref_pub.publish(ref)

        # Stop inertial after max frames
        if self.frames_no_lines >= self.max_inertial_frames:
            ref.x = 0.0
            ref.y = 0.0
            ref.z = 0.0
            self.control_ref_pub.publish(ref)

    # ============================================================
    # Recovery blending (replicates C++ blend_recovery)
    # ============================================================
    def blend_recovery(self):
        t = self.frames_recovering / max(1, self.recovery_blend_frames)
        t = t * t * (3.0 - 2.0 * t)  # smoothstep

        self.last_cte = self.last_good_distance * (1.0 - t) + self.last_cte * t
        # heading and curvature already EMA-smoothed

    # ============================================================
    # Adaptive width (replicates C++ update_adaptive_width)
    # ============================================================
    def update_adaptive_width(self, dl, dr):
        weights = [0.5, 0.3, 0.2]
        rows = [PROC_HEIGHT - 1, PROC_HEIGHT // 2, 0]
        total_w = sum(w * (poly_at(dr, r) - poly_at(dl, r)) for w, r in zip(weights, rows))

        if total_w > 20:
            if self.has_width_history:
                self.width_ema = 0.95 * self.width_ema + 0.05 * total_w
            else:
                self.width_ema = total_w
                self.has_width_history = True

    def get_effective_width(self):
        if self.has_width_history:
            return self.width_ema
        return float(self.lane_width_px)

    # ============================================================
    # Confidence (replicates C++ compute_confidence)
    # ============================================================
    def compute_confidence(self, left_ok, right_ok):
        if left_ok and right_ok:
            raw = 1.0
        elif left_ok or right_ok:
            raw = 0.6
        else:
            raw = 0.0
        # EMA
        return 0.9 * self.confidence + 0.1 * raw

    # ============================================================
    # Debug image
    # ============================================================
    def publish_debug_image(self, birdeye, mask, dl, dr):
        vis = birdeye.copy()

        # Mask overlay
        overlay = np.zeros_like(vis)
        mask_resized = cv2.resize(mask, (PROC_WIDTH, PROC_HEIGHT), interpolation=cv2.INTER_NEAREST)
        overlay[mask_resized == 1] = [0, 255, 0]
        overlay[mask_resized == 2] = [0, 0, 255]
        vis = cv2.addWeighted(vis, 0.7, overlay, 0.3, 0)

        # Draw polynomials
        rows = np.arange(0, PROC_HEIGHT)
        if dl is not None:
            cols = np.clip(poly_at(dl, rows), 0, PROC_WIDTH - 1).astype(int)
            pts = np.column_stack([cols, rows]).reshape(-1, 1, 2)
            cv2.polylines(vis, [pts], False, (0, 255, 0), 2)
        if dr is not None:
            cols = np.clip(poly_at(dr, rows), 0, PROC_WIDTH - 1).astype(int)
            pts = np.column_stack([cols, rows]).reshape(-1, 1, 2)
            cv2.polylines(vis, [pts], False, (0, 0, 255), 2)

        # Center line (red)
        if dl is not None and dr is not None:
            for r in range(PROC_HEIGHT - 1, 0, -4):
                cx = int((poly_at(dl, r) + poly_at(dr, r)) / 2)
                cv2.circle(vis, (cx, r), 1, (0, 0, 255), -1)

        # Status text
        state_names = {BOTH_LINES: 'BOTH', ONE_LINE: 'ONE', NO_LINES: 'NONE', RECOVERING: 'RECOV'}
        st = state_names.get(self.lane_state, '?')
        cv2.putText(vis, f'U-Net | {st} | conf={self.confidence:.2f}',
                    (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        cv2.putText(vis, f'CTE={self.last_cte:.2f} H={self.last_heading:.2f} C={self.last_curvature:.2f}',
                    (5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        cv2.putText(vis, f'W={self.width_ema:.0f}px',
                    (5, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

        # Inertial fuel bar
        if self.lane_state == NO_LINES:
            fuel = max(0.0, 1.0 - self.frames_no_lines / self.max_inertial_frames)
            bar_w = int(fuel * 100)
            cv2.rectangle(vis, (10, PROC_HEIGHT - 10), (10 + bar_w, PROC_HEIGHT - 5),
                          (0, int(fuel * 255), int((1 - fuel) * 255)), -1)
            cv2.putText(vis, 'INERTIAL', (10, PROC_HEIGHT - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 165, 255), 1)

        debug_msg = self.bridge.cv2_to_imgmsg(vis, 'bgr8')
        self.debug_pub.publish(debug_msg)


def main(args=None):
    rclpy.init(args=args)
    node = UNetInferenceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
