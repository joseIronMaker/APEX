#!/usr/bin/env python3
"""
navigation_dl_signals_launch.py — Prueba 1: Señales de tránsito

Lane following (U-Net DL) + YOLO stop sign + classical crosswalk detection.
No obstacles in this test — only signal response.

Prerequisites:
  - Camera running
  - Chassis driver running
  - U-Net TensorRT engine
  - YOLOv8n TensorRT engine (for stop sign detection)
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    enable_web_view = LaunchConfiguration('web', default='true')
    headless = LaunchConfiguration('headless', default='true')
    unet_engine = LaunchConfiguration('unet_engine',
        default=os.path.expanduser('~/lane_model/unet_v41_lane_fp16.engine'))
    yolo_engine = LaunchConfiguration('yolo_engine',
        default=os.path.expanduser('~/yolo_model/yolov8n_fp16.engine'))

    dl_scripts_dir = os.path.join(
        get_package_share_directory('lane_detection'), 'scripts')
    ctrl_pkg_dir = get_package_share_directory('navigation_control')
    camera_watchdog_script = os.path.join(ctrl_pkg_dir, 'scripts', 'camera_watchdog.py')
    direccionales_script = os.path.join(ctrl_pkg_dir, 'scripts', 'direccionales_node.py')
    unet_script = os.path.join(dl_scripts_dir, 'unet_inference_node.py')

    return LaunchDescription([
        DeclareLaunchArgument('web', default_value='true'),
        DeclareLaunchArgument('headless', default_value='true'),
        DeclareLaunchArgument('unet_engine',
            default_value=os.path.expanduser('~/lane_model/unet_v41_lane_fp16.engine')),
        DeclareLaunchArgument('yolo_engine',
            default_value=os.path.expanduser('~/yolo_model/yolov8n_fp16.engine')),

        # --- Perception: U-Net Lane detection (TensorRT GPU) ---
        ExecuteProcess(
            cmd=['python3', unet_script,
                 '--ros-args',
                 '-p', ['engine_path:=', unet_engine],
                 '-p', ['enable_web_view:=', enable_web_view],
                 '-p', ['headless:=', headless],
            ],
            output='screen'),

        # --- Perception: YOLO stop sign + classical crosswalk ---
        Node(
            package='traffic_detection',
            executable='traffic_detector',
            name='traffic_detector',
            parameters=[{
                'processing_enabled': True,  # auto-on so streams visible from page load
                'enable_debug': True,
                'process_every_n': 3,
                'confirm_frames': 3,
                'confirm_window': 5,
                # YOLO stop sign
                'yolo_engine_path': os.path.expanduser('~/yolo_model/yolov8n_fp16.engine'),
                'yolo_conf_thresh': 0.15,
                'yolo_nms_thresh': 0.45,
                'sign_min_area_pct': 0.3,  # 4x mas sensible (era 1.2)
                # Classical crosswalk
                'white_thresh': 170,
                'min_stripes': 3,
                'stripe_min_white_pct': 15.0,
                'stripe_min_rows': 3,
                'crosswalk_roi_top_pct': 55,
                'crosswalk_roi_bot_pct': 95,
            }],
            output='screen'),

        # --- Control: MasterSignals (lane follow + 5s stops) ---
        Node(
            package='navigation_control',
            executable='master_signals',
            name='master_control',
            parameters=[{
                'kp_cte': 1.7,
                'kp_heading': 0.35,
                'kff': 0.0,
                'max_speed': 0.20,
                'min_speed': 0.08,
                'kv_curve': 0.85,
                'max_angular': 1.0,
                'steer_bias': -0.04,
                'ccw_steer_bias': 0.08,
                'clockwise': True,
                'enabled': False,         # FSM off by default — user clicks START
                'motors_armed': False,    # safety: motors disarmed by default
                'wait_time': 5.0,
                'cooldown_time': 5.0,
                'resume_ramp': 1.0,
                'approach_time': 4.0,     # MAX seconds in APPROACHING (safety bound)
                'approach_speed': 0.15,
                'lost_sight_time': 2.0,   # sec without sign in APPROACHING -> stop NOW
            }],
            output='screen'),

        # --- Direccionales (Arduino Nano + 4 LEDs via USB) ---
        ExecuteProcess(
            cmd=['python3', direccionales_script],
            output='screen'),

        # --- Watchdog ---
        ExecuteProcess(
            cmd=['python3', camera_watchdog_script],
            output='screen'),
    ])
