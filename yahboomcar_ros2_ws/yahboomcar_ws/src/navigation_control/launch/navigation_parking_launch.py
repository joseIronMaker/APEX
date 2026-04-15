#!/usr/bin/env python3
"""
navigation_parking_launch.py

Launches the full lane-following + perpendicular forward parking pipeline:
  1. Lane detection (C++) — camera processing, publishes control signals
  2. Object detection (C++) — LiDAR clustering, publishes /obstacle_summary + /obstacle_zones
  3. Master parking (C++) — lane following + LiDAR-guided forward parking state machine
     SCANNING → PASSING → PULL_OUT → DRIVE_IN → PARKED
  4. Parking server (Python) — web UI on port 8085
  5. Camera watchdog

Web: port 8085 — both MJPEG streams + parking tuning.

Prerequisites:
  - Camera must be running (ros2 launch yahboomcar_depth camera_app.launch.py)
  - LiDAR must be running (ros2 launch sllidar_ros2 sllidar_c1_launch.py)
  - Chassis driver must be running (ros2 run yahboomcar_bringup Ackman_driver_A1)
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    enable_web_view = LaunchConfiguration('web', default='true')
    headless = LaunchConfiguration('headless', default='true')

    ctrl_pkg_dir = get_package_share_directory('navigation_control')

    parking_script = os.path.join(ctrl_pkg_dir, 'scripts', 'parking_server.py')
    camera_watchdog_script = os.path.join(ctrl_pkg_dir, 'scripts', 'camera_watchdog.py')

    return LaunchDescription([
        DeclareLaunchArgument('web', default_value='true',
            description='Enable web server (port 8085)'),
        DeclareLaunchArgument('headless', default_value='true',
            description='Run without GUI windows'),

        # --- Perception: Lane detection (U-Net DL v4.1) ---
        Node(
            package='lane_detection',
            executable='image_subscriber_dl',
            name='line_detection',
            parameters=[{
                'engine_path': '/home/jetson/lane_model/unet_v41_lane_fp16.engine',
                'enable_web_view': enable_web_view,
                'headless': headless,
                'processing_enabled': True,
            }],
            output='screen'),

        # --- Perception: Object detection PARKING (short-range + temporal filter) ---
        Node(
            package='object_detection',
            executable='object_detection_parking',
            name='object_detection_parking',
            parameters=[{
                'range_max': 2.0,
                'range_min': 0.08,
                'cluster_tolerance': 0.08,
                'min_cluster_size': 3,
                'persist_window': 5,
                'persist_min': 2,
                'persist_radius': 0.06,
                'enable_web_view': enable_web_view,
                'headless': headless,
            }],
            output='screen'),

        # --- Control: Master parking (LiDAR-guided forward) ---
        Node(
            package='navigation_control',
            executable='master_parking',
            name='master_parking',
            parameters=[{
                'kp_cte': 1.7,
                'kp_heading': 0.35,
                'kff': 0.0,
                'max_speed': 0.25,
                'min_speed': 0.08,
                'kv_curve': 0.85,
                'max_angular': 1.0,
                'steer_bias': 0.02,
                'ccw_steer_bias': 0.08,
                'clockwise': True,
                'scan_right': True,
                'enabled': False,
                'scan_dist_min': 0.10,
                'scan_dist_max': 0.40,
                'min_gap': 0.15,
                'gap_confirm_frames': 3,
                'approach_speed': 0.20,
                'turn_steer': 0.85,
                'post_pass_drive': 0.20,
                'pause_time': 0.4,
                'k_center': 0.5,
                'pullout_max_time': 15.0,
                'target_depth': 0.12,
                'p0_time': 2.0,
                'p1_time': 3.0,
                'p15_time': 4.5,
                'p15_steer_time': 2.5,
                'p2_base_steer': 0.0,
            }],
            output='screen'),

        # --- Web UI: parking tuning (port 8085) ---
        ExecuteProcess(
            cmd=['python3', parking_script],
            condition=IfCondition(enable_web_view),
            output='screen'),

        # --- Watchdog: process-only restart (no USB reset) ---
        ExecuteProcess(
            cmd=['python3', camera_watchdog_script],
            output='screen'),
    ])
