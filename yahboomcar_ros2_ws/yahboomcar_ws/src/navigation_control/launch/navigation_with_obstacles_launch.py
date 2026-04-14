#!/usr/bin/env python3
"""
navigation_with_obstacles_launch.py

Launches the full lane-following + obstacle avoidance pipeline:
  1. Lane detection (C++) — camera processing, publishes control signals
  2. Object detection (C++) — LiDAR clustering, publishes /obstacle_summary + /obstacle_zones
  3. Master obstacles (C++) — lane following + obstacle avoidance state machine
  4. Obstacle avoidance server (Python) — unified web UI on port 8084
     (START/STOP + both streams view-only + live distances + obstacle param tuning)
  5. Camera watchdog

Web: single port 8084 — both MJPEG streams + obstacle avoidance tuning.
For individual lane/object tuning, use their standalone launch files.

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

    obstacle_avoidance_script = os.path.join(ctrl_pkg_dir, 'scripts', 'obstacle_avoidance_server.py')
    camera_watchdog_script = os.path.join(ctrl_pkg_dir, 'scripts', 'camera_watchdog.py')
    direccionales_script = os.path.join(ctrl_pkg_dir, 'scripts', 'direccionales_node.py')

    return LaunchDescription([
        DeclareLaunchArgument('web', default_value='true',
            description='Enable web server (port 8084)'),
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
            }],
            output='screen'),

        # --- Perception: Object detection (LiDAR) ---
        Node(
            package='object_detection',
            executable='object_detection_pcl',
            name='object_detection_pcl',
            parameters=[{
                'enable_web_view': enable_web_view,
                'headless': headless,
            }],
            output='screen'),

        # --- Control: Master v3 with obstacle avoidance ---
        Node(
            package='navigation_control',
            executable='master_obstacles',
            name='master_control',
            parameters=[{
                'kp_cte': 1.7,
                'kp_heading': 0.35,
                'kff': 0.0,
                'max_speed': 0.25,
                'min_speed': 0.08,
                'kv_curve': 0.85,
                'max_angular': 1.0,
                'steer_bias': -0.04,
                'enabled': False,
                'slow_dist': 1.0,
                'stop_dist': 0.6,
                'clear_dist': 0.65,
                'min_pass_time': 7.0,
                'lane_change_time': 3.25,
                'return_lane_change_time': 3.0,
                'lane_change_steer': 0.4,
                'post_pass_delay': 1.0,
            }],
            output='screen'),

        # --- Unified UI: visualization + obstacle tuning (port 8084) ---
        ExecuteProcess(
            cmd=['python3', obstacle_avoidance_script],
            condition=IfCondition(enable_web_view),
            output='screen'),

        # --- Direccionales (Arduino Nano + 4 LEDs via USB) ---
        ExecuteProcess(
            cmd=['python3', direccionales_script],
            output='screen'),

        # --- Watchdog: auto-restart camera ---
        ExecuteProcess(
            cmd=['python3', camera_watchdog_script],
            output='screen'),
    ])
