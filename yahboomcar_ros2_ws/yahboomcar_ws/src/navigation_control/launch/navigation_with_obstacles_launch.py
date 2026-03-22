#!/usr/bin/env python3
"""
navigation_with_obstacles_launch.py

Launches the full lane-following + obstacle avoidance pipeline:
  1. Lane detection (C++) — camera processing, publishes control signals
  2. Lane detection web server (Python) — MJPEG debug on port 8081
  3. Object detection (C++) — LiDAR clustering, publishes /obstacle_summary + /obstacle_zones
  4. Object detection web server (Python) — MJPEG LiDAR view on port 8083
  5. Master obstacles (C++) — lane following + obstacle avoidance state machine
  6. Control tuning server (Python) — web UI on port 8082
  7. Camera watchdog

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

    lane_pkg_dir = get_package_share_directory('lane_detection')
    ctrl_pkg_dir = get_package_share_directory('navigation_control')
    obj_pkg_dir = get_package_share_directory('object_detection')

    lane_web_script = os.path.join(lane_pkg_dir, 'scripts', 'web_video_server.py')
    control_tuning_script = os.path.join(ctrl_pkg_dir, 'scripts', 'control_tuning_server.py')
    camera_watchdog_script = os.path.join(ctrl_pkg_dir, 'scripts', 'camera_watchdog.py')
    obj_web_script = os.path.join(obj_pkg_dir, 'scripts', 'web_video_server.py')

    return LaunchDescription([
        DeclareLaunchArgument('web', default_value='true',
            description='Enable web servers (8081, 8082, 8083)'),
        DeclareLaunchArgument('headless', default_value='true',
            description='Run without GUI windows'),

        # --- Perception: Lane detection ---
        Node(
            package='lane_detection',
            executable='image_subscriber',
            name='line_detection',
            parameters=[{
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

        # --- Debug: Lane detection web view (port 8081) ---
        ExecuteProcess(
            cmd=['python3', lane_web_script],
            condition=IfCondition(enable_web_view),
            output='screen'),

        # --- Debug: Object detection web view (port 8083) ---
        ExecuteProcess(
            cmd=['python3', obj_web_script],
            condition=IfCondition(enable_web_view),
            output='screen'),

        # --- Control: Master v3 with obstacle avoidance ---
        Node(
            package='navigation_control',
            executable='master_obstacles',
            name='master_control',
            parameters=[{
                'kp_cte': 0.85,
                'kp_heading': 0.6,
                'kff': 0.2,
                'max_speed': 0.22,
                'kv_curve': 0.85,
                'max_angular': 1.0,
                'enabled': False,
                'pass_offset': -0.3,
                'slow_dist': 0.6,
                'stop_dist': 0.4,
                'clear_dist': 0.8,
            }],
            output='screen'),

        # --- Tuning: Control parameter web UI (port 8082) ---
        ExecuteProcess(
            cmd=['python3', control_tuning_script],
            condition=IfCondition(enable_web_view),
            output='screen'),

        # --- Watchdog: auto-restart camera ---
        ExecuteProcess(
            cmd=['python3', camera_watchdog_script],
            output='screen'),
    ])
