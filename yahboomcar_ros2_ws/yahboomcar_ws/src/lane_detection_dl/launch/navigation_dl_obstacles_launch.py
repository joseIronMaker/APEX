#!/usr/bin/env python3
"""
navigation_dl_obstacles_launch.py

Identical to navigation_with_obstacles_launch.py but uses U-Net DL
lane detection instead of the classical detector.

Drop-in replacement — Master.cpp sees the same topics.

Prerequisites:
  - Camera must be running (ros2 launch yahboomcar_depth camera_app.launch.py)
  - LiDAR must be running (ros2 launch sllidar_ros2 sllidar_c1_launch.py)
  - Chassis driver must be running
  - TensorRT engine at engine_path (default: ~/lane_model/unet_v41_lane_fp16.engine)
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
    engine_path = LaunchConfiguration('engine_path',
        default=os.path.expanduser('~/lane_model/unet_v41_lane_fp16.engine'))

    ctrl_pkg_dir = get_package_share_directory('navigation_control')
    dl_scripts_dir = os.path.join(
        get_package_share_directory('lane_detection'), 'scripts')

    obstacle_avoidance_script = os.path.join(ctrl_pkg_dir, 'scripts', 'obstacle_avoidance_server.py')
    camera_watchdog_script = os.path.join(ctrl_pkg_dir, 'scripts', 'camera_watchdog.py')
    direccionales_script = os.path.join(ctrl_pkg_dir, 'scripts', 'direccionales_node.py')

    # U-Net inference node (Python) — same node name as classical
    unet_script = os.path.join(dl_scripts_dir, 'unet_inference_node.py')

    return LaunchDescription([
        DeclareLaunchArgument('web', default_value='true',
            description='Enable web server (port 8084)'),
        DeclareLaunchArgument('headless', default_value='true',
            description='Run without GUI windows'),
        DeclareLaunchArgument('engine_path',
            default_value=os.path.expanduser('~/lane_model/unet_v41_lane_fp16.engine'),
            description='Path to U-Net TensorRT engine'),

        # --- Perception: U-Net Lane detection (Python + TensorRT) ---
        ExecuteProcess(
            cmd=['python3', unet_script,
                 '--ros-args',
                 '-p', ['engine_path:=', engine_path],
                 '-p', ['enable_web_view:=', enable_web_view],
                 '-p', ['headless:=', headless],
            ],
            output='screen'),

        # --- Perception: Object detection (LiDAR) — unchanged ---
        Node(
            package='object_detection',
            executable='object_detection_pcl',
            name='object_detection_pcl',
            parameters=[{
                'enable_web_view': enable_web_view,
                'headless': headless,
            }],
            output='screen'),

        # --- Control: Master v3 with obstacle avoidance — unchanged ---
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
                'enabled': False,
                'slow_dist': 1.0,
                'stop_dist': 0.6,
                'clear_dist': 0.65,
                'min_pass_time': 7.0,
                'lane_change_time': 3.0,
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
