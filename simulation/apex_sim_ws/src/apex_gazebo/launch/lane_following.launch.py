"""
lane_following.launch.py — Navegación en pista SIN obstáculos (Prueba 1 sin señales).

Mismo pipeline que el robot real (navigation_without_obstacles_launch.py):
  cámara HP60C (simulada) -> lane_detection/image_subscriber (detector clásico)
    -> /lane_detection/control_ref -> navigation_control/master -> /cmd_vel -> Gazebo
y además lane_metrics (ground truth) que guarda CSV/JSON en output_dir.

  ros2 launch apex_gazebo lane_following.launch.py [gui:=true] [direction:=ccw|cw]
      [lane:=right|left] [max_speed:=0.25] [laps:=0] [output_dir:=/tmp/apex_metrics]

Diferencias intencionales con el robot real (compensaciones mecánicas del robot
físico que en simulación no existen):
  steer_bias = 0        (sesgo del servo: -0.04 CW / +0.08 CCW en el robot)
  center_offset_px = 0  (24 px ≈ 4 cm en el robot: compensa el montaje de la cámara)
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription,
                            RegisterEventHandler, TimerAction)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    gz_share = get_package_share_directory('apex_gazebo')
    arg = LaunchConfiguration
    args = [
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('direction', default_value='ccw'),
        DeclareLaunchArgument('lane', default_value='right'),
        DeclareLaunchArgument('start_s', default_value='33.5'),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('max_speed', default_value='0.25'),
        DeclareLaunchArgument('kp_cte', default_value='1.7'),
        DeclareLaunchArgument('kp_heading', default_value='0.35'),
        DeclareLaunchArgument('kff', default_value='0.0'),
        DeclareLaunchArgument('steer_bias', default_value='0.0'),
        DeclareLaunchArgument('center_offset_px', default_value='0'),
        DeclareLaunchArgument('laps', default_value='0'),
        DeclareLaunchArgument('output_dir', default_value='/tmp/apex_metrics'),
        DeclareLaunchArgument('label', default_value='master_classic'),
        DeclareLaunchArgument('debug_image', default_value='false'),
    ]

    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(gz_share, 'launch', 'sim.launch.py')),
        launch_arguments={k: arg(k) for k in
                          ('gui', 'direction', 'lane', 'start_s', 'rviz')}.items())

    lane_node = Node(
        package='lane_detection', executable='image_subscriber', name='line_detection',
        output='log',
        parameters=[{'processing_enabled': True, 'headless': True,
                     'center_offset_px': ParameterValue(arg('center_offset_px'), value_type=int),
                     'enable_web_view': ParameterValue(arg('debug_image'), value_type=bool),
                     'use_sim_time': True}])

    master = Node(
        package='navigation_control', executable='master', name='master_control',
        output='screen',
        parameters=[{
            'kp_cte': ParameterValue(arg('kp_cte'), value_type=float),
            'kp_heading': ParameterValue(arg('kp_heading'), value_type=float),
            'kff': ParameterValue(arg('kff'), value_type=float),
            'max_speed': ParameterValue(arg('max_speed'), value_type=float),
            'min_speed': 0.08, 'kv_curve': 0.85, 'max_angular': 1.0,
            'steer_bias': ParameterValue(arg('steer_bias'), value_type=float),
            'enabled': True, 'use_sim_time': True}])

    metrics = Node(
        package='apex_gazebo', executable='lane_metrics.py', name='lane_metrics',
        output='screen',
        parameters=[{'track_json': os.path.join(gz_share, 'config', 'track.json'),
                     'direction': arg('direction'), 'lane': arg('lane'),
                     'laps': ParameterValue(arg('laps'), value_type=int),
                     'output_dir': arg('output_dir'), 'label': arg('label'),
                     'use_sim_time': True}])

    return LaunchDescription(args + [
        sim,
        # se arranca percepción y control cuando la cámara ya publica
        TimerAction(period=6.0, actions=[lane_node, metrics]),
        TimerAction(period=8.0, actions=[master]),
        RegisterEventHandler(OnProcessExit(target_action=metrics,
                                           on_exit=[EmitEvent(event=Shutdown(reason='metrics done'))])),
    ])
