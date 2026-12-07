"""
sim.launch.py — Gazebo Harmonic + APEX en la pista TMR 2026.

  ros2 launch apex_gazebo sim.launch.py [gui:=true] [direction:=ccw|cw]
        [lane:=right|left] [start_s:=33.5] [rviz:=false]

direction: ccw = sentido "D" de config/track.json (giro neto +720°), cw = inverso.
lane: carril respecto al sentido de avance (right = carril derecho).
start_s: posición inicial del eje trasero sobre la línea central (m).
"""
import json
import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument,
                            EmitEvent, ExecuteProcess, OpaqueFunction)
from launch.conditions import IfCondition
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import xacro


def spawn_pose(track_json, start_s, direction, lane):
    with open(track_json) as f:
        tr = json.load(f)
    cl = tr['centerline']
    s = start_s % tr['length_m']
    i = min(range(len(cl['s'])), key=lambda k: abs(cl['s'][k] - s))
    dirn = 1 if direction == 'ccw' else -1
    d = (-1 if lane == 'right' else 1) * dirn * tr['lane_width_m'] / 2
    yaw = cl['yaw'][i]
    x = cl['x'][i] - d * math.sin(yaw)
    y = cl['y'][i] + d * math.cos(yaw)
    if dirn < 0:
        yaw += math.pi
    return x, y, math.atan2(math.sin(yaw), math.cos(yaw))


def launch_setup(context):
    gz_share = get_package_share_directory('apex_gazebo')
    desc_share = get_package_share_directory('apex_description')
    gui = LaunchConfiguration('gui').perform(context).lower() == 'true'
    direction = LaunchConfiguration('direction').perform(context)
    lane = LaunchConfiguration('lane').perform(context)
    start_s = float(LaunchConfiguration('start_s').perform(context))
    world = os.path.join(gz_share, 'worlds', 'tmr2026.sdf')

    x, y, yaw = spawn_pose(os.path.join(gz_share, 'config', 'track.json'),
                           start_s, direction, lane)
    robot_description = xacro.process_file(
        os.path.join(desc_share, 'urdf', 'apex.urdf.xacro'), mappings={'sim': 'true', 'chase_cam': LaunchConfiguration('chase_cam').perform(context)}).toxml()

    gz_args = ['-r', '-v', '2', world] if gui else ['-r', '-s', '-v', '2', '--headless-rendering', world]
    return [
        # 'gz sim' directo (sin el /bin/sh de gz_sim.launch.py): así Ctrl-C / el fin
        # de un lote cierran el servidor y no quedan procesos de Gazebo huérfanos.
        ExecuteProcess(cmd=['gz', 'sim'] + gz_args, output='screen',
                       sigterm_timeout='5', on_exit=[EmitEvent(event=Shutdown(reason='gazebo exited'))]),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': robot_description, 'use_sim_time': True}],
             output='log'),
        Node(package='ros_gz_sim', executable='create', output='screen',
             arguments=['-world', 'tmr2026', '-name', 'apex', '-topic', 'robot_description',
                        '-x', f'{x:.4f}', '-y', f'{y:.4f}', '-z', '0.005', '-Y', f'{yaw:.4f}']),
        Node(package='ros_gz_bridge', executable='parameter_bridge', output='log',
             parameters=[{'config_file': os.path.join(gz_share, 'config', 'bridge.yaml'),
                          'use_sim_time': True}]),
    ]


def generate_launch_description():
    gz_share = get_package_share_directory('apex_gazebo')
    desc_share = get_package_share_directory('apex_description')
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('direction', default_value='ccw'),
        DeclareLaunchArgument('lane', default_value='right'),
        DeclareLaunchArgument('start_s', default_value='33.5'),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('chase_cam', default_value='false',
                              description='cámara de seguimiento /chase/image (solo para videos)'),
        # modelos propios (model://) y mallas del URDF (package://apex_description/...)
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', os.path.join(gz_share, 'models')),
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', os.path.dirname(desc_share)),
        OpaqueFunction(function=launch_setup),
        Node(package='rviz2', executable='rviz2', condition=IfCondition(LaunchConfiguration('rviz')),
             arguments=['-d', os.path.join(desc_share, 'rviz', 'apex.rviz')],
             parameters=[{'use_sim_time': True}]),
    ])
