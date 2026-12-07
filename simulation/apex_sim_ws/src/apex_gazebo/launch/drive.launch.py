"""
drive.launch.py — Navegación en pista sin obstáculos con cualquier controlador, sobre la
misma planta (Gazebo + modelo de actuadores) y con las mismas métricas.

  ros2 launch apex_gazebo drive.launch.py controller:=master|pp|bc|ppo [traj_source:=cnn|gt]
       [direction:=ccw|cw] [lane:=right] [v_max:=0.25] [laps:=1] [output_dir:=...] [gui:=false]

  master : detector clásico + navigation_control/master (el controlador actual del robot)
  pp/bc/ppo : neural_pilot.py (CNN de trayectoria + Pure Pursuit / imitación / PPO)

Todos publican en /cmd_vel_ctrl; actuator_model.py agrega el retardo y la dinámica del
servo y del motor y publica /cmd_vel hacia Gazebo. lane_metrics mide sobre el comando
del controlador.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess,
                            IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler,
                            TimerAction)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

NEURAL = os.path.normpath(os.path.join(os.path.dirname(os.path.realpath(__file__)),
                                       '..', '..', '..', '..', 'neural'))
VENV_PY = os.path.expanduser('~/.venvs/apex-nn/bin/python')


def setup(context):
    gz_share = get_package_share_directory('apex_gazebo')
    a = {k: LaunchConfiguration(k).perform(context) for k in (
        'controller', 'traj_source', 'direction', 'lane', 'start_s', 'v_max', 'laps',
        'output_dir', 'label', 'gui', 'actuator', 'cnn_weights', 'policy_dir', 'python',
        'latency', 'delta_bias', 'stop_on_exit', 'chase_cam')}
    ctrl = a['controller']
    use_act = a['actuator'].lower() == 'true'
    cmd_topic = '/cmd_vel_ctrl' if use_act else '/cmd_vel'
    label = a['label'] or f"{ctrl}_{a['traj_source'] if ctrl != 'master' else 'clasico'}_{a['direction']}_v{a['v_max']}"
    acts = [IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(gz_share, 'launch', 'sim.launch.py')),
        launch_arguments={'gui': a['gui'], 'direction': a['direction'], 'lane': a['lane'],
                          'start_s': a['start_s'], 'chase_cam': a['chase_cam']}.items())]
    ros = ['--ros-args', '-p', 'use_sim_time:=true']
    if use_act:
        acts.append(ExecuteProcess(cmd=[a['python'], os.path.join(NEURAL, 'nodes', 'actuator_model.py')] + ros +
                                   ['-p', f"latency:={a['latency']}", '-p', f"delta_bias:={a['delta_bias']}"],
                                   output='screen'))
    if ctrl == 'master':
        ctrl_nodes = [
            Node(package='lane_detection', executable='image_subscriber', name='line_detection', output='log',
                 parameters=[{'processing_enabled': True, 'headless': True, 'center_offset_px': 0,
                              'enable_web_view': False, 'use_sim_time': True}]),
            Node(package='navigation_control', executable='master', name='master_control', output='log',
                 remappings=[('/cmd_vel', cmd_topic)],
                 parameters=[{'kp_cte': 1.7, 'kp_heading': 0.35, 'kff': 0.0,
                              'max_speed': float(a['v_max']), 'min_speed': 0.08, 'kv_curve': 0.85,
                              'max_angular': 1.0, 'steer_bias': 0.0, 'enabled': True,
                              'use_sim_time': True}])]
    else:
        pol = os.path.join(a['policy_dir'], 'bc.pt' if ctrl == 'bc' else 'ppo.pt')
        ctrl_nodes = [ExecuteProcess(cmd=[a['python'], os.path.join(NEURAL, 'nodes', 'neural_pilot.py')] + ros + [
            '-p', f'controller:={ctrl}', '-p', f"traj_source:={a['traj_source']}",
            '-p', f"cnn_weights:={a['cnn_weights']}", '-p', f'policy_weights:={pol}',
            '-p', f"v_max:={float(a['v_max'])}", '-p', f"direction:={a['direction']}",
            '-p', f"lane:={a['lane']}", '-p', f'out_topic:={cmd_topic}'], output='screen')]
    metrics = Node(
        package='apex_gazebo', executable='lane_metrics.py', name='lane_metrics', output='screen',
        remappings=[('/cmd_vel', cmd_topic)],
        parameters=[{'track_json': os.path.join(gz_share, 'config', 'track.json'),
                     'direction': a['direction'], 'lane': a['lane'], 'laps': int(a['laps']),
                     'output_dir': a['output_dir'], 'label': label, 'use_sim_time': True,
                     'stop_on_total_exit': a['stop_on_exit'].lower() == 'true'}])
    return acts + [
        TimerAction(period=6.0, actions=[metrics] + ctrl_nodes),
        RegisterEventHandler(OnProcessExit(target_action=metrics,
                                           on_exit=[EmitEvent(event=Shutdown(reason='metrics done'))])),
    ]


def generate_launch_description():
    nn_runs = os.path.join(NEURAL, 'runs')
    return LaunchDescription([
        DeclareLaunchArgument('controller', default_value='ppo'),
        DeclareLaunchArgument('traj_source', default_value='cnn'),
        DeclareLaunchArgument('direction', default_value='ccw'),
        DeclareLaunchArgument('lane', default_value='right'),
        DeclareLaunchArgument('start_s', default_value='33.5'),
        DeclareLaunchArgument('v_max', default_value='0.25'),
        DeclareLaunchArgument('laps', default_value='1'),
        DeclareLaunchArgument('stop_on_exit', default_value='false',
                              description='terminar la corrida en la primera salida total del carril'),
        DeclareLaunchArgument('output_dir', default_value='/tmp/apex_drive'),
        DeclareLaunchArgument('label', default_value=''),
        DeclareLaunchArgument('gui', default_value='false'),
        DeclareLaunchArgument('chase_cam', default_value='false'),
        DeclareLaunchArgument('actuator', default_value='true'),
        DeclareLaunchArgument('latency', default_value='0.08'),
        DeclareLaunchArgument('delta_bias', default_value='0.02'),
        DeclareLaunchArgument('cnn_weights', default_value=os.path.join(nn_runs, 'traj_finetune', 'best.pt')),
        DeclareLaunchArgument('policy_dir', default_value=os.path.join(nn_runs, 'rl')),
        DeclareLaunchArgument('python', default_value=VENV_PY if os.path.exists(VENV_PY) else '/usr/bin/python3'),
        OpaqueFunction(function=setup),
    ])
