"""
collect.launch.py — Recorrido de recolección de datos (CNN de trayectoria y NARX).

  ros2 launch apex_gazebo collect.launch.py out_dir:=/ruta mode:=expert|excite \\
       direction:=ccw lane:=right start_s:=10 seed:=1 duration:=600 [actuator:=true]

Gazebo (sin GUI) + modelo de actuadores + gt_driver (conductor con la pose real) +
recorder. Al cumplirse `duration` (tiempo simulado) termina todo.
Los nodos viven en simulation/neural/nodes y se ejecutan con el Python del entorno
virtual de PyTorch si existe (python:=...).
"""
import json
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess,
                            IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

NEURAL = os.path.normpath(os.path.join(os.path.dirname(os.path.realpath(__file__)),
                                       '..', '..', '..', '..', 'neural'))
VENV_PY = os.path.expanduser('~/.venvs/apex-nn/bin/python')


def node_cmd(py, script, params):
    cmd = [py, os.path.join(NEURAL, 'nodes', script), '--ros-args', '-p', 'use_sim_time:=true']
    for k, v in params.items():
        cmd += ['-p', f'{k}:={v}']
    return cmd


def setup(context):
    a = {k: LaunchConfiguration(k).perform(context) for k in
         ('out_dir', 'mode', 'direction', 'lane', 'start_s', 'seed', 'duration', 'actuator',
          'python', 'v_min', 'v_max', 'save_images', 'latency', 'delta_bias')}
    os.makedirs(a['out_dir'], exist_ok=True)
    with open(os.path.join(a['out_dir'], 'meta.json'), 'w') as f:
        json.dump(a, f, indent=2)
    py = a['python']
    use_act = a['actuator'].lower() == 'true'
    drv = ExecuteProcess(cmd=node_cmd(py, 'gt_driver.py', {
        'mode': a['mode'], 'direction': a['direction'], 'lane': a['lane'], 'seed': a['seed'],
        'duration': a['duration'], 'v_min': a['v_min'], 'v_max': a['v_max'],
        'out_topic': '/cmd_vel_ctrl' if use_act else '/cmd_vel'}), output='screen')
    acts = []
    if use_act:
        acts.append(ExecuteProcess(cmd=node_cmd(py, 'actuator_model.py', {
            'latency': a['latency'], 'delta_bias': a['delta_bias']}), output='screen'))
    rec = ExecuteProcess(cmd=node_cmd(py, 'recorder.py', {
        'out_dir': a['out_dir'], 'save_images': a['save_images']}), output='screen')
    return [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('apex_gazebo'), 'launch', 'sim.launch.py')),
            launch_arguments={'gui': 'false', 'direction': a['direction'], 'lane': a['lane'],
                              'start_s': a['start_s']}.items()),
        *acts, rec, drv,
        RegisterEventHandler(OnProcessExit(target_action=drv, on_exit=[
            EmitEvent(event=Shutdown(reason='recorrido terminado'))])),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('out_dir', default_value='/tmp/apex_rec'),
        DeclareLaunchArgument('mode', default_value='expert'),
        DeclareLaunchArgument('direction', default_value='ccw'),
        DeclareLaunchArgument('lane', default_value='right'),
        DeclareLaunchArgument('start_s', default_value='33.5'),
        DeclareLaunchArgument('seed', default_value='0'),
        DeclareLaunchArgument('duration', default_value='600.0'),
        DeclareLaunchArgument('v_min', default_value='0.15'),
        DeclareLaunchArgument('v_max', default_value='0.45'),
        DeclareLaunchArgument('actuator', default_value='true'),
        DeclareLaunchArgument('latency', default_value='0.08'),
        DeclareLaunchArgument('delta_bias', default_value='0.02'),
        DeclareLaunchArgument('save_images', default_value='true'),
        DeclareLaunchArgument('python', default_value=VENV_PY if os.path.exists(VENV_PY) else '/usr/bin/python3'),
        OpaqueFunction(function=setup),
    ])
