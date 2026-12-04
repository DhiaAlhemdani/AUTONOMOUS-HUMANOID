"""Offline EKF comparison; run alone in a fresh ROS domain with no simulator."""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, RegisterEventHandler, EmitEvent
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _nodes(context):
    path = LaunchConfiguration('recording_path').perform(context)
    report = LaunchConfiguration('report_path').perform(context)
    debug_directory = LaunchConfiguration('debug_directory').perform(context)
    if not path or not report or os.path.abspath(path) == os.path.abspath(report):
        raise ValueError('Provide different recording_path and report_path')
    if debug_directory:
        # The debug writer truncates files: only create a new private directory.
        os.mkdir(debug_directory, mode=0o700)
    nodes = []
    for mode in ('baseline', 'no_imu', 'no_attitude', 'delayed'):
        prefix = f'/g1/replay/{mode}'
        params = {'use_sim_time': True, 'frequency': 50.0, 'sensor_timeout': 0.3,
                  'two_d_mode': False, 'publish_tf': False,
                  'map_frame': 'map', 'odom_frame': 'odom', 'world_frame': 'odom',
                  'base_link_frame': 'g1_tracking_link', 'odom0': prefix + '/icp',
                  'odom0_config': [True, True, True, True, True, True,
                                   False, False, False, False, False, False,
                                   False, False, False]}
        if debug_directory:
            params.update({'debug': True, 'debug_out_file': os.path.join(debug_directory, mode + '.log')})
        if mode != 'no_imu':
            params.update({'imu0': prefix + '/imu',
                           'imu0_config': [False, False, False, mode == 'baseline', mode == 'baseline', False,
                                           False, False, False, True, True, True, True, True, True],
                           'imu0_remove_gravitational_acceleration': True})
        if mode == 'delayed':
            params.update({'imu1': prefix + '/attitude',
                           'imu1_config': [False, False, False, True, True, False,
                                           False, False, False, False, False, False,
                                           False, False, False]})
        nodes.append(Node(package='robot_localization', executable='ekf_node', name='g1_replay_' + mode,
                          output='screen', parameters=[params],
                          remappings=[('odometry/filtered', prefix + '/odometry')]))
    player = ExecuteProcess(cmd=['ros2', 'run', 'g1_sim', 'g1_replay_fusion', '--input', path,
                                 '--output', report, '--speed', '0.25'],
                            name='g1_fusion_replay', output='screen')
    return [player, *nodes, RegisterEventHandler(OnProcessExit(target_action=player,
                    on_exit=[EmitEvent(event=Shutdown(reason='Fusion replay finished'))])),
            *[RegisterEventHandler(OnProcessExit(target_action=node,
                    on_exit=[EmitEvent(event=Shutdown(reason='Replay EKF exited'))])) for node in nodes]]


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument('recording_path', default_value=''),
                              DeclareLaunchArgument('report_path', default_value=''),
                              DeclareLaunchArgument('debug_directory', default_value='',
                                  description='New directory for large robot_localization debug logs'),
                              OpaqueFunction(function=_nodes)])
