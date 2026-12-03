"""RTAB-Map starter with simulation ground-truth odometry (not VIO)."""

import uuid

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, LogInfo, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _start_nodes(context):
    motion = LaunchConfiguration('motion_mode').perform(context)
    database = LaunchConfiguration('database_path').perform(context)
    if not database:
        if motion == 'kinematic_sweep':
            # A fresh database makes graph growth measurable and protects earlier maps.
            database = f'/data/rtabmap_sweep_{uuid.uuid4().hex}.db'
        else:
            database = '/data/rtabmap.db'
    simulator = Node(
        package='g1_sim', executable='g1_sim', name='g1_sim', output='screen',
        parameters=[{'viewer': ParameterValue(LaunchConfiguration('viewer'), value_type=bool),
                     'enable_sensors': True, 'motion_mode': motion, 'use_sim_time': False}])
    mapper = Node(
        package='rtabmap_slam', executable='rtabmap', namespace='rtabmap',
        name='rtabmap', output='screen',
        parameters=[{'use_sim_time': True, 'frame_id': 'base_link',
                     'odom_frame_id': 'odom', 'map_frame_id': 'map',
                     'database_path': database,
                     'subscribe_depth': True, 'subscribe_rgb': True, 'approx_sync': False}],
        remappings=[('rgb/image', '/g1/camera/rgb/image_raw'),
                    ('depth/image', '/g1/camera/depth/image_raw'),
                    ('rgb/camera_info', '/g1/camera/camera_info')])
    return [
        LogInfo(msg=f'RTAB-Map database: {database}'),
        simulator,
        mapper,
        RegisterEventHandler(OnProcessExit(
            target_action=simulator,
            on_exit=[EmitEvent(event=Shutdown(reason='G1 simulator exited'))])),
        RegisterEventHandler(OnProcessExit(
            target_action=mapper,
            on_exit=[EmitEvent(event=Shutdown(reason='RTAB-Map exited'))])),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('viewer', default_value='false', description='Show MuJoCo viewer'),
        DeclareLaunchArgument('motion_mode', default_value='physics',
                              choices=['physics', 'kinematic_sweep'],
                              description='Use a nonphysical scripted sweep for mapping tests'),
        DeclareLaunchArgument('database_path', default_value='',
                              description='RTAB-Map DB; blank selects a mode-specific path in /data'),
        OpaqueFunction(function=_start_nodes),
    ])
