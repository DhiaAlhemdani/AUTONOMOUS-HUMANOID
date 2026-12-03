"""RTAB-Map starter with simulation ground-truth odometry (not VIO)."""

import uuid

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, LogInfo, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.conditions import IfCondition
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def _start_nodes(context):
    motion = LaunchConfiguration('motion_mode').perform(context)
    lidar = LaunchConfiguration('multi_lidar').perform(context).lower() in ('true', '1')
    database = LaunchConfiguration('database_path').perform(context)
    if not database:
        if lidar:
            database = f'/data/rtabmap_lidar_{uuid.uuid4().hex}.db'
        elif motion == 'kinematic_sweep':
            # A fresh database makes graph growth measurable and protects earlier maps.
            database = f'/data/rtabmap_sweep_{uuid.uuid4().hex}.db'
        else:
            database = '/data/rtabmap.db'
    simulator = Node(
        package='g1_sim', executable='g1_sim', name='g1_sim', output='screen',
        parameters=[{'viewer': ParameterValue(LaunchConfiguration('viewer'), value_type=bool),
                     'enable_sensors': True, 'motion_mode': motion, 'use_sim_time': False,
                     'enable_multi_lidar': lidar,
                     'publish_robot_visuals': ParameterValue(LaunchConfiguration('robot_visuals'), value_type=bool)}])
    mapper_parameters = {'use_sim_time': True, 'frame_id': 'base_link',
                         'odom_frame_id': 'odom', 'map_frame_id': 'map',
                         'database_path': database, 'subscribe_depth': True,
                         'subscribe_rgb': True, 'approx_sync': False}
    if lidar:
        # RTAB-Map receives synchronized RGB-D and combined 3D LiDAR hits.
        mapper_parameters['subscribe_scan_cloud'] = True
        mapper_parameters['Grid/Sensor'] = ParameterValue('2', value_type=str)
        # A merged cloud has no per-point origins: never ray-clear from base_link.
        mapper_parameters['Grid/RayTracing'] = ParameterValue('false', value_type=str)
    if motion == 'kinematic_sweep' or lidar:
        # Retain 3D occupancy points for cloud_map.
        mapper_parameters['Grid/3D'] = ParameterValue('true', value_type=str)
    remappings = [('rgb/image', '/g1/camera/rgb/image_raw'),
                  ('depth/image', '/g1/camera/depth/image_raw'),
                  ('rgb/camera_info', '/g1/camera/camera_info')]
    if lidar:
        remappings.append(('scan_cloud', '/g1/lidar/combined'))
    mapper = Node(
        package='rtabmap_slam', executable='rtabmap', namespace='rtabmap',
        name='rtabmap', output='screen', parameters=[mapper_parameters],
        remappings=remappings)
    map_viewer = Node(
        package='rviz2', executable='rviz2', name='g1_map_viewer', output='screen',
        arguments=['-d', PathJoinSubstitution([FindPackageShare('g1_sim'), 'rviz', 'mapping.rviz'])],
        parameters=[{'use_sim_time': True}],
        additional_env={'QT_QPA_PLATFORM': 'xcb', 'QT_X11_NO_MITSHM': '1', 'EGL_PLATFORM': 'x11'},
        condition=IfCondition(LaunchConfiguration('map_viewer')))
    return [
        LogInfo(msg=f'RTAB-Map database: {database}; multi-LiDAR: {lidar}'),
        simulator,
        mapper,
        map_viewer,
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
        DeclareLaunchArgument('map_viewer', default_value='false', description='Show RViz map viewer'),
        DeclareLaunchArgument('robot_visuals', default_value=LaunchConfiguration('map_viewer'),
                              description='Publish G1 visual markers (defaults to map_viewer)'),
        DeclareLaunchArgument('multi_lidar', default_value='false', choices=['true', 'false'],
                              description='Enable two simulated 3D LiDARs and RGB-D/scan mapping'),
        DeclareLaunchArgument('motion_mode', default_value='physics',
                              choices=['physics', 'kinematic_sweep'],
                              description='Use a nonphysical scripted sweep for mapping tests'),
        DeclareLaunchArgument('database_path', default_value='',
                              description='RTAB-Map DB; blank selects a mode-specific path in /data'),
        OpaqueFunction(function=_start_nodes),
    ])
