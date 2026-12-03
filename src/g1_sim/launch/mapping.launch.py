"""RTAB-Map mapping with opt-in RGB-D visual odometry (not VIO)."""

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
    source = LaunchConfiguration('odometry_source').perform(context)
    if source == 'visual' and motion != 'kinematic_sweep':
        raise ValueError('Visual odometry is currently supported only for kinematic_sweep')
    database = LaunchConfiguration('database_path').perform(context)
    if not database:
        if motion == 'kinematic_sweep':
            # A fresh database makes graph growth measurable and protects earlier maps.
            database = f'/data/rtabmap_{"vo_sweep" if source == "visual" else "sweep"}_{uuid.uuid4().hex}.db'
        else:
            database = '/data/rtabmap.db'
    simulator = Node(
        package='g1_sim', executable='g1_sim', name='g1_sim', output='screen',
        parameters=[{'viewer': ParameterValue(LaunchConfiguration('viewer'), value_type=bool),
                     'enable_sensors': True, 'motion_mode': motion, 'odometry_source': source, 'use_sim_time': False,
                     'vo_textures': ParameterValue(LaunchConfiguration('vo_textures'), value_type=bool),
                     'publish_robot_visuals': ParameterValue(LaunchConfiguration('robot_visuals'), value_type=bool)}])
    mapper_parameters = {'use_sim_time': True, 'frame_id': 'base_link',
                         'odom_frame_id': 'odom', 'map_frame_id': 'map',
                         'database_path': database, 'subscribe_depth': True,
                         'subscribe_rgb': True, 'approx_sync': False}
    if source == 'visual':
        # Synchronize the estimated odometry topic with the exact RGB-D stamp;
        # looking up TF immediately would race a slower visual odometry process.
        mapper_parameters['odom_frame_id'] = ParameterValue('', value_type=str)
        mapper_parameters['sync_queue_size'] = 50
    if motion == 'kinematic_sweep':
        # Retain 3D occupancy points for cloud_map during sweep mapping.
        mapper_parameters['Grid/3D'] = ParameterValue('true', value_type=str)
    mapper_remappings = [('rgb/image', '/g1/camera/rgb/image_raw'),
                         ('depth/image', '/g1/camera/depth/image_raw'),
                         ('rgb/camera_info', '/g1/camera/camera_info')]
    if source == 'visual':
        mapper_remappings.append(('odom', '/g1/visual_odom'))
    mapper = Node(
        package='rtabmap_slam', executable='rtabmap', namespace='rtabmap',
        name='rtabmap', output='screen', parameters=[mapper_parameters],
        remappings=mapper_remappings)
    extra_nodes = []
    if source == 'visual':
        odometry = Node(
            package='rtabmap_odom', executable='rgbd_odometry', name='rgbd_odometry', output='screen',
            parameters=[{'use_sim_time': True, 'frame_id': 'base_link', 'odom_frame_id': 'odom',
                         'publish_tf': True, 'publish_null_when_lost': True,
                         'guess_frame_id': '', 'ground_truth_frame_id': '',
                         'approx_sync': False, 'subscribe_rgbd': False,
                         'wait_imu_to_init': False}],
            remappings=[('rgb/image', '/g1/camera/rgb/image_raw'),
                        ('depth/image', '/g1/camera/depth/image_raw'),
                        ('rgb/camera_info', '/g1/camera/camera_info'),
                        ('odom', '/g1/visual_odom')])
        comparison = Node(package='g1_sim', executable='g1_compare_odometry',
                          name='g1_odometry_comparison', output='screen')
        extra_nodes = [odometry, comparison, RegisterEventHandler(OnProcessExit(
            target_action=odometry,
            on_exit=[EmitEvent(event=Shutdown(reason='Visual odometry exited'))]))]
    map_viewer = Node(
        package='rviz2', executable='rviz2', name='g1_map_viewer', output='screen',
        arguments=['-d', PathJoinSubstitution([FindPackageShare('g1_sim'), 'rviz', 'mapping.rviz'])],
        parameters=[{'use_sim_time': True}],
        additional_env={'QT_QPA_PLATFORM': 'xcb', 'QT_X11_NO_MITSHM': '1', 'EGL_PLATFORM': 'x11'},
        condition=IfCondition(LaunchConfiguration('map_viewer')))
    return [
        LogInfo(msg=f'RTAB-Map database: {database}; odometry source: {source}'),
        simulator,
        mapper,
        map_viewer,
        *extra_nodes,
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
        DeclareLaunchArgument('vo_textures', default_value='true',
                              description='Use color-preserving feature textures in visual odometry mode'),
        DeclareLaunchArgument('odometry_source', default_value='ground_truth',
                              choices=['ground_truth', 'visual'],
                              description='Ground-truth odom or RGB-D visual odom (not VIO)'),
        DeclareLaunchArgument('motion_mode', default_value='physics',
                              choices=['physics', 'kinematic_sweep'],
                              description='Use a nonphysical scripted sweep for mapping tests'),
        DeclareLaunchArgument('database_path', default_value='',
                              description='RTAB-Map DB; blank selects a mode-specific path in /data'),
        OpaqueFunction(function=_start_nodes),
    ])
