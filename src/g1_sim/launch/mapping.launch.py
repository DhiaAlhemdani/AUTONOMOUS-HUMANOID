"""Mapping with optional experimental geometric RGB-D/LiDAR/IMU fusion."""

import uuid

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, LogInfo, OpaqueFunction, RegisterEventHandler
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
    fusion = LaunchConfiguration('sensor_fusion').perform(context).lower() in ('true', '1')
    if fusion and (motion not in ('physics', 'tethered_test') or not lidar):
        raise ValueError('sensor_fusion requires physics or tethered_test mode and multi_lidar:=true')
    evaluation = LaunchConfiguration('evaluate_fusion').perform(context).lower() in ('true', '1')
    ablation = LaunchConfiguration('fusion_ablation').perform(context).lower() in ('true', '1')
    if ablation and not (fusion and evaluation and motion == 'tethered_test'):
        raise ValueError('fusion_ablation requires sensor_fusion, evaluate_fusion and tethered_test')
    if evaluation and not fusion:
        raise ValueError('evaluate_fusion requires sensor_fusion:=true')
    fixture_profile = LaunchConfiguration('fixture_profile').perform(context)
    noise_profile = LaunchConfiguration('imu_noise_profile').perform(context)
    try:
        noise_seed = int(LaunchConfiguration('imu_noise_seed').perform(context))
    except ValueError as exc:
        raise ValueError('imu_noise_seed must be an integer') from exc
    if not 0 <= noise_seed <= 4294967295:
        raise ValueError('imu_noise_seed must be between 0 and 4294967295')
    if fixture_profile not in ('straight', 'varied') or noise_profile not in ('none', 'moderate'):
        raise ValueError('Unknown fixture or IMU noise profile')
    if (fixture_profile != 'straight' or noise_profile != 'none') and not ablation:
        raise ValueError('Varied fixture and IMU noise profiles require fusion_ablation')
    recording_path = LaunchConfiguration('fusion_recording_path').perform(context)
    if recording_path and not ablation:
        raise ValueError('fusion_recording_path requires fusion_ablation')
    database = LaunchConfiguration('database_path').perform(context)
    if not database:
        if fusion:
            database = f'/data/rtabmap_fusion_{uuid.uuid4().hex}.db'
        elif lidar:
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
                     'enable_multi_lidar': lidar, 'sensor_fusion': fusion, 'fusion_ablation': ablation,
                     'experiment_startup_barrier': ablation, 'experiment_recording': bool(recording_path),
                     'fixture_profile': fixture_profile, 'imu_noise_profile': noise_profile, 'imu_noise_seed': noise_seed,
                     'publish_robot_visuals': ParameterValue(LaunchConfiguration('robot_visuals'), value_type=bool)}])
    mapper_parameters = {'use_sim_time': True, 'frame_id': 'base_link',
                         'odom_frame_id': 'odom', 'map_frame_id': 'map',
                         'database_path': database, 'subscribe_depth': True,
                         'subscribe_rgb': True, 'approx_sync': False}
    if fusion:
        mapper_parameters['frame_id'] = 'g1_tracking_link'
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
    fusion_nodes = []
    if fusion:
        imu_filter = Node(
            package='imu_filter_madgwick', executable='imu_filter_madgwick_node',
            name='g1_imu_filter', output='screen',
            parameters=[{'use_sim_time': True, 'use_mag': False, 'world_frame': 'enu',
                         'publish_tf': False, 'orientation_stddev': 0.1}],
            remappings=[('imu/data_raw', '/g1/imu'), ('imu/data', '/g1/fusion/imu')])
        icp = Node(
            package='rtabmap_odom', executable='icp_odometry', name='g1_geometry_odometry', output='screen',
            parameters=[{'use_sim_time': True, 'frame_id': 'g1_tracking_link',
                         'odom_frame_id': 'odom', 'publish_tf': False,
                         'publish_null_when_lost': False, 'wait_for_transform': 0.2,
                         'Icp/VoxelSize': ParameterValue('0.08', value_type=str),
                         'Icp/MaxCorrespondenceDistance': ParameterValue('0.25', value_type=str)}],
            remappings=[('scan_cloud', '/g1/fusion/geometry'), ('odom', '/g1/fusion/icp_odom')])
        ekf = Node(
            package='robot_localization', executable='ekf_node', name='g1_fusion_ekf', output='screen',
            parameters=[{'use_sim_time': True, 'frequency': 50.0, 'sensor_timeout': 0.3,
                         'two_d_mode': False, 'publish_tf': True,
                         'map_frame': 'map', 'odom_frame': 'odom', 'world_frame': 'odom',
                         'base_link_frame': 'g1_tracking_link',
                         'odom0': '/g1/fusion/icp_odom',
                         'odom0_config': [True, True, True, True, True, True,
                                          False, False, False, False, False, False,
                                          False, False, False],
                         'imu0': '/g1/fusion/imu',
                         'imu0_config': [False, False, False, True, True, False,
                                         False, False, False, True, True, True,
                                         True, True, True],
                         'imu0_remove_gravitational_acceleration': True}],
            remappings=[('odometry/filtered', '/g1/fusion/odometry')])
        fusion_nodes = [imu_filter, icp, ekf]
        if ablation:
            # Independent controls; none publishes TF or feeds the primary EKF/mapper.
            for mode in ('depth_only', 'lidar_only'):
                control = Node(
                    package='rtabmap_odom', executable='icp_odometry', name=f'g1_{mode}_icp', output='screen',
                    parameters=[{'use_sim_time': True, 'frame_id': 'g1_tracking_link',
                                 'odom_frame_id': 'odom', 'publish_tf': False,
                                 'publish_null_when_lost': False, 'wait_for_transform': 0.2,
                                 'Icp/VoxelSize': ParameterValue('0.08', value_type=str),
                                 'Icp/MaxCorrespondenceDistance': ParameterValue('0.25', value_type=str)}],
                    remappings=[('scan_cloud', f'/g1/ablation/{mode}/geometry'),
                                ('odom', f'/g1/ablation/{mode}/odometry')])
                fusion_nodes.append(control)
            attitude_gate = Node(package='g1_sim', executable='g1_attitude_gate',
                                 name='g1_attitude_gate', output='screen',
                                 parameters=[{'use_sim_time': True, 'delay_seconds': 1.0}])
            fusion_nodes.append(attitude_gate)
            # imu0 provides gyro and acceleration continuously (including filtered
            # orientation for gravity removal); imu1 supplies only gated attitude.
            delayed_ekf = Node(
                package='robot_localization', executable='ekf_node', name='g1_delayed_attitude_ekf', output='screen',
                parameters=[{'use_sim_time': True, 'frequency': 50.0, 'sensor_timeout': 0.3,
                             'two_d_mode': False, 'publish_tf': False,
                             'map_frame': 'map', 'odom_frame': 'odom', 'world_frame': 'odom',
                             'base_link_frame': 'g1_tracking_link', 'odom0': '/g1/fusion/icp_odom',
                             'odom0_config': [True, True, True, True, True, True,
                                              False, False, False, False, False, False,
                                              False, False, False],
                             'imu0': '/g1/fusion/imu',
                             'imu0_config': [False, False, False, False, False, False,
                                             False, False, False, True, True, True,
                                             True, True, True],
                             'imu0_remove_gravitational_acceleration': True,
                             'imu1': '/g1/ablation/delayed_attitude/imu',
                             'imu1_config': [False, False, False, True, True, False,
                                             False, False, False, False, False, False,
                                             False, False, False]}],
                remappings=[('odometry/filtered', '/g1/ablation/delayed_attitude/odometry')])
            fusion_nodes.append(delayed_ekf)
            for mode in ('no_imu', 'no_imu_attitude'):
                params = {'use_sim_time': True, 'frequency': 50.0, 'sensor_timeout': 0.3,
                          'two_d_mode': False, 'publish_tf': False,
                          'map_frame': 'map', 'odom_frame': 'odom', 'world_frame': 'odom',
                          'base_link_frame': 'g1_tracking_link', 'odom0': '/g1/fusion/icp_odom',
                          'odom0_config': [True, True, True, True, True, True,
                                           False, False, False, False, False, False,
                                           False, False, False]}
                if mode == 'no_imu_attitude':
                    # Attitude updates disabled; acceleration gravity removal still uses IMU orientation.
                    params.update({'imu0': '/g1/fusion/imu',
                                   'imu0_config': [False, False, False, False, False, False,
                                                   False, False, False, True, True, True,
                                                   True, True, True],
                                   'imu0_remove_gravitational_acceleration': True})
                fusion_nodes.append(Node(package='robot_localization', executable='ekf_node',
                    name=f'g1_{mode}_ekf', output='screen', parameters=[params],
                    remappings=[('odometry/filtered', f'/g1/ablation/{mode}/odometry')]))
    eval_command = ['ros2', 'run', 'g1_sim', 'g1_evaluate_fusion']
    if ablation:
        eval_command += ['--ablation', '--require-startup-ready', '--timeout', '600']
    recorder = ([ExecuteProcess(cmd=['ros2', 'run', 'g1_sim', 'g1_record_fusion', '--output', recording_path],
                                name='g1_fusion_recorder', output='screen')] if recording_path else [])
    evaluator = ([ExecuteProcess(cmd=eval_command,
                                 name='g1_fusion_evaluation', output='screen')] if evaluation else [])
    return [
        LogInfo(msg=f'RTAB-Map database: {database}; multi-LiDAR: {lidar}; sensor fusion: {fusion}'),
        *evaluator,
        *recorder,
        simulator,
        *fusion_nodes,
        mapper,
        map_viewer,
        *[RegisterEventHandler(OnProcessExit(
            target_action=node,
            on_exit=[EmitEvent(event=Shutdown(reason='Fusion component exited'))])) for node in fusion_nodes],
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
        DeclareLaunchArgument('fixture_profile', default_value='straight', choices=['straight', 'varied'],
                              description='Scripted tether fixture trajectory'),
        DeclareLaunchArgument('imu_noise_profile', default_value='none', choices=['none', 'moderate'],
                              description='Add seeded measurement noise to IMU'),
        DeclareLaunchArgument('imu_noise_seed', default_value='17', description='IMU noise PRNG seed'),
        DeclareLaunchArgument('fusion_recording_path', default_value='',
                              description='New SQLite path for filtered IMU/ICP replay recording (ablation only)'),
        DeclareLaunchArgument('fusion_ablation', default_value='false', choices=['true', 'false'],
                              description='Run parallel sensor and IMU controls during tethered evaluation'),
        DeclareLaunchArgument('evaluate_fusion', default_value='false', choices=['true', 'false'],
                              description='Record a time-aligned fusion comparison at startup'),
        DeclareLaunchArgument('sensor_fusion', default_value='false', choices=['true', 'false'],
                              description='Experimental depth/LiDAR ICP plus IMU EKF (physics only)'),
        DeclareLaunchArgument('multi_lidar', default_value='false', choices=['true', 'false'],
                              description='Enable two simulated 3D LiDARs and RGB-D/scan mapping'),
        DeclareLaunchArgument('motion_mode', default_value='physics',
                              choices=['physics', 'kinematic_sweep', 'tethered_test'],
                              description='Physics, kinematic sweep, or externally tethered physical test'),
        DeclareLaunchArgument('database_path', default_value='',
                              description='RTAB-Map DB; blank selects a mode-specific path in /data'),
        OpaqueFunction(function=_start_nodes),
    ])
