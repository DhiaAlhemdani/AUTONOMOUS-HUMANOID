"""Mapping with optional experimental geometric RGB-D/LiDAR/IMU fusion."""

import os
import uuid
from pathlib import Path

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
    physics_backend = LaunchConfiguration('physics_backend').perform(context)
    if physics_backend not in ('cpu', 'warp_cuda') or (physics_backend == 'warp_cuda' and motion != 'physics'):
        raise ValueError('GPU physics requires physics motion mode')
    locomotion = LaunchConfiguration('locomotion').perform(context).lower() in ('true', '1')
    if locomotion and motion != 'physics':
        raise ValueError('Locomotion requires untethered physics mode')
    lidar = LaunchConfiguration('multi_lidar').perform(context).lower() in ('true', '1')
    fusion = LaunchConfiguration('sensor_fusion').perform(context).lower() in ('true', '1')
    fusion_odometry = LaunchConfiguration('fusion_odometry').perform(context)
    rgbd_mode = LaunchConfiguration('rgbd').perform(context)
    if rgbd_mode not in ('auto', 'true', 'false'):
        raise ValueError('Unknown RGB-D mode')
    rgbd_enabled = fusion_odometry != 'kiss' if rgbd_mode == 'auto' else rgbd_mode == 'true'
    if not rgbd_enabled and fusion_odometry != 'kiss':
        raise ValueError('RGB-D can currently be disabled only with KISS-ICP')
    kiss_diagnostics = LaunchConfiguration('kiss_registration_diagnostics').perform(context).lower() in ('true', '1')
    kiss_record = LaunchConfiguration('kiss_record_scans').perform(context).lower() in ('true', '1')
    if kiss_record and fusion_odometry != 'kiss':
        raise ValueError('KISS scan recording requires KISS-ICP')
    slam_mode = LaunchConfiguration('slam_mode').perform(context)
    slam_directory = LaunchConfiguration('slam_directory').perform(context)
    slam_start = LaunchConfiguration('slam_start').perform(context)
    evaluate_slam = LaunchConfiguration('evaluate_slam').perform(context).lower() in ('true', '1')
    if slam_start not in ('origin', 'offset') or (slam_start == 'offset' and slam_mode != 'localization'):
        raise ValueError('Offset start requires SLAM localization mode')
    if evaluate_slam and slam_mode == 'off':
        raise ValueError('SLAM evaluation requires SLAM mode')
    localization_map = LaunchConfiguration('localization_map').perform(context)
    if fusion_odometry not in ('fused', 'icp', 'kiss') or slam_mode not in ('off', 'mapping', 'localization'):
        raise ValueError('Unknown SLAM or odometry mode')
    if fusion_odometry in ('icp', 'kiss') and not fusion:
        raise ValueError('ICP odometry requires sensor_fusion:=true')
    if slam_mode != 'off' and (not fusion or not lidar or not (motion == 'tethered_test' or (motion == 'physics' and locomotion))):
        raise ValueError('SLAM requires sensor_fusion, multi_lidar, and either tethered_test or untethered locomotion')
    if kiss_diagnostics and fusion_odometry != 'kiss':
        raise ValueError('KISS registration diagnostics require KISS-ICP')
    if fusion_odometry == 'kiss' and not (slam_mode == 'mapping' and locomotion and motion == 'physics'):
        raise ValueError('KISS-ICP is currently supported only in walking SLAM mapping')
    if slam_mode != 'off' and locomotion and (slam_mode != 'mapping' or evaluate_slam or slam_start != 'origin' or fusion_odometry not in ('icp', 'kiss')):
        raise ValueError('Walking SLAM currently supports ICP mapping from origin only, without calibration evaluation')
    if fusion and (motion not in ('physics', 'tethered_test') or not lidar):
        raise ValueError('sensor_fusion requires physics or tethered_test mode and multi_lidar:=true')
    evaluation = LaunchConfiguration('evaluate_fusion').perform(context).lower() in ('true', '1')
    ablation = LaunchConfiguration('fusion_ablation').perform(context).lower() in ('true', '1')
    if ablation and not (fusion and evaluation and motion == 'tethered_test' and fusion_odometry == 'fused' and slam_mode == 'off'):
        raise ValueError('fusion_ablation requires sensor_fusion, evaluate_fusion and tethered_test')
    if evaluation and slam_mode != 'off':
        raise ValueError('Fusion evaluation is not supported in SLAM mode')
    if evaluation and (not fusion or fusion_odometry != 'fused'):
        raise ValueError('evaluate_fusion requires fused sensor_fusion')
    fixture_profile = LaunchConfiguration('fixture_profile').perform(context)
    noise_profile = LaunchConfiguration('imu_noise_profile').perform(context)
    try:
        noise_seed = int(LaunchConfiguration('imu_noise_seed').perform(context))
    except ValueError as exc:
        raise ValueError('imu_noise_seed must be an integer') from exc
    if not 0 <= noise_seed <= 4294967295:
        raise ValueError('imu_noise_seed must be between 0 and 4294967295')
    if fixture_profile not in ('straight', 'varied', 'loop') or noise_profile not in ('none', 'moderate'):
        raise ValueError('Unknown fixture or IMU noise profile')
    if fixture_profile != 'straight' and motion != 'tethered_test':
        raise ValueError('Non-straight fixture requires tethered_test')
    if (fixture_profile == 'varied' or noise_profile != 'none') and not ablation:
        raise ValueError('Varied fixture and IMU noise profiles require fusion_ablation')
    if fixture_profile == 'loop' and slam_mode == 'off':
        raise ValueError('Loop fixture requires SLAM mode')
    recording_path = LaunchConfiguration('fusion_recording_path').perform(context)
    if recording_path and not ablation:
        raise ValueError('fusion_recording_path requires fusion_ablation')
    recording_duration = LaunchConfiguration('fusion_recording_duration').perform(context)
    try:
        duration_value = float(recording_duration)
    except ValueError as exc:
        raise ValueError('fusion_recording_duration must be a number') from exc
    if not 1 < duration_value <= 60:
        raise ValueError('fusion_recording_duration must be >1 and <=60 seconds')
    database = LaunchConfiguration('database_path').perform(context)
    calibration = ''
    if evaluate_slam and slam_mode == 'localization':
        from g1_sim.slam_evaluation import validate_calibration
        calibration = str(Path(localization_map).resolve().parent / 'calibration.json')
        validate_calibration(calibration, localization_map)
    if slam_mode != 'off':
        if database:
            raise ValueError('SLAM mode uses slam_directory, not database_path')
        from g1_sim.slam_database import prepare_slam_database
        database = prepare_slam_database(slam_mode, slam_directory, localization_map)
    elif slam_directory or localization_map:
        raise ValueError('SLAM directory and localization map require SLAM mode')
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
                     'enable_sensors': True, 'motion_mode': motion, 'physics_backend': physics_backend, 'locomotion': locomotion, 'use_sim_time': False,
                     'cuda_graph': ParameterValue(LaunchConfiguration('cuda_graph'), value_type=bool),
                     'enable_multi_lidar': lidar, 'sensor_fusion': fusion, 'fusion_ablation': ablation,
                     'enable_rgbd': rgbd_enabled,
                     'fusion_odometry': fusion_odometry, 'slam_landmarks': slam_mode != 'off', 'slam_start': slam_start,
                     'experiment_startup_barrier': ablation, 'experiment_recording': bool(recording_path),
                     'fixture_profile': fixture_profile, 'imu_noise_profile': noise_profile, 'imu_noise_seed': noise_seed,
                     'publish_robot_visuals': ParameterValue(LaunchConfiguration('robot_visuals'), value_type=bool),
                     'viewer_max_fps': ParameterValue(LaunchConfiguration('viewer_max_fps'), value_type=float),
                     'performance_logging': ParameterValue(LaunchConfiguration('performance_logging'), value_type=bool),
                     'physics_profiling': ParameterValue(LaunchConfiguration('physics_profiling'), value_type=bool)}])
    mapper_parameters = {'use_sim_time': True, 'frame_id': 'base_link',
                         'odom_frame_id': 'odom', 'map_frame_id': 'map',
                         'database_path': database, 'subscribe_depth': rgbd_enabled,
                         'subscribe_rgb': rgbd_enabled, 'subscribe_rgbd': False, 'subscribe_stereo': False,
                         'approx_sync': False}
    if fusion:
        mapper_parameters['frame_id'] = 'g1_tracking_link'
    if lidar:
        # LiDAR is always included; the KISS auto mode disables RGB-D entirely.
        mapper_parameters['subscribe_scan_cloud'] = True
        # RTAB-Map: 0 = scan, 2 = scan + depth. Scan-only must select 0.
        mapper_parameters['Grid/Sensor'] = ParameterValue('2' if rgbd_enabled else '0', value_type=str)
        if not rgbd_enabled:
            # Precompute and retain scan-derived local grids for map assembly.
            mapper_parameters['RGBD/CreateOccupancyGrid'] = ParameterValue('true', value_type=str)
        # A merged cloud has no per-point origins: never ray-clear from base_link.
        mapper_parameters['Grid/RayTracing'] = ParameterValue('false', value_type=str)
    if slam_mode != 'off':
        # Explicit graph SLAM/localization configuration; truth never enters RTAB-Map.
        mapper_parameters.update({'publish_tf': True, 'latch': True, 'pub_loc_pose_only_when_localizing': False,
            'Mem/IncrementalMemory': ParameterValue('true' if slam_mode == 'mapping' else 'false', value_type=str),
            'Mem/InitWMWithAllNodes': ParameterValue('true' if slam_mode == 'localization' else 'false', value_type=str),
            'RGBD/ProximityBySpace': ParameterValue('true', value_type=str),
            # Preserve the oldest graph referential when possible; evaluation
            # still explicitly states its fixed-frame assumption.
            'RGBD/OptimizeFromGraphEnd': ParameterValue('false', value_type=str),
            'Rtabmap/TimeThr': ParameterValue('0', value_type=str),
            'Rtabmap/MemoryThr': ParameterValue('0', value_type=str),
            'Reg/Strategy': ParameterValue('1', value_type=str),
            'Icp/VoxelSize': ParameterValue('0.08', value_type=str),
            'Icp/MaxCorrespondenceDistance': ParameterValue('0.25', value_type=str)})
    if motion == 'kinematic_sweep' or lidar:
        # Retain 3D occupancy points for cloud_map.
        mapper_parameters['Grid/3D'] = ParameterValue('true', value_type=str)
    remappings = ([('rgb/image', '/g1/camera/rgb/image_raw'),
                   ('depth/image', '/g1/camera/depth/image_raw'),
                   ('rgb/camera_info', '/g1/camera/camera_info')] if rgbd_enabled else [])
    if lidar:
        # In scan-only KISS mode use the exact KISS input, already in tracking frame.
        scan_topic = '/g1/lidar/combined' if rgbd_enabled else '/g1/fusion/lidar_geometry'
        remappings.append(('scan_cloud', scan_topic))
    mapper = Node(
        package='rtabmap_slam', executable='rtabmap', namespace='rtabmap',
        name='rtabmap', output='screen', parameters=[mapper_parameters],
        remappings=remappings)
    # Select software GL only for this RViz child, never for the simulator or CUDA.
    rviz_env = {'QT_QPA_PLATFORM': 'xcb', 'QT_X11_NO_MITSHM': '1', 'EGL_PLATFORM': 'x11'}
    if LaunchConfiguration('rviz_software').perform(context).lower() in ('true', '1'):
        rviz_env.update({'LIBGL_ALWAYS_SOFTWARE': '1', '__GLX_VENDOR_LIBRARY_NAME': 'mesa'})
    map_viewer = Node(
        package='rviz2', executable='rviz2', name='g1_map_viewer', output='screen',
        arguments=['-d', PathJoinSubstitution([FindPackageShare('g1_sim'), 'rviz', LaunchConfiguration('rviz_config')])],
        parameters=[{'use_sim_time': True}],
        additional_env=rviz_env,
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
                         'odom_frame_id': 'odom', 'publish_tf': fusion_odometry == 'icp',
                         'publish_null_when_lost': bool(slam_mode == 'mapping' and locomotion), 'wait_for_transform': 0.2,
                         'Odom/GuessMotion': ParameterValue(LaunchConfiguration('icp_motion_guess'), value_type=str),
                         'Odom/GuessSmoothingDelay': ParameterValue(LaunchConfiguration('icp_guess_smoothing'), value_type=str),
                         'Icp/VoxelSize': ParameterValue('0.08', value_type=str),
                         'Icp/MaxCorrespondenceDistance': ParameterValue('0.25', value_type=str),
                         # Best-effort: buffers warmup stalls instead of
                         # dropping geometry frames (drops = icp stamp gaps the
                         # recorder rejects) if the node opts into QoS
                         # overrides; inert and harmless otherwise. Keyed by
                         # both pre- and post-remap topic names.
                         'qos_overrides./g1/fusion/geometry.subscription.depth': 50,
                         'qos_overrides.scan_cloud.subscription.depth': 50}],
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
        if fusion_odometry == 'kiss':
            # LiDAR-only instantaneous scan already expressed in the tracking frame.
            # This is the only odom->tracking TF publisher; no ground-truth input.
            kiss = Node(package='kiss_icp', executable='kiss_icp_node', name='g1_kiss_odometry',
                        output='screen', parameters=[{'use_sim_time': True, 'base_frame': 'g1_tracking_link',
                            'lidar_odom_frame': 'odom', 'publish_odom_tf': True, 'invert_odom_tf': False,
                            'data.deskew': False, 'data.max_range': 10.0, 'data.min_range': 0.1,
                            'registration.diagnostics': kiss_diagnostics}],
                        remappings=[('pointcloud_topic', '/g1/fusion/lidar_geometry'),
                                    ('kiss/odometry', '/g1/fusion/icp_odom')])
            fusion_nodes = [kiss]
        else:
            fusion_nodes = [imu_filter, icp, ekf] if fusion_odometry == 'fused' else [icp]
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
    slam_monitor = ([Node(package='g1_sim', executable='g1_slam_monitor', name='g1_slam_monitor',
                           output='screen', parameters=[{'mode': slam_mode, 'database_path': database,
                                                         'odometry_mode': fusion_odometry}])]
                    if slam_mode != 'off' else [])
    slam_eval_command = ['ros2', 'run', 'g1_sim', 'g1_evaluate_slam',
                         '--mode', slam_mode, '--directory', slam_directory,
                         '--start', slam_start, '--odometry', fusion_odometry]
    if slam_mode == 'localization':
        slam_eval_command += ['--source-map', localization_map, '--calibration', calibration]
    slam_evaluator = ([ExecuteProcess(cmd=slam_eval_command, name='g1_slam_evaluation', output='screen')]
                      if evaluate_slam else [])
    eval_command = ['ros2', 'run', 'g1_sim', 'g1_evaluate_fusion']
    if ablation:
        eval_command += ['--ablation', '--require-startup-ready', '--timeout', '1500',
                         '--duration', recording_duration]
    kiss_recorder = ([ExecuteProcess(cmd=['ros2', 'run', 'g1_sim', 'g1_record_kiss', '--output',
                                         str(Path(slam_directory) / 'kiss-scans.sqlite')],
                                     name='g1_kiss_recorder', output='screen')] if kiss_record else [])
    recorder = ([ExecuteProcess(cmd=['ros2', 'run', 'g1_sim', 'g1_record_fusion', '--output', recording_path,
                                         '--duration', recording_duration],
                                name='g1_fusion_recorder', output='screen')] if recording_path else [])
    evaluator = ([ExecuteProcess(cmd=eval_command,
                                 name='g1_fusion_evaluation', output='screen')] if evaluation else [])
    return [
        LogInfo(msg=f'RTAB-Map database: {database}; multi-LiDAR: {lidar}; sensor fusion: {fusion}'),
        *evaluator,
        *slam_evaluator,
        *recorder,
        *kiss_recorder,
        *[RegisterEventHandler(OnProcessExit(target_action=node,
            on_exit=[EmitEvent(event=Shutdown(reason="KISS recording stopped"))])) for node in kiss_recorder],
        simulator,
        *fusion_nodes,
        *slam_monitor,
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
        DeclareLaunchArgument('physics_backend', default_value=os.environ.get('G1_PHYSICS_BACKEND', 'cpu'),
                              choices=['cpu', 'warp_cuda']),
        DeclareLaunchArgument('locomotion', default_value='false', choices=['true', 'false'],
                              description='Experimental untethered walking policy'),
        DeclareLaunchArgument('viewer', default_value='false', description='Show MuJoCo viewer'),
        DeclareLaunchArgument('map_viewer', default_value='false', description='Show RViz map viewer'),
        DeclareLaunchArgument('cuda_graph', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('viewer_max_fps', default_value='0.0', description='MuJoCo viewer refresh cap; 0 is uncapped'),
        DeclareLaunchArgument('performance_logging', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('physics_profiling', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('icp_guess_smoothing', default_value='0.0', choices=['0.0', '0.5'],
                              description='Experimental ICP velocity-guess smoothing window in seconds'),
        DeclareLaunchArgument('icp_motion_guess', default_value='true', choices=['true'],
                              description='Use ICP constant-velocity motion guess'),
        DeclareLaunchArgument('rviz_config', default_value='mapping.rviz', choices=['mapping.rviz', 'walking_slam.rviz']),
        DeclareLaunchArgument('rviz_software', default_value='false', choices=['true', 'false'],
                              description='Use Mesa software GL for RViz only'),
        DeclareLaunchArgument('robot_visuals', default_value=LaunchConfiguration('map_viewer'),
                              description='Publish G1 visual markers (defaults to map_viewer)'),
        DeclareLaunchArgument('fixture_profile', default_value='straight', choices=['straight', 'varied', 'loop'],
                              description='Scripted tether fixture trajectory'),
        DeclareLaunchArgument('imu_noise_profile', default_value='none', choices=['none', 'moderate'],
                              description='Add seeded measurement noise to IMU'),
        DeclareLaunchArgument('imu_noise_seed', default_value='17', description='IMU noise PRNG seed'),
        DeclareLaunchArgument('fusion_recording_path', default_value='',
                              description='New SQLite path for filtered IMU/ICP replay recording (ablation only)'),
        DeclareLaunchArgument('fusion_recording_duration', default_value='27.0',
                              description='Simulation seconds captured by the fusion recorder and evaluator (1 < d <= 60)'),
        DeclareLaunchArgument('fusion_ablation', default_value='false', choices=['true', 'false'],
                              description='Run parallel sensor and IMU controls during tethered evaluation'),
        DeclareLaunchArgument('evaluate_fusion', default_value='false', choices=['true', 'false'],
                              description='Record a time-aligned fusion comparison at startup'),
        DeclareLaunchArgument('slam_start', default_value='origin', choices=['origin', 'offset']),
        DeclareLaunchArgument('evaluate_slam', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('slam_mode', default_value='off', choices=['off', 'mapping', 'localization'],
                              description='Graph SLAM or localization against a saved map'),
        DeclareLaunchArgument('slam_directory', default_value='', description='New absolute directory for this SLAM run'),
        DeclareLaunchArgument('localization_map', default_value='', description='Closed RTAB-Map database to copy for localization'),
        DeclareLaunchArgument('kiss_registration_diagnostics', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('kiss_record_scans', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('rgbd', default_value='auto', choices=['auto', 'true', 'false'],
                              description='Auto disables RGB-D for KISS walking; true restores it'),
        DeclareLaunchArgument('fusion_odometry', default_value='fused', choices=['fused', 'icp', 'kiss'],
                              description='Experimental IMU EKF or geometry-only ICP odometry'),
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
