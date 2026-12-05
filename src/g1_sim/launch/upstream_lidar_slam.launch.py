"""Standalone adaptation of RTAB-Map's upstream ROS 2 3D lidar example.

Upstream: introlab/rtabmap_ros jazzy-devel, commit
4c6e81caf952528e4701e800e4299dcfcce19fd3,
rtabmap_examples/launch/lidar3d.launch.py (BSD-3-Clause).
Copyright (c) 2010-2016, Mathieu Labbe - IntRoLab - Universite de Sherbrooke.
The adaptations and their reasons are documented in localization/README.md;
the upstream license is in localization/RTABMAP_LICENSE.txt.
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _start(context):
    from g1_sim.slam_database import prepare_slam_database

    backend = LaunchConfiguration('physics_backend').perform(context)
    if backend not in ('cpu', 'warp_cuda'):
        raise ValueError('Invalid physics backend')
    # Only create a new map. Never use upstream's -d against a default database.
    database = prepare_slam_database('mapping', LaunchConfiguration('run_directory').perform(context))
    text = lambda value: ParameterValue(value, value_type=str)
    shared = {
        'use_sim_time': True, 'frame_id': 'g1_tracking_link', 'qos': 1,
        'approx_sync': False, 'wait_for_transform': 0.2,
        'Icp/PointToPlane': text('true'), 'Icp/Iterations': text('10'),
        'Icp/VoxelSize': text('0.1'), 'Icp/Epsilon': text('0.001'),
        'Icp/PointToPlaneK': text('20'), 'Icp/PointToPlaneRadius': text('0'),
        'Icp/MaxTranslation': text('3'), 'Icp/MaxCorrespondenceDistance': text('1.0'),
        'Icp/Strategy': text('1'), 'Icp/OutlierRatio': text('0.7'),
    }
    odom = {
        'expected_update_rate': 15.0, 'deskewing': False,
        'odom_frame_id': 'odom', 'publish_tf': True, 'publish_null_when_lost': True,
        'Odom/ScanKeyFrameThr': text('0.4'),
        'OdomF2M/ScanSubtractRadius': text('0.1'), 'OdomF2M/ScanMaxSize': text('15000'),
        'OdomF2M/BundleAdjustment': text('false'), 'Icp/CorrespondenceRatio': text('0.01'),
    }
    mapper = {
        'subscribe_depth': False, 'subscribe_rgb': False, 'subscribe_rgbd': False,
        'subscribe_odom_info': True, 'subscribe_scan_cloud': True, 'map_frame_id': 'map',
        'database_path': database, 'odom_sensor_sync': True, 'publish_tf': True,
        'RGBD/ProximityMaxGraphDepth': text('0'), 'RGBD/ProximityPathMaxNeighbors': text('1'),
        'RGBD/AngularUpdate': text('0.05'), 'RGBD/LinearUpdate': text('0.05'),
        'Mem/NotLinkedNodesKept': text('false'), 'Mem/STMSize': text('30'),
        'Reg/Strategy': text('1'), 'Icp/CorrespondenceRatio': text('0.2'),
        # Required for scan-only occupancy/cloud map assembly. This combined
        # cloud has two origins; do not infer free space from one origin.
        'RGBD/CreateOccupancyGrid': text('true'), 'Grid/Sensor': text('0'),
        'Grid/3D': text('true'), 'Grid/RayTracing': text('false'),
    }
    scan = '/g1/fusion/lidar_geometry'
    remappings = [('scan_cloud', scan), ('odom', '/g1/fusion/icp_odom')]
    return [
        Node(package='g1_sim', executable='g1_sim', name='g1_sim', output='screen',
             parameters=[{'enable_sensors': True, 'enable_rgbd': False, 'enable_multi_lidar': True,
                          'sensor_fusion': True, 'fusion_odometry': 'external', 'motion_mode': 'physics',
                          'locomotion': True, 'physics_backend': backend, 'slam_landmarks': True,
                          'viewer': ParameterValue(LaunchConfiguration('viewer'), value_type=bool)}]),
        Node(package='rtabmap_odom', executable='icp_odometry', name='icp_odometry', output='screen',
             parameters=[shared, odom], remappings=remappings + [('imu', 'imu_not_used')]),
        Node(package='rtabmap_slam', executable='rtabmap', namespace='rtabmap', name='rtabmap',
             output='screen', parameters=[shared, mapper],
             remappings=remappings + [('odom_info', '/odom_info')]),
        Node(package='g1_sim', executable='g1_control_panel', name='g1_control_panel', output='screen',
             condition=IfCondition(LaunchConfiguration('control_panel'))),
        Node(package='g1_sim', executable='g1_evaluate_walking_icp', name='g1_reference_evaluation',
             output='screen', arguments=['--backend', 'icp'],
             condition=IfCondition(LaunchConfiguration('evaluate'))),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('run_directory', description='New absolute directory for this map'),
        DeclareLaunchArgument('physics_backend', default_value=os.environ.get('G1_PHYSICS_BACKEND', 'cpu'), choices=['cpu', 'warp_cuda']),
        DeclareLaunchArgument('viewer', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('control_panel', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('evaluate', default_value='true', choices=['true', 'false']),
        OpaqueFunction(function=_start),
    ])
