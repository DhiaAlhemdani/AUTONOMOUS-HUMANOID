"""Sensor-only RTAB-Map graph mapping and saved-map localization experiment."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('mode', default_value='mapping', choices=['mapping', 'localization'],
                              description='Build a fresh map or localize using a copy of a prior database'),
        DeclareLaunchArgument('run_directory', default_value='',
                              description='New absolute run directory, e.g. /data/g1-slam-01'),
        DeclareLaunchArgument('source_map', default_value='', description='Closed source map.db for localization'),
        DeclareLaunchArgument('odometry', default_value='icp', choices=['icp', 'fused'],
                              description='ICP-only or experimental IMU-fused EKF odometry'),
        DeclareLaunchArgument('fixture', default_value='loop', choices=['straight', 'loop'],
                              description='Externally tethered physical test path'),
        DeclareLaunchArgument('start', default_value='origin', choices=['origin', 'offset'],
                              description='Localization fixture starting position'),
        DeclareLaunchArgument('evaluate', default_value='false', choices=['true', 'false'],
                              description='Independent ground-truth calibration/evaluation'),
        DeclareLaunchArgument('viewer', default_value='false'),
        DeclareLaunchArgument('map_viewer', default_value='false'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([FindPackageShare('g1_sim'), 'launch', 'mapping.launch.py'])),
            launch_arguments={'motion_mode': 'tethered_test', 'multi_lidar': 'true', 'sensor_fusion': 'true',
                              'slam_mode': LaunchConfiguration('mode'),
                              'slam_directory': LaunchConfiguration('run_directory'),
                              'localization_map': LaunchConfiguration('source_map'),
                              'fusion_odometry': LaunchConfiguration('odometry'),
                              'fixture_profile': LaunchConfiguration('fixture'),
                              'slam_start': LaunchConfiguration('start'),
                              'evaluate_slam': LaunchConfiguration('evaluate'),
                              'viewer': LaunchConfiguration('viewer'),
                              # Existing visualization markers use simulator truth, not SLAM poses.
                              'robot_visuals': 'false',
                              'map_viewer': LaunchConfiguration('map_viewer')}.items()),
    ])
