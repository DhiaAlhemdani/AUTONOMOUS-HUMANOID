"""Experimental untethered walking with sensor-driven ICP/RTAB-Map mapping."""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('run_directory', default_value='',
                              description='New absolute mapping directory; existing runs are protected'),
        DeclareLaunchArgument('physics_backend', default_value=os.environ.get('G1_PHYSICS_BACKEND', 'warp_cuda'),
                              choices=['warp_cuda', 'cpu']),
        DeclareLaunchArgument('viewer', default_value='false'),
        DeclareLaunchArgument('map_viewer', default_value='false'),
        DeclareLaunchArgument('rviz_software', default_value='true', choices=['true', 'false']),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([FindPackageShare('g1_sim'), 'launch', 'mapping.launch.py'])),
            launch_arguments={'motion_mode': 'physics', 'locomotion': 'true',
                              'physics_backend': LaunchConfiguration('physics_backend'),
                              'multi_lidar': 'true', 'sensor_fusion': 'true',
                              'slam_mode': 'mapping', 'fusion_odometry': 'icp',
                              'fixture_profile': 'straight', 'slam_start': 'origin',
                              'evaluate_slam': 'false',
                              'slam_directory': LaunchConfiguration('run_directory'),
                              'viewer': LaunchConfiguration('viewer'),
                              # Never publish ground-truth RViz robot markers in SLAM.
                              'robot_visuals': 'false',
                              'map_viewer': LaunchConfiguration('map_viewer'),
                              'rviz_software': LaunchConfiguration('rviz_software')}.items()),
    ])
