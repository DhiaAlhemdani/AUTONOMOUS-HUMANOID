"""Standalone simulation and its optional hold-to-move desktop panel."""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('viewer', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('physics_backend', default_value=os.environ.get('G1_PHYSICS_BACKEND', 'warp_cuda'),
                              choices=['warp_cuda', 'cpu']),
        Node(package='g1_sim', executable='g1_sim', name='g1_sim', output='screen',
             parameters=[{'viewer': ParameterValue(LaunchConfiguration('viewer'), value_type=bool),
                          'locomotion': True, 'physics_backend': LaunchConfiguration('physics_backend')}]),
        Node(package='g1_sim', executable='g1_control_panel', name='g1_control_panel', output='screen'),
    ])
