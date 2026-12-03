"""Ground-truth-odometry RTAB-Map starter for the simulated G1 (not VIO)."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    viewer = LaunchConfiguration('viewer')
    database_path = LaunchConfiguration('database_path')
    simulator = Node(
        package='g1_sim', executable='g1_sim', name='g1_sim', output='screen',
        parameters=[{'viewer': ParameterValue(viewer, value_type=bool),
                     'enable_sensors': True, 'use_sim_time': False}])
    mapper = Node(
        package='rtabmap_slam', executable='rtabmap', namespace='rtabmap',
        name='rtabmap', output='screen',
        parameters=[{'use_sim_time': True, 'frame_id': 'base_link',
                     'odom_frame_id': 'odom', 'map_frame_id': 'map',
                     'database_path': ParameterValue(database_path, value_type=str),
                     'subscribe_depth': True, 'subscribe_rgb': True, 'approx_sync': False}],
        remappings=[('rgb/image', '/g1/camera/rgb/image_raw'),
                    ('depth/image', '/g1/camera/depth/image_raw'),
                    ('rgb/camera_info', '/g1/camera/camera_info')])
    return LaunchDescription([
        DeclareLaunchArgument('viewer', default_value='false', description='Show MuJoCo viewer'),
        DeclareLaunchArgument('database_path', default_value='/data/rtabmap.db',
                              description='RTAB-Map database; mount /data to persist it'),
        simulator,
        mapper,
        RegisterEventHandler(OnProcessExit(
            target_action=simulator,
            on_exit=[EmitEvent(event=Shutdown(reason='G1 simulator exited'))])),
        RegisterEventHandler(OnProcessExit(
            target_action=mapper,
            on_exit=[EmitEvent(event=Shutdown(reason='RTAB-Map exited'))])),
    ])
