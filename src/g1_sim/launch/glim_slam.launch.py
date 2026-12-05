"""Experimental G1 simulation with the upstream GLIM v1.2.0 SLAM stack."""
import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, RegisterEventHandler, EmitEvent
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def _start(context):
    # Fresh directory only: GLIM writes multiple files when it exits.
    from g1_sim.slam_database import prepare_slam_database
    from ament_index_python.packages import get_package_prefix
    from g1_sim.glim_extrinsics import validate_model_extrinsics
    get_package_prefix('glim_ros')  # Fail before starting the simulator if GLIM is absent.
    validate_model_extrinsics(os.environ.get('G1_MODEL_PATH', '/opt/humanoid/models/unitree_g1/scene.xml'))
    directory = LaunchConfiguration('run_directory').perform(context)
    backend = LaunchConfiguration('physics_backend').perform(context)
    if backend not in ('cpu', 'warp_cuda'):
        raise ValueError('Invalid simulator physics backend')
    prepare_slam_database('mapping', directory)
    simulator = Node(package='g1_sim', executable='g1_sim', name='g1_sim', output='screen',
             parameters=[{'enable_sensors': True, 'enable_rgbd': False, 'enable_multi_lidar': True,
                          'sensor_fusion': True, 'fusion_odometry': 'external',
                          'motion_mode': 'physics', 'locomotion': True, 'physics_backend': backend,
                          'slam_landmarks': True,
                          'viewer': ParameterValue(LaunchConfiguration('viewer'), value_type=bool),
                          'publish_robot_visuals': ParameterValue(LaunchConfiguration('map_viewer'), value_type=bool)}])
    adapter = Node(package='g1_sim', executable='g1_glim_cloud_adapter', name='g1_glim_cloud_adapter',
                   output='screen', parameters=[{'use_sim_time': True}])
    # This is the upstream executable, not our own SLAM implementation.
    # librviz_viewer.so publishes the global map and TF without opening a GUI.
    # ROS Jazzy can ship another libgtsam.so.4 with an incompatible ABI.
    # Only GLIM gets the private version; other simulation nodes retain ROS libraries.
    glim_lib_path = os.pathsep.join(filter(None, ['/opt/glim-deps/lib', os.environ.get('LD_LIBRARY_PATH', '')]))
    glim = Node(package='glim_ros', executable='glim_rosnode', name='glim_ros', output='screen',
             additional_env={'LD_LIBRARY_PATH': glim_lib_path},
             sigterm_timeout='60', sigkill_timeout='10',
             parameters=[{'use_sim_time': True,
                          'config_path': PathJoinSubstitution([FindPackageShare('g1_sim'), 'glim_config']),
                          'dump_path': os.path.join(directory, 'dump')}])
    return [
        RegisterEventHandler(OnProcessExit(target_action=simulator, on_exit=[EmitEvent(event=Shutdown(reason='Simulator exited'))])),
        RegisterEventHandler(OnProcessExit(target_action=adapter, on_exit=[EmitEvent(event=Shutdown(reason='GLIM cloud adapter exited'))])),
        RegisterEventHandler(OnProcessExit(target_action=glim, on_exit=[EmitEvent(event=Shutdown(reason='GLIM exited'))])),
        simulator, adapter, glim,
        Node(package='rviz2', executable='rviz2', name='g1_glim_map_viewer', output='screen',
             parameters=[{'use_sim_time': True}],
             arguments=['-d', PathJoinSubstitution([FindPackageShare('g1_sim'), 'rviz', 'glim_slam.rviz'])],
             additional_env={'QT_QPA_PLATFORM': 'xcb', 'QT_X11_NO_MITSHM': '1', 'EGL_PLATFORM': 'x11',
                             'LIBGL_ALWAYS_SOFTWARE': '1', '__GLX_VENDOR_LIBRARY_NAME': 'mesa'},
             condition=IfCondition(LaunchConfiguration('map_viewer'))),
        Node(package='g1_sim', executable='g1_control_panel', name='g1_control_panel', output='screen',
             condition=IfCondition(LaunchConfiguration('control_panel'))),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('run_directory', description='New absolute output directory'),
        DeclareLaunchArgument('physics_backend', default_value=os.environ.get('G1_PHYSICS_BACKEND', 'cpu'),
                              choices=['cpu', 'warp_cuda']),
        DeclareLaunchArgument('viewer', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('map_viewer', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('control_panel', default_value='false', choices=['true', 'false']),
        OpaqueFunction(function=_start),
    ])
