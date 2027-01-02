"""Experimental G1 simulation with the upstream GLIM v1.2.0 SLAM stack."""
import os
import subprocess
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, RegisterEventHandler, EmitEvent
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
    glim_prefix = get_package_prefix('glim_ros')  # Fail before starting the simulator if GLIM is absent.
    validate_model_extrinsics(os.environ.get('G1_MODEL_PATH', '/opt/humanoid/models/unitree_g1/scene.xml'))
    directory = LaunchConfiguration('run_directory').perform(context)
    backend = LaunchConfiguration('physics_backend').perform(context)
    if backend not in ('cpu', 'warp_cuda'):
        raise ValueError('Invalid simulator physics backend')
    cuda_graph = LaunchConfiguration('cuda_graph').perform(context)
    if cuda_graph not in ('true', 'false'):
        raise ValueError('Invalid CUDA graph selection')
    if cuda_graph == 'true' and backend != 'warp_cuda':
        raise ValueError('CUDA graph mode requires warp_cuda physics')
    glim_backend = LaunchConfiguration('glim_backend').perform(context)
    if glim_backend not in ('cpu', 'gpu'):
        raise ValueError('Invalid GLIM backend')
    glim_lib_path = os.pathsep.join(filter(None, ['/opt/glim-deps/lib',
        '/usr/local/cuda/lib64' if glim_backend == 'gpu' else '', os.environ.get('LD_LIBRARY_PATH', '')]))
    if glim_backend == 'gpu':
        gpu_module = os.path.join(glim_prefix, 'lib', 'libodometry_estimation_gpu.so')
        if not os.path.isfile(gpu_module):
            raise RuntimeError(f'GPU GLIM module not found: {gpu_module}; use the GLIM GPU image')
        # A real CUDA kernel is run before creating the output directory. Never
        # silently replace GPU SLAM with CPU SLAM when CUDA is unavailable.
        try:
            result = subprocess.run(['/usr/local/bin/g1_glim_gpu_probe'], check=True,
                capture_output=True, text=True, timeout=30,
                env={**os.environ, 'LD_LIBRARY_PATH': glim_lib_path})
        except (OSError, subprocess.SubprocessError) as exc:
            detail = getattr(exc, 'stderr', '') or str(exc)
            raise RuntimeError(f'GLIM GPU CUDA preflight failed: {detail}') from exc
        print(result.stdout.strip(), flush=True)
    print(f'G1_GLIM_BACKEND requested={glim_backend} physics={backend}', flush=True)
    prepare_slam_database('mapping', directory)
    simulator = Node(package='g1_sim', executable='g1_sim', name='g1_sim', output='screen',
             parameters=[{'enable_sensors': True, 'enable_rgbd': False, 'enable_multi_lidar': True,
                          'sensor_fusion': True, 'fusion_odometry': 'external',
                          'motion_mode': 'physics', 'physics_backend': backend,
                          'cuda_graph': ParameterValue(LaunchConfiguration('cuda_graph'), value_type=bool),
                          'locomotion': ParameterValue(LaunchConfiguration('locomotion'), value_type=bool),
                          'slam_landmarks': True,
                          'feature_rich_fixture': ParameterValue(LaunchConfiguration('feature_rich_fixture'), value_type=bool),
                          'viewer': ParameterValue(LaunchConfiguration('viewer'), value_type=bool),
                          'viewer_max_fps': ParameterValue(LaunchConfiguration('viewer_max_fps'), value_type=float),
                          'performance_logging': ParameterValue(LaunchConfiguration('performance_logging'), value_type=bool),
                          'physics_profiling': ParameterValue(LaunchConfiguration('physics_profiling'), value_type=bool),
                          'publish_robot_visuals': ParameterValue(LaunchConfiguration('map_viewer'), value_type=bool)}])
    adapter = Node(package='g1_sim', executable='g1_glim_cloud_adapter', name='g1_glim_cloud_adapter',
                   output='screen', parameters=[{'use_sim_time': True}])
    # This is the upstream executable, not our own SLAM implementation.
    # librviz_viewer.so publishes the global map and TF without opening a GUI.
    # ROS Jazzy can ship another libgtsam.so.4 with an incompatible ABI.
    # Only GLIM gets the private version; other simulation nodes retain ROS libraries.
    glim = Node(package='glim_ros', executable='glim_rosnode', name='glim_ros', output='screen',
             additional_env={'LD_LIBRARY_PATH': glim_lib_path},
             sigterm_timeout='60', sigkill_timeout='10',
             parameters=[{'use_sim_time': True,
                          'debug': ParameterValue(LaunchConfiguration('glim_debug'), value_type=bool),
                          'config_path': PathJoinSubstitution([FindPackageShare('g1_sim'), 'glim_gpu_config' if glim_backend == 'gpu' else 'glim_config']),
                          'dump_path': os.path.join(directory, 'dump')}])
    return [
        # Display-only: zero-latency ground-truth robot for RViz; never
        # consumed by estimation. docker/run-glim-mars.sh mounts the module
        # and this launch file over the image for each run.
        ExecuteProcess(cmd=['python3', '-m', 'g1_sim.gt_display_anchor',
                            '--ros-args', '-p', 'use_sim_time:=true'],
                       name='g1_gt_display_anchor', output='screen'),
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
        DeclareLaunchArgument('cuda_graph', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('glim_debug', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('glim_backend', default_value='cpu', choices=['cpu', 'gpu']),
        DeclareLaunchArgument('feature_rich_fixture', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('locomotion', default_value='true', choices=['true', 'false'],
                              description='Velocity locomotion policy (false when the env-driven PMT tracker G1_PMT_POLICY/G1_PMT_CLIP is used; they are mutually exclusive)'),
        DeclareLaunchArgument('viewer', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('viewer_max_fps', default_value='0.0', description='Maximum viewer refreshes per wall second; 0 is uncapped'),
        DeclareLaunchArgument('performance_logging', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('physics_profiling', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('map_viewer', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('control_panel', default_value='false', choices=['true', 'false']),
        OpaqueFunction(function=_start),
    ])
