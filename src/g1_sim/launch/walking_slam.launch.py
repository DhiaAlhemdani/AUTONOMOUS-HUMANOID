"""Experimental untethered walking with sensor-driven ICP/RTAB-Map mapping."""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def _validate_odometry(context):
    if (LaunchConfiguration('kiss_record_scans').perform(context).lower() in ('true', '1')
            and LaunchConfiguration('odometry_backend').perform(context) != 'kiss'):
        raise ValueError('KISS scan recording requires KISS-ICP')
    if (LaunchConfiguration('kiss_registration_diagnostics').perform(context).lower() in ('true', '1')
            and LaunchConfiguration('odometry_backend').perform(context) != 'kiss'):
        raise ValueError('KISS registration diagnostics require KISS-ICP')
    if LaunchConfiguration('odometry_backend').perform(context) == 'kiss':
        if LaunchConfiguration('icp_lidar_comparison').perform(context).lower() in ('true', '1'):
            raise ValueError('The RTAB-Map ICP comparison is not supported with KISS-ICP')
        if LaunchConfiguration('icp_guess_smoothing').perform(context) != '0.0':
            raise ValueError('ICP guess smoothing applies only to RTAB-Map ICP')
    return []


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('run_directory', default_value='',
                              description='New absolute mapping directory; existing runs are protected'),
        DeclareLaunchArgument('physics_backend', default_value=os.environ.get('G1_PHYSICS_BACKEND', 'warp_cuda'),
                              choices=['warp_cuda', 'cpu']),
        DeclareLaunchArgument('viewer', default_value='false'),
        DeclareLaunchArgument('map_viewer', default_value='false'),
        DeclareLaunchArgument('cuda_graph', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('control_panel', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('viewer_max_fps', default_value='30.0', description='Maximum MuJoCo viewer refreshes per wall second; 0 is uncapped'),
        DeclareLaunchArgument('performance_logging', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('icp_motion_guess', default_value='true', choices=['true']),
        DeclareLaunchArgument('odometry_backend', default_value='icp', choices=['icp', 'kiss']),
        DeclareLaunchArgument('rgbd', default_value='auto', choices=['auto', 'true', 'false'],
                              description='Auto disables RGB-D for KISS; true restores it'),
        DeclareLaunchArgument('kiss_registration_diagnostics', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('kiss_record_scans', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('icp_lidar_comparison', default_value='false', choices=['true', 'false'],
                              description='Independent LiDAR-only ICP control; never used by SLAM'),
        DeclareLaunchArgument('icp_evaluate', default_value='false', choices=['true', 'false'],
                              description='Evaluation-only comparison with simulator truth'),
        DeclareLaunchArgument('icp_guess_smoothing', default_value='0.0', choices=['0.0', '0.5'],
                              description='Experimental ICP velocity-guess smoothing window in seconds'),
        DeclareLaunchArgument('physics_profiling', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('rviz_software', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('visual_floor_z', default_value='-0.834',
                              description='Assumed map-frame floor offset for RViz only, in metres'),
        OpaqueFunction(function=_validate_odometry),
        Node(package='g1_sim', executable='g1_control_panel', name='g1_control_panel',
             output='screen', condition=IfCondition(LaunchConfiguration('control_panel'))),
        Node(package='g1_sim', executable='g1_grid_visualization', name='g1_grid_visualization',
             output='screen', parameters=[{'assumed_floor_z_in_map':
                 ParameterValue(LaunchConfiguration('visual_floor_z'), value_type=float)}],
             condition=IfCondition(LaunchConfiguration('map_viewer'))),
        Node(package='g1_sim', executable='g1_evaluate_walking_icp', name='g1_walking_icp_evaluation',
             output='screen', arguments=['--compare-lidar', LaunchConfiguration('icp_lidar_comparison'),
                                         '--backend', LaunchConfiguration('odometry_backend')],
             condition=IfCondition(LaunchConfiguration('icp_evaluate'))),
        # An isolated sensor-only control. It cannot publish TF or feed mapper/primary odometry.
        Node(package='rtabmap_odom', executable='icp_odometry', name='g1_lidar_only_odometry',
             namespace='/g1/evaluation/lidar_icp', output='screen',
             condition=IfCondition(LaunchConfiguration('icp_lidar_comparison')),
             parameters=[{'use_sim_time': True, 'frame_id': 'g1_tracking_link', 'odom_frame_id': 'odom',
                          'publish_tf': False, 'publish_null_when_lost': True, 'wait_for_transform': 0.2,
                          'Odom/GuessMotion': ParameterValue(LaunchConfiguration('icp_motion_guess'), value_type=str),
                          'Odom/GuessSmoothingDelay': ParameterValue(LaunchConfiguration('icp_guess_smoothing'), value_type=str),
                          'Icp/VoxelSize': ParameterValue('0.08', value_type=str),
                          'Icp/MaxCorrespondenceDistance': ParameterValue('0.25', value_type=str)}],
             remappings=[('scan_cloud', '/g1/lidar/combined'),
                         ('odom', '/g1/evaluation/lidar_icp_odom')]),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([FindPackageShare('g1_sim'), 'launch', 'mapping.launch.py'])),
            launch_arguments={'motion_mode': 'physics', 'locomotion': 'true',
                              'physics_backend': LaunchConfiguration('physics_backend'),
                              'cuda_graph': LaunchConfiguration('cuda_graph'),
                              'multi_lidar': 'true', 'sensor_fusion': 'true',
                              'slam_mode': 'mapping', 'fusion_odometry': LaunchConfiguration('odometry_backend'),
                              'rgbd': LaunchConfiguration('rgbd'),
                              'kiss_registration_diagnostics': LaunchConfiguration('kiss_registration_diagnostics'),
                              'kiss_record_scans': LaunchConfiguration('kiss_record_scans'),
                              'fixture_profile': 'straight', 'slam_start': 'origin',
                              'evaluate_slam': 'false',
                              'slam_directory': LaunchConfiguration('run_directory'),
                              'viewer': LaunchConfiguration('viewer'),
                              'viewer_max_fps': LaunchConfiguration('viewer_max_fps'),
                              'performance_logging': LaunchConfiguration('performance_logging'),
                              'physics_profiling': LaunchConfiguration('physics_profiling'),
                              'icp_motion_guess': LaunchConfiguration('icp_motion_guess'),
                              'icp_guess_smoothing': LaunchConfiguration('icp_guess_smoothing'),
                              # Body meshes are relative to the tracking link; TF supplies SLAM pose.
                              'robot_visuals': LaunchConfiguration('map_viewer'),
                              'rviz_config': 'walking_slam.rviz',
                              'map_viewer': LaunchConfiguration('map_viewer'),
                              'rviz_software': LaunchConfiguration('rviz_software')}.items()),
    ])
