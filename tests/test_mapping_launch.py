"""Check critical mapping launch configuration without requiring ROS imports."""
import ast
from pathlib import Path
import unittest


class LaunchSourceTest(unittest.TestCase):
    def test_scan_wiring_and_no_merged_ray_clearing(self):
        source = (Path(__file__).resolve().parent.parent / 'src/g1_sim/launch/mapping.launch.py').read_text()
        tree = ast.parse(source)
        assignments = {ast.unparse(node.targets[0]): ast.unparse(node.value)
                       for node in ast.walk(tree) if isinstance(node, ast.Assign) and len(node.targets) == 1}
        self.assertEqual(assignments["mapper_parameters['subscribe_scan_cloud']"], 'True')
        self.assertEqual(assignments["mapper_parameters['Grid/Sensor']"], "ParameterValue('2' if rgbd_enabled else '0', value_type=str)")
        self.assertEqual(assignments["mapper_parameters['RGBD/CreateOccupancyGrid']"], "ParameterValue('true', value_type=str)")
        self.assertEqual(assignments["mapper_parameters['Grid/RayTracing']"], "ParameterValue('false', value_type=str)")
        self.assertIn("scan_topic = '/g1/lidar/combined' if rgbd_enabled else '/g1/fusion/lidar_geometry'", source)
        self.assertIn("('scan_cloud', scan_topic)", source)
        self.assertIn("'approx_sync': False", source)
        self.assertIn('rtabmap_lidar_', source)

    def test_fusion_configuration_is_opt_in_and_no_ground_truth_fallback(self):
        source = (Path(__file__).resolve().parent.parent / 'src/g1_sim/launch/mapping.launch.py').read_text()
        ast.parse(source)
        for expected in ("'sensor_fusion', default_value='false'", "package='robot_localization'",
                         "package='imu_filter_madgwick'", "package='rtabmap_odom'",
                         "'publish_tf': False", "'base_link_frame': 'g1_tracking_link'",
                         "'imu0_remove_gravitational_acceleration': True", "'/g1/fusion/geometry'",
                         "rtabmap_fusion_", "motion not in ('physics', 'tethered_test')", "g1_evaluate_fusion",
                         "evaluate_fusion requires fused sensor_fusion"):
            self.assertIn(expected, source)

    def test_ablation_controls_do_not_publish_tf(self):
        source = (Path(__file__).resolve().parent.parent / 'src/g1_sim/launch/mapping.launch.py').read_text()
        ast.parse(source)
        for phrase in ("'fusion_ablation', default_value='false'", "('depth_only', 'lidar_only')",
                       "('no_imu', 'no_imu_attitude')", "'publish_tf': False",
                       "eval_command += ['--ablation', '--require-startup-ready', '--timeout', '1500',",
                       "'--duration', recording_duration]"):
            self.assertIn(phrase, source)
