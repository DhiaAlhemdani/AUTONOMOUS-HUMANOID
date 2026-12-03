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
        self.assertEqual(assignments["mapper_parameters['Grid/Sensor']"], "ParameterValue('2', value_type=str)")
        self.assertEqual(assignments["mapper_parameters['Grid/RayTracing']"], "ParameterValue('false', value_type=str)")
        self.assertIn("('scan_cloud', '/g1/lidar/combined')", source)
        self.assertIn("'approx_sync': False", source)
        self.assertIn('rtabmap_lidar_', source)
