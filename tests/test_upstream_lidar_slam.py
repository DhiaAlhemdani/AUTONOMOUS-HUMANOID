"""Verify the upstream-based launch wiring without a ROS installation."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


class Stub:
    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs


class Config(Stub):
    def perform(self, context):
        return context[self.args[0]]


class ReferenceLaunchTest(unittest.TestCase):
    def test_sensor_only_graph_and_fresh_database(self):
        modules = {
            'launch': types.SimpleNamespace(LaunchDescription=Stub),
            'launch.actions': types.SimpleNamespace(DeclareLaunchArgument=Stub, OpaqueFunction=Stub),
            'launch.conditions': types.SimpleNamespace(IfCondition=Stub),
            'launch.substitutions': types.SimpleNamespace(LaunchConfiguration=Config),
            'launch_ros.actions': types.SimpleNamespace(Node=Stub),
            'launch_ros.parameter_descriptions': types.SimpleNamespace(ParameterValue=Stub),
        }
        path = Path(__file__).resolve().parents[1] / 'src/g1_sim/launch/upstream_lidar_slam.launch.py'
        with patch.dict(sys.modules, modules), tempfile.TemporaryDirectory() as tmp:
            spec = importlib.util.spec_from_file_location('ref_launch_test', path)
            launch = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(launch)
            context = {'physics_backend': 'cpu', 'run_directory': str(Path(tmp) / 'new')}
            nodes = {n.kwargs['name']: n for n in launch._start(context)}
            sim = nodes['g1_sim'].kwargs['parameters'][0]
            self.assertFalse(sim['enable_rgbd'])
            self.assertEqual(sim['fusion_odometry'], 'external')
            self.assertTrue(sim['sensor_fusion'])
            self.assertNotIn('kiss_icp', [n.kwargs['package'] for n in nodes.values()])
            odom = nodes['icp_odometry'].kwargs
            self.assertEqual(odom['parameters'][0]['frame_id'], 'g1_tracking_link')
            self.assertTrue(odom['parameters'][1]['publish_tf'])
            self.assertFalse(odom['parameters'][1]['deskewing'])
            self.assertIn(('scan_cloud', '/g1/fusion/lidar_geometry'), odom['remappings'])
            mapper = nodes['rtabmap'].kwargs
            params = mapper['parameters'][1]
            self.assertTrue(params['publish_tf'])
            self.assertEqual(params['map_frame_id'], 'map')
            self.assertFalse(params['subscribe_depth'])
            self.assertTrue(params['subscribe_scan_cloud'])
            self.assertEqual(params['Grid/Sensor'].args[0], '0')
            self.assertEqual(params['Grid/RayTracing'].args[0], 'false')
            self.assertEqual(params['database_path'], str(Path(tmp) / 'new/map.db'))
            self.assertFalse(Path(params['database_path']).exists())
            self.assertIn(('odom_info', '/odom_info'), mapper['remappings'])
            self.assertFalse(any('-d' in n.kwargs.get('arguments', []) for n in nodes.values()))
            with self.assertRaises(FileExistsError):
                launch._start(context)
            with self.assertRaises(ValueError):
                launch._start({**context, 'physics_backend': 'bogus'})


if __name__ == '__main__':
    unittest.main()
