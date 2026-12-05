"""Contract checks for the upstream GLIM adapter, no ROS or GLIM required."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from g1_sim.glim_extrinsics import validate_model_extrinsics

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'src/g1_sim/glim_config'


def load_config(name):
    # Upstream config files are JSON with // and /* */ comments.
    import re
    text = (CONFIG / name).read_text()
    return json.loads(re.sub(r'//[^\n]*|/\*[\s\S]*?\*/', '', text))


class Stub:
    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs


class Config(Stub):
    def perform(self, context):
        return context[self.args[0]]


class GlimAdapterTest(unittest.TestCase):
    def test_profile_contains_full_upstream_cpu_pipeline_and_sensor_contract(self):
        global_config = load_config('config.json')['global']
        self.assertEqual(global_config['config_odometry'], 'config_odometry_cpu.json')
        self.assertEqual(global_config['config_sub_mapping'], 'config_sub_mapping_cpu.json')
        self.assertEqual(global_config['config_global_mapping'], 'config_global_mapping_cpu.json')
        sensors = load_config('config_sensors.json')['sensors']
        self.assertTrue(sensors['global_shutter_lidar'])
        self.assertFalse(sensors['autoconf_perpoint_times'])
        self.assertTrue(sensors['perpoint_relative_time'])
        self.assertEqual(sensors['perpoint_time_scale'], 1.0)
        self.assertEqual(sensors['T_lidar_imu'], [-.03959, -.00224, .14792, 0, 0, 0, 1])
        ros = load_config('config_ros.json')['glim_ros']
        self.assertEqual(ros['points_topic'], '/g1/glim/points')
        self.assertEqual(ros['imu_topic'], '/g1/imu')
        self.assertEqual(ros['base_frame_id'], 'g1_tracking_link')
        self.assertEqual(ros['lidar_frame_id'], 'g1_tracking_link')
        self.assertEqual(ros['imu_frame_id'], 'imu_link')
        self.assertFalse(ros['publish_imu2lidar'])
        self.assertTrue(ros['enable_local_mapping'])
        self.assertTrue(ros['enable_global_mapping'])
        self.assertEqual(ros['extension_modules'], ['librviz_viewer.so'])
        self.assertTrue(load_config('config_sub_mapping_cpu.json')['sub_mapping']['enable_imu'])
        self.assertTrue(load_config('config_global_mapping_cpu.json')['global_mapping']['enable_imu'])

    def test_pinned_simulated_imu_mount(self):
        model = os.environ.get('G1_MODEL_PATH')
        if not model:
            self.skipTest('Set G1_MODEL_PATH to the pinned Menagerie scene')
        validate_model_extrinsics(model)

    def test_launch_requires_upstream_and_a_fresh_directory(self):
        modules = {
            'launch': types.SimpleNamespace(LaunchDescription=Stub),
            'launch.actions': types.SimpleNamespace(DeclareLaunchArgument=Stub, OpaqueFunction=Stub, RegisterEventHandler=Stub, EmitEvent=Stub),
            'launch.event_handlers': types.SimpleNamespace(OnProcessExit=Stub),
            'launch.events': types.SimpleNamespace(Shutdown=Stub),
            'launch.conditions': types.SimpleNamespace(IfCondition=Stub),
            'launch.substitutions': types.SimpleNamespace(LaunchConfiguration=Config, PathJoinSubstitution=Stub),
            'launch_ros.actions': types.SimpleNamespace(Node=Stub),
            'launch_ros.parameter_descriptions': types.SimpleNamespace(ParameterValue=Stub),
            'launch_ros.substitutions': types.SimpleNamespace(FindPackageShare=Stub),
            'ament_index_python.packages': types.SimpleNamespace(get_package_prefix=lambda _: '/glim'),
        }
        path = ROOT / 'src/g1_sim/launch/glim_slam.launch.py'
        with patch.dict(sys.modules, modules), tempfile.TemporaryDirectory() as tmp:
            spec = importlib.util.spec_from_file_location('test_glim_launch', path)
            launch = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(launch)
            context = {'physics_backend': 'cpu', 'run_directory': str(Path(tmp) / 'run')}
            with patch('g1_sim.glim_extrinsics.validate_model_extrinsics'):
                nodes = {n.kwargs['name']: n for n in launch._start(context) if 'name' in n.kwargs}
                self.assertEqual(nodes['g1_glim_cloud_adapter'].kwargs['executable'], 'g1_glim_cloud_adapter')
                self.assertEqual(nodes['glim_ros'].kwargs['package'], 'glim_ros')
                self.assertEqual(nodes['glim_ros'].kwargs['executable'], 'glim_rosnode')
                self.assertEqual(nodes['glim_ros'].kwargs['additional_env']['LD_LIBRARY_PATH'].split(os.pathsep)[0], '/opt/glim-deps/lib')
                self.assertNotIn('additional_env', nodes['g1_sim'].kwargs)
                self.assertEqual(nodes['glim_ros'].kwargs['parameters'][0]['dump_path'], str(Path(tmp) / 'run/dump'))
                sim = nodes['g1_sim'].kwargs['parameters'][0]
                self.assertEqual(sim['fusion_odometry'], 'external')
                self.assertFalse(sim['enable_rgbd'])
                self.assertTrue(sim['enable_sensors'])
                with self.assertRaises(FileExistsError):
                    launch._start(context)
                with patch.dict(sys.modules, {'ament_index_python.packages': types.SimpleNamespace(get_package_prefix=lambda _: (_ for _ in ()).throw(LookupError('missing')))}):
                    with self.assertRaisesRegex(LookupError, 'missing'):
                        launch._start({**context, 'run_directory': str(Path(tmp) / 'absent')})
                    self.assertFalse((Path(tmp) / 'absent').exists())


if __name__ == '__main__':
    unittest.main()
