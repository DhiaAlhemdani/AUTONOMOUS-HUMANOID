"""Contract checks for the upstream GLIM adapter, no ROS or GLIM required."""
import importlib.util
import json
import os
import subprocess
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

    def test_gpu_profile_uses_cuda_odometry_and_global_registration(self):
        global_config = json.loads((ROOT / 'src/g1_sim/glim_gpu_config/config.json').read_text())['global']
        self.assertEqual(global_config['config_odometry'], 'config_odometry_gpu.json')
        self.assertEqual(global_config['config_sub_mapping'], 'config_sub_mapping_gpu.json')
        self.assertEqual(global_config['config_global_mapping'], 'config_global_mapping_gpu.json')
        self.assertEqual(load_config('config_odometry_gpu.json')['odometry_estimation']['so_name'], 'libodometry_estimation_gpu.so')
        self.assertEqual(load_config('config_sub_mapping_gpu.json')['sub_mapping']['registration_error_factor_type'], 'VGICP_GPU')
        submap = load_config('config_sub_mapping_gpu.json')['sub_mapping']
        self.assertEqual(submap['keyframe_update_strategy'], 'DISPLACEMENT')
        self.assertEqual(submap['max_num_keyframes'], 3)
        self.assertEqual(submap['keyframe_update_interval_trans'], 0.15)
        self.assertEqual(submap['keyframe_update_interval_rot'], 0.25)
        self.assertEqual(load_config('config_global_mapping_gpu.json')['global_mapping']['registration_error_factor_type'], 'VGICP_GPU')

    def test_gpu_image_builds_all_cuda_components(self):
        docker = (ROOT / 'docker/Dockerfile.glim-gpu').read_text()
        self.assertIn('nvidia/cuda:12.6.3-devel-ubuntu24.04', docker)
        self.assertGreaterEqual(docker.count('-DBUILD_WITH_CUDA=ON'), 2)
        self.assertIn('BUILD_GTSAM_POINTS_GPU', docker)
        self.assertIn('libodometry_estimation_gpu.so', docker)
        self.assertIn('g1_glim_gpu_probe', docker)
        self.assertIn('GLIM_CUDA_ARCHITECTURES=75', docker)
        self.assertIn('GTSAM_DIR=/opt/glim-deps/lib/cmake/GTSAM', docker)

    def test_overlay_images_refresh_simulator_runtime_modules(self):
        for name in ('Dockerfile.glim', 'Dockerfile.glim-gpu'):
            docker = (ROOT / 'docker' / name).read_text()
            self.assertIn('COPY src/g1_sim/g1_sim/locomotion.py src/g1_sim/g1_sim/control_panel.py', docker)
            self.assertIn('/workspace/install/lib/python*/site-packages/g1_sim', docker)
            self.assertIn('assert len(p)==1', docker)

    def test_pinned_simulated_imu_mount(self):
        model = os.environ.get('G1_MODEL_PATH')
        if not model:
            self.skipTest('Set G1_MODEL_PATH to the pinned Menagerie scene')
        validate_model_extrinsics(model)

    def test_launch_requires_upstream_and_a_fresh_directory(self):
        modules = {
            'launch': types.SimpleNamespace(LaunchDescription=Stub),
            'launch.actions': types.SimpleNamespace(DeclareLaunchArgument=Stub, ExecuteProcess=Stub, OpaqueFunction=Stub, RegisterEventHandler=Stub, EmitEvent=Stub),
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
            context = {'physics_backend': 'cpu', 'cuda_graph': 'false', 'glim_backend': 'cpu', 'run_directory': str(Path(tmp) / 'run')}
            with patch('g1_sim.glim_extrinsics.validate_model_extrinsics'):
                nodes = {n.kwargs['name']: n for n in launch._start(context) if 'name' in n.kwargs}
                self.assertEqual(nodes['g1_glim_cloud_adapter'].kwargs['executable'], 'g1_glim_cloud_adapter')
                self.assertEqual(nodes['glim_ros'].kwargs['package'], 'glim_ros')
                self.assertEqual(nodes['glim_ros'].kwargs['executable'], 'glim_rosnode')
                debug = nodes['glim_ros'].kwargs['parameters'][0]['debug']
                self.assertEqual(debug.args[0].args[0], 'glim_debug')
                self.assertIs(debug.kwargs['value_type'], bool)
                self.assertEqual(nodes['glim_ros'].kwargs['additional_env']['LD_LIBRARY_PATH'].split(os.pathsep)[0], '/opt/glim-deps/lib')
                self.assertNotIn('additional_env', nodes['g1_sim'].kwargs)
                self.assertEqual(nodes['glim_ros'].kwargs['parameters'][0]['dump_path'], str(Path(tmp) / 'run/dump'))
                sim = nodes['g1_sim'].kwargs['parameters'][0]
                self.assertEqual(sim['fusion_odometry'], 'external')
                self.assertEqual(sim['feature_rich_fixture'].args[0].args[0], 'feature_rich_fixture')
                self.assertIs(sim['feature_rich_fixture'].kwargs['value_type'], bool)
                self.assertEqual(sim['cuda_graph'].args[0].args[0], 'cuda_graph')
                self.assertIs(sim['cuda_graph'].kwargs['value_type'], bool)
                for name, value_type in (('performance_logging', bool), ('physics_profiling', bool), ('viewer_max_fps', float)):
                    self.assertEqual(sim[name].args[0].args[0], name)
                    self.assertIs(sim[name].kwargs['value_type'], value_type)
                declarations = {a.args[0]: a for a in launch.generate_launch_description().args[0]
                                if a.args and isinstance(a.args[0], str)}
                self.assertEqual(declarations['performance_logging'].kwargs['default_value'], 'true')
                self.assertEqual(declarations['physics_profiling'].kwargs['default_value'], 'false')
                self.assertEqual(declarations['viewer_max_fps'].kwargs['default_value'], '0.0')
                self.assertFalse(sim['enable_rgbd'])
                self.assertTrue(sim['enable_sensors'])
                with self.assertRaises(FileExistsError):
                    launch._start(context)
                with patch.dict(sys.modules, {'ament_index_python.packages': types.SimpleNamespace(get_package_prefix=lambda _: (_ for _ in ()).throw(LookupError('missing')))}):
                    with self.assertRaisesRegex(LookupError, 'missing'):
                        launch._start({**context, 'run_directory': str(Path(tmp) / 'absent')})
                    self.assertFalse((Path(tmp) / 'absent').exists())
                bad_graph = {**context, 'cuda_graph': 'true', 'run_directory': str(Path(tmp) / 'bad-graph')}
                with self.assertRaisesRegex(ValueError, 'requires warp_cuda'):
                    launch._start(bad_graph)
                self.assertFalse((Path(tmp) / 'bad-graph').exists())
                graph_context = {**context, 'cuda_graph': 'true', 'physics_backend': 'warp_cuda',
                                 'run_directory': str(Path(tmp) / 'graph')}
                graph_nodes = {n.kwargs['name']: n for n in launch._start(graph_context) if 'name' in n.kwargs}
                self.assertEqual(graph_nodes['g1_sim'].kwargs['parameters'][0]['physics_backend'], 'warp_cuda')
                self.assertEqual(graph_nodes['g1_sim'].kwargs['parameters'][0]['cuda_graph'].args[0].perform(graph_context), 'true')
                gpu_context = {**context, 'glim_backend': 'gpu', 'run_directory': str(Path(tmp) / 'gpu')}
                with patch('os.path.isfile', return_value=False):
                    with self.assertRaisesRegex(RuntimeError, 'GPU GLIM module not found'):
                        launch._start(gpu_context)
                    self.assertFalse((Path(tmp) / 'gpu').exists())
                with patch('os.path.isfile', return_value=True), patch('subprocess.run', side_effect=subprocess.CalledProcessError(1, 'probe', stderr='no device')):
                    with self.assertRaisesRegex(RuntimeError, 'no device'):
                        launch._start(gpu_context)
                    self.assertFalse((Path(tmp) / 'gpu').exists())
                with patch('os.path.isfile', return_value=True), patch('subprocess.run', return_value=types.SimpleNamespace(stdout='G1_GLIM_CUDA_PROBE kernel=ok')) as probe:
                    gpu_nodes = {n.kwargs['name']: n for n in launch._start(gpu_context) if 'name' in n.kwargs}
                    gpu_params = gpu_nodes['glim_ros'].kwargs['parameters'][0]
                    self.assertIn('glim_gpu_config', gpu_params['config_path'].args[0])
                    self.assertIn('/usr/local/cuda/lib64', gpu_nodes['glim_ros'].kwargs['additional_env']['LD_LIBRARY_PATH'])
                    self.assertEqual(probe.call_args.args[0], ['/usr/local/bin/g1_glim_gpu_probe'])
                    combined_context = {**gpu_context, 'cuda_graph': 'true', 'physics_backend': 'warp_cuda',
                                        'run_directory': str(Path(tmp) / 'gpu-graph')}
                    combined = {n.kwargs['name']: n for n in launch._start(combined_context) if 'name' in n.kwargs}
                    self.assertEqual(combined['g1_sim'].kwargs['parameters'][0]['cuda_graph'].args[0].perform(combined_context), 'true')
                    self.assertIn('glim_gpu_config', combined['glim_ros'].kwargs['parameters'][0]['config_path'].args[0])


if __name__ == '__main__':
    unittest.main()
