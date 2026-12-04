"""Execute launch construction with lightweight stubs; ROS not required."""
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch


class Stub:
    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs


class Configuration(Stub):
    def perform(self, context):
        return context[self.args[0]]


def module(**members):
    return types.SimpleNamespace(**members)


class AblationLaunchLogicTest(unittest.TestCase):
    def setUp(self):
        self.modules = {
            'launch': module(LaunchDescription=Stub),
            'launch.actions': module(**{name: Stub for name in ('DeclareLaunchArgument', 'EmitEvent',
                                  'ExecuteProcess', 'LogInfo', 'OpaqueFunction', 'RegisterEventHandler')}),
            'launch.event_handlers': module(OnProcessExit=Stub),
            'launch.conditions': module(IfCondition=Stub),
            'launch.events': module(Shutdown=Stub),
            'launch.substitutions': module(LaunchConfiguration=Configuration, PathJoinSubstitution=Stub),
            'launch_ros.actions': module(Node=Stub),
            'launch_ros.parameter_descriptions': module(ParameterValue=Stub),
            'launch_ros.substitutions': module(FindPackageShare=Stub),
        }
        self.patch = patch.dict(sys.modules, self.modules)
        self.patch.start()
        path = Path(__file__).resolve().parent.parent / 'src/g1_sim/launch/mapping.launch.py'
        spec = importlib.util.spec_from_file_location('test_mapping_launch_module', path)
        self.launch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.launch)
        self.context = {'motion_mode': 'tethered_test', 'multi_lidar': 'true',
                        'sensor_fusion': 'true', 'evaluate_fusion': 'true',
                        'fusion_ablation': 'true', 'fixture_profile': 'straight',
                        'imu_noise_profile': 'none', 'imu_noise_seed': '17', 'database_path': '',
                        'fusion_recording_path': ''}

    def tearDown(self):
        self.patch.stop()

    def test_independent_inputs_and_single_tf_authority(self):
        actions = self.launch._start_nodes(self.context)
        nodes = {a.kwargs['name']: a for a in actions if 'package' in a.kwargs}
        self.assertEqual(nodes['g1_sim'].kwargs['parameters'][0]['fusion_ablation'], True)
        self.assertTrue(nodes['g1_sim'].kwargs['parameters'][0]['experiment_startup_barrier'])
        for mode in ('depth_only', 'lidar_only'):
            n = nodes[f'g1_{mode}_icp'].kwargs
            self.assertFalse(n['parameters'][0]['publish_tf'])
            self.assertIn(('scan_cloud', f'/g1/ablation/{mode}/geometry'), n['remappings'])
            self.assertIn(('odom', f'/g1/ablation/{mode}/odometry'), n['remappings'])
        gate = nodes['g1_attitude_gate'].kwargs
        self.assertEqual(gate['parameters'][0]['delay_seconds'], 1.0)
        delayed = nodes['g1_delayed_attitude_ekf'].kwargs['parameters'][0]
        self.assertFalse(delayed['publish_tf'])
        self.assertEqual(delayed['imu0'], '/g1/fusion/imu')
        self.assertEqual(delayed['imu1'], '/g1/ablation/delayed_attitude/imu')
        self.assertEqual(delayed['imu0_config'][3:6], [False, False, False])
        self.assertEqual(delayed['imu1_config'][3:6], [True, True, False])
        self.assertFalse(any(delayed['imu1_config'][6:]))
        self.assertTrue(delayed['imu0_remove_gravitational_acceleration'])
        no_imu = nodes['g1_no_imu_ekf'].kwargs['parameters'][0]
        no_attitude = nodes['g1_no_imu_attitude_ekf'].kwargs['parameters'][0]
        primary = nodes['g1_fusion_ekf'].kwargs['parameters'][0]
        self.assertTrue(primary['publish_tf'])
        self.assertFalse(no_imu['publish_tf'])
        self.assertFalse(no_attitude['publish_tf'])
        self.assertNotIn('imu0', no_imu)
        self.assertEqual(no_imu['odom0'], primary['odom0'])
        self.assertEqual(no_attitude['odom0'], primary['odom0'])
        self.assertEqual(no_attitude['imu0_config'][3:6], [False, False, False])
        self.assertEqual(no_attitude['imu0_config'][9:15], [True] * 6)
        self.assertTrue(no_attitude['imu0_remove_gravitational_acceleration'])
        evaluator = next(a for a in actions if a.kwargs.get('name') == 'g1_fusion_evaluation')
        self.assertIn('--ablation', evaluator.kwargs['cmd'])
        self.assertIn('--require-startup-ready', evaluator.kwargs['cmd'])

    def test_recording_is_opt_in_and_requires_ablation(self):
        context = {**self.context, 'fusion_recording_path': '/data/test.sqlite'}
        actions = self.launch._start_nodes(context)
        sim = next(a for a in actions if a.kwargs.get('name') == 'g1_sim')
        self.assertTrue(sim.kwargs['parameters'][0]['experiment_recording'])
        recorder = next(a for a in actions if a.kwargs.get('name') == 'g1_fusion_recorder')
        self.assertIn('/data/test.sqlite', recorder.kwargs['cmd'])
        with self.assertRaisesRegex(ValueError, 'fusion_recording_path'):
            self.launch._start_nodes({**context, 'fusion_ablation': 'false'})

    def test_replay_ekfs_share_inputs_but_do_not_publish_tf(self):
        path = Path(__file__).resolve().parent.parent / 'src/g1_sim/launch/fusion_replay.launch.py'
        spec = importlib.util.spec_from_file_location('test_fusion_replay_launch_module', path)
        replay = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(replay)
        actions = replay._nodes({'recording_path': '/data/input.sqlite', 'report_path': '/data/output.json', 'debug_directory': ''})
        nodes = {a.kwargs['name']: a for a in actions if a.kwargs.get('package')}
        self.assertEqual(len(nodes), 4)
        for mode in ('baseline', 'no_imu', 'no_attitude', 'delayed'):
            params = nodes['g1_replay_' + mode].kwargs['parameters'][0]
            self.assertFalse(params['publish_tf'])
            self.assertEqual(params['odom0'], f'/g1/replay/{mode}/icp')
            self.assertEqual('imu0' in params, mode != 'no_imu')
        self.assertEqual(nodes['g1_replay_baseline'].kwargs['parameters'][0]['imu0_config'][3:6], [True, True, False])
        self.assertEqual(nodes['g1_replay_delayed'].kwargs['parameters'][0]['imu1'], '/g1/replay/delayed/attitude')
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            directory = str(Path(root) / 'new-debug')
            actions = replay._nodes({'recording_path': '/data/input.sqlite', 'report_path': '/data/output.json',
                                     'debug_directory': directory})
            nodes = {a.kwargs['name']: a for a in actions if a.kwargs.get('package')}
            self.assertTrue(nodes['g1_replay_baseline'].kwargs['parameters'][0]['debug'])
            self.assertTrue(nodes['g1_replay_baseline'].kwargs['parameters'][0]['debug_out_file'].endswith('baseline.log'))
            with self.assertRaises(FileExistsError):
                replay._nodes({'recording_path': '/data/input.sqlite', 'report_path': '/data/output.json',
                               'debug_directory': directory})

    def test_regular_fusion_does_not_wait_for_ablation_graph(self):
        context = {**self.context, 'fusion_ablation': 'false'}
        actions = self.launch._start_nodes(context)
        sim = next(a for a in actions if a.kwargs.get('name') == 'g1_sim')
        self.assertFalse(sim.kwargs['parameters'][0]['experiment_startup_barrier'])
        evaluator = next(a for a in actions if a.kwargs.get('name') == 'g1_fusion_evaluation')
        self.assertNotIn('--require-startup-ready', evaluator.kwargs['cmd'])

    def test_experiment_profiles_and_seed_reach_simulator(self):
        context = {**self.context, 'fixture_profile': 'varied', 'imu_noise_profile': 'moderate', 'imu_noise_seed': '19'}
        actions = self.launch._start_nodes(context)
        node = next(a for a in actions if a.kwargs.get('name') == 'g1_sim')
        params = node.kwargs['parameters'][0]
        self.assertEqual(params['fixture_profile'], 'varied')
        self.assertEqual(params['imu_noise_profile'], 'moderate')
        self.assertEqual(params['imu_noise_seed'], 19)
        for invalid in ('-1', '4294967296', 'not-an-integer'):
            with self.assertRaisesRegex(ValueError, 'imu_noise_seed'):
                self.launch._start_nodes({**context, 'imu_noise_seed': invalid})

    def test_ablation_rejects_non_comparable_configuration(self):
        for name, value in [('evaluate_fusion', 'false'), ('sensor_fusion', 'false'),
                            ('motion_mode', 'physics')]:
            with self.subTest(name=name):
                context = {**self.context, name: value}
                with self.assertRaisesRegex(ValueError, 'fusion_ablation'):
                    self.launch._start_nodes(context)
