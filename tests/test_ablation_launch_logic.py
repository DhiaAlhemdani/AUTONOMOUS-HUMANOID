"""Execute launch construction with lightweight stubs; ROS not required."""
import importlib.util
import os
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
            'launch.actions': module(**{name: Stub for name in ('DeclareLaunchArgument', 'IncludeLaunchDescription', 'EmitEvent',
                                  'ExecuteProcess', 'LogInfo', 'OpaqueFunction', 'RegisterEventHandler')}),
            'launch.event_handlers': module(OnProcessExit=Stub),
            'launch.launch_description_sources': module(PythonLaunchDescriptionSource=Stub),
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
        self.context = {'motion_mode': 'tethered_test', 'physics_backend': 'cpu', 'locomotion': 'false', 'multi_lidar': 'true',
                        'sensor_fusion': 'true', 'evaluate_fusion': 'true',
                        'fusion_ablation': 'true', 'fixture_profile': 'straight',
                        'imu_noise_profile': 'none', 'imu_noise_seed': '17', 'database_path': '',
                        'fusion_recording_path': '', 'fusion_recording_duration': '27.0', 'fusion_odometry': 'fused', 'slam_mode': 'off',
                        'kiss_registration_diagnostics': 'false', 'kiss_record_scans': 'false', 'rgbd': 'auto',
                        'slam_directory': '', 'localization_map': '', 'slam_start': 'origin', 'evaluate_slam': 'false',
                        'rviz_software': 'false'}

    def tearDown(self):
        self.patch.stop()

    def test_independent_inputs_and_single_tf_authority(self):
        actions = self.launch._start_nodes(self.context)
        nodes = {a.kwargs['name']: a for a in actions if 'package' in a.kwargs}
        self.assertEqual(nodes['g1_sim'].kwargs['parameters'][0]['fusion_ablation'], True)
        self.assertTrue(nodes['g1_sim'].kwargs['parameters'][0]['enable_rgbd'])
        with self.assertRaisesRegex(ValueError, 'RGB-D'):
            self.launch._start_nodes({**self.context, 'rgbd': 'false'})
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

    def test_locomotion_panel_launch_uses_explicit_backend(self):
        path = Path(__file__).resolve().parents[1] / 'src/g1_sim/launch/locomotion_panel.launch.py'
        spec = importlib.util.spec_from_file_location('locomotion_panel_launch_test', path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with patch.dict(os.environ, {'G1_PHYSICS_BACKEND': 'warp_cuda'}, clear=True):
            actions = mod.generate_launch_description().args[0]
        default = next(a for a in actions if a.args and a.args[0] == 'physics_backend')
        self.assertEqual(default.kwargs['default_value'], 'warp_cuda')
        sim = next(a for a in actions if a.kwargs.get('executable') == 'g1_sim')
        self.assertTrue(sim.kwargs['parameters'][0]['locomotion'])
        self.assertEqual(sim.kwargs['parameters'][0]['physics_backend'].args[0], 'physics_backend')
        self.assertTrue(any(a.kwargs.get('executable') == 'g1_control_panel' for a in actions))

    def test_mapping_default_follows_image_environment(self):
        for environment, expected in [({}, 'cpu'), ({'G1_PHYSICS_BACKEND': 'warp_cuda'}, 'warp_cuda')]:
            with patch.dict(os.environ, environment, clear=True):
                description = self.launch.generate_launch_description()
            declaration = next(a for a in description.args[0] if a.args and a.args[0] == 'physics_backend')
            self.assertEqual(declaration.kwargs['default_value'], expected)

    def test_gpu_backend_is_not_used_for_tethered_or_sweep_modes(self):
        with self.assertRaisesRegex(ValueError, 'GPU physics requires physics'):
            self.launch._start_nodes({**self.context, 'physics_backend': 'warp_cuda'})
        context = {**self.context, 'motion_mode': 'physics', 'fusion_ablation': 'false',
                   'evaluate_fusion': 'false', 'sensor_fusion': 'false', 'multi_lidar': 'false',
                   'physics_backend': 'warp_cuda'}
        actions = self.launch._start_nodes(context)
        sim = next(a for a in actions if a.kwargs.get('name') == 'g1_sim')
        self.assertEqual(sim.kwargs['parameters'][0]['physics_backend'], 'warp_cuda')

    def test_walking_slam_launch_uses_untethered_gpu_icp_and_no_truth_markers(self):
        path = Path(__file__).resolve().parent.parent / 'src/g1_sim/launch/walking_slam.launch.py'
        spec = importlib.util.spec_from_file_location('test_walking_slam_launch_module', path)
        walking = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(walking)
        description = walking.generate_launch_description()
        kiss_context = {'odometry_backend': 'kiss', 'icp_lidar_comparison': 'false', 'icp_guess_smoothing': '0.0',
                        'kiss_registration_diagnostics': 'false', 'kiss_record_scans': 'false'}
        self.assertEqual(walking._validate_odometry(kiss_context), [])
        self.assertEqual(walking._validate_odometry({**kiss_context, 'kiss_registration_diagnostics': 'true'}), [])
        with self.assertRaises(ValueError):
            walking._validate_odometry({**kiss_context, 'odometry_backend': 'icp', 'kiss_registration_diagnostics': 'true'})
        for opts in ({'icp_lidar_comparison': 'true'}, {'icp_guess_smoothing': '0.5'}):
            with self.assertRaises(ValueError):
                walking._validate_odometry({**kiss_context, **opts})
        eval_arg = next(a for a in description.args[0] if a.args and a.args[0] == 'icp_evaluate')
        self.assertEqual(eval_arg.kwargs['default_value'], 'false')
        evaluator = next(a for a in description.args[0] if a.kwargs.get('executable') == 'g1_evaluate_walking_icp')
        self.assertEqual(evaluator.kwargs['condition'].args[0].args[0], 'icp_evaluate')
        self.assertEqual(evaluator.kwargs['arguments'][1].args[0], 'icp_lidar_comparison')
        lidar_control = next(a for a in description.args[0] if a.kwargs.get('name') == 'g1_lidar_only_odometry')
        self.assertFalse(lidar_control.kwargs['parameters'][0]['publish_tf'])
        self.assertTrue(lidar_control.kwargs['parameters'][0]['publish_null_when_lost'])
        self.assertEqual(lidar_control.kwargs['namespace'], '/g1/evaluation/lidar_icp')
        self.assertIn(('scan_cloud', '/g1/lidar/combined'), lidar_control.kwargs['remappings'])
        self.assertIn(('odom', '/g1/evaluation/lidar_icp_odom'), lidar_control.kwargs['remappings'])
        self.assertEqual(lidar_control.kwargs['parameters'][0]['Odom/GuessSmoothingDelay'].args[0].args[0], 'icp_guess_smoothing')
        include = description.args[0][-1]
        args = dict(include.kwargs['launch_arguments'])
        self.assertEqual(args['robot_visuals'].args[0], 'map_viewer')
        self.assertEqual(args['fusion_odometry'].args[0], 'odometry_backend')
        self.assertEqual(args['kiss_registration_diagnostics'].args[0], 'kiss_registration_diagnostics')
        self.assertEqual(args['viewer_max_fps'].args[0], 'viewer_max_fps')
        self.assertEqual(args['performance_logging'].args[0], 'performance_logging')
        self.assertEqual(args['physics_profiling'].args[0], 'physics_profiling')
        self.assertEqual(args['icp_motion_guess'].args[0], 'icp_motion_guess')
        self.assertEqual(args['icp_guess_smoothing'].args[0], 'icp_guess_smoothing')
        smooth_arg = next(a for a in description.args[0] if a.args and a.args[0] == 'icp_guess_smoothing')
        self.assertEqual(smooth_arg.kwargs['default_value'], '0.0')
        self.assertEqual(smooth_arg.kwargs['choices'], ['0.0', '0.5'])
        guess_arg = next(a for a in description.args[0] if a.args and a.args[0] == 'icp_motion_guess')
        self.assertEqual(guess_arg.kwargs['choices'], ['true'])
        profile_arg = next(a for a in description.args[0] if a.args and a.args[0] == 'physics_profiling')
        self.assertEqual(profile_arg.kwargs['default_value'], 'false')
        fps_arg = next(a for a in description.args[0] if a.args and a.args[0] == 'viewer_max_fps')
        self.assertEqual(fps_arg.kwargs['default_value'], '30.0')
        perf_arg = next(a for a in description.args[0] if a.args and a.args[0] == 'performance_logging')
        self.assertEqual(perf_arg.kwargs['default_value'], 'true')
        panel = next(a for a in description.args[0] if a.kwargs.get('executable') == 'g1_control_panel')
        self.assertEqual(panel.kwargs['condition'].args[0].args[0], 'control_panel')
        display_node = next(a for a in description.args[0] if a.kwargs.get('executable') == 'g1_grid_visualization')
        self.assertEqual(display_node.kwargs['condition'].args[0].args[0], 'map_viewer')
        self.assertEqual(display_node.kwargs['parameters'][0]['assumed_floor_z_in_map'].args[0].args[0], 'visual_floor_z')
        floor_arg = next(a for a in description.args[0] if a.args and a.args[0] == 'visual_floor_z')
        self.assertEqual(floor_arg.kwargs['default_value'], '-0.834')
        declaration = next(a for a in description.args[0] if a.args and a.args[0] == 'rviz_software')
        self.assertEqual(declaration.kwargs['default_value'], 'true')
        self.assertEqual(args['rviz_software'].args[0], 'rviz_software')
        for key, value in {'motion_mode': 'physics', 'locomotion': 'true', 'sensor_fusion': 'true',
                           'multi_lidar': 'true', 'slam_mode': 'mapping',
                           'rviz_config': 'walking_slam.rviz', 'fixture_profile': 'straight', 'evaluate_slam': 'false'}.items():
            self.assertEqual(args[key], value)

    def test_walking_slam_mapping_graph_uses_sensor_icp_not_ground_truth(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            base = {**self.context, 'physics_backend': 'warp_cuda', 'motion_mode': 'physics',
                    'locomotion': 'true', 'fusion_ablation': 'false', 'evaluate_fusion': 'false',
                    'slam_mode': 'mapping', 'fixture_profile': 'straight', 'fusion_odometry': 'icp',
                    'slam_directory': str(Path(tmp) / 'new')}
            actions = self.launch._start_nodes(base)
            nodes = {a.kwargs['name']: a for a in actions if a.kwargs.get('package')}
            sim_params = nodes['g1_sim'].kwargs['parameters'][0]
            self.assertEqual(sim_params['physics_backend'], 'warp_cuda')
            self.assertTrue(sim_params['locomotion'])
            self.assertTrue(sim_params['sensor_fusion'])
            self.assertTrue(sim_params['slam_landmarks'])
            self.assertEqual(sim_params['motion_mode'], 'physics')
            self.assertTrue(nodes['g1_geometry_odometry'].kwargs['parameters'][0]['publish_tf'])
            self.assertTrue(nodes['g1_geometry_odometry'].kwargs['parameters'][0]['publish_null_when_lost'])
            self.assertEqual(nodes['g1_geometry_odometry'].kwargs['parameters'][0]['Odom/GuessMotion'].args[0].args[0], 'icp_motion_guess')
            self.assertEqual(nodes['g1_geometry_odometry'].kwargs['parameters'][0]['Odom/GuessSmoothingDelay'].args[0].args[0], 'icp_guess_smoothing')
            self.assertIn(('scan_cloud', '/g1/fusion/geometry'), nodes['g1_geometry_odometry'].kwargs['remappings'])
            self.assertNotIn('g1_fusion_ekf', nodes)
            mapper = nodes['rtabmap'].kwargs
            self.assertEqual(mapper['parameters'][0]['frame_id'], 'g1_tracking_link')
            self.assertEqual(mapper['parameters'][0]['Grid/RayTracing'].args[0], 'false')
            self.assertFalse(any('ground_truth' in str(v) for v in mapper['remappings']))
            self.assertIn('g1_slam_monitor', nodes)
            self.assertNotIn('LIBGL_ALWAYS_SOFTWARE', nodes['g1_map_viewer'].kwargs['additional_env'])
            software_run = {**base, 'rviz_software': 'true', 'slam_directory': str(Path(tmp) / 'software')}
            software_nodes = {a.kwargs['name']: a for a in self.launch._start_nodes(software_run) if a.kwargs.get('package')}
            env = software_nodes['g1_map_viewer'].kwargs['additional_env']
            self.assertEqual(env['LIBGL_ALWAYS_SOFTWARE'], '1')
            self.assertEqual(env['__GLX_VENDOR_LIBRARY_NAME'], 'mesa')
            self.assertNotIn('additional_env', software_nodes['g1_sim'].kwargs)
            self.assertEqual(software_nodes['g1_sim'].kwargs['parameters'][0]['physics_backend'], 'warp_cuda')
            for updates in [{'locomotion': 'false'}, {'slam_start': 'offset'}, {'evaluate_slam': 'true'},
                            {'fusion_odometry': 'fused'}, {'fixture_profile': 'loop'},
                            {'multi_lidar': 'false'}, {'motion_mode': 'tethered_test'}]:
                new = {**base, **updates, 'slam_directory': str(Path(tmp) / ('bad-' + '-'.join(updates.values())))}
                with self.subTest(updates=updates):
                    with self.assertRaises(ValueError):
                        self.launch._start_nodes(new)
                    self.assertFalse(Path(new['slam_directory']).exists())

    def test_kiss_walking_has_single_tf_authority_and_lidar_only_input(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            base = {**self.context, 'physics_backend': 'warp_cuda', 'motion_mode': 'physics',
                    'locomotion': 'true', 'fusion_ablation': 'false', 'evaluate_fusion': 'false',
                    'slam_mode': 'mapping', 'fixture_profile': 'straight', 'fusion_odometry': 'kiss',
                    'slam_directory': str(Path(tmp) / 'kiss')}
            nodes = {a.kwargs['name']: a for a in self.launch._start_nodes(base) if a.kwargs.get('package')}
            self.assertFalse(nodes['g1_sim'].kwargs['parameters'][0]['enable_rgbd'])
            mapper = nodes['rtabmap'].kwargs
            self.assertFalse(mapper['parameters'][0]['subscribe_rgb'])
            self.assertFalse(mapper['parameters'][0]['subscribe_depth'])
            self.assertFalse(mapper['parameters'][0]['subscribe_rgbd'])
            self.assertFalse(mapper['parameters'][0]['subscribe_stereo'])
            self.assertTrue(mapper['parameters'][0]['subscribe_scan_cloud'])
            self.assertEqual(mapper['parameters'][0]['Grid/Sensor'].args[0], '0')
            self.assertEqual(mapper['parameters'][0]['RGBD/CreateOccupancyGrid'].args[0], 'true')
            self.assertEqual(mapper['parameters'][0]['Grid/RayTracing'].args[0], 'false')
            self.assertIn(('scan_cloud', '/g1/fusion/lidar_geometry'), mapper['remappings'])
            self.assertFalse(any('camera' in str(remapping) for remapping in mapper['remappings']))
            restored = {a.kwargs['name']: a for a in self.launch._start_nodes({**base, 'rgbd': 'true', 'slam_directory': str(Path(tmp) / 'restored')}) if a.kwargs.get('package')}
            self.assertTrue(restored['g1_sim'].kwargs['parameters'][0]['enable_rgbd'])
            self.assertTrue(restored['rtabmap'].kwargs['parameters'][0]['subscribe_depth'])
            self.assertEqual(restored['rtabmap'].kwargs['parameters'][0]['Grid/Sensor'].args[0], '2')
            self.assertNotIn('RGBD/CreateOccupancyGrid', restored['rtabmap'].kwargs['parameters'][0])
            self.assertIn(('scan_cloud', '/g1/lidar/combined'), restored['rtabmap'].kwargs['remappings'])
            self.assertNotIn('g1_geometry_odometry', nodes)
            self.assertNotIn('g1_fusion_ekf', nodes)
            kiss = nodes['g1_kiss_odometry'].kwargs
            self.assertTrue(kiss['parameters'][0]['publish_odom_tf'])
            self.assertFalse(kiss['parameters'][0]['data.deskew'])
            self.assertFalse(kiss['parameters'][0]['registration.diagnostics'])
            diag_nodes = {a.kwargs['name']: a for a in self.launch._start_nodes({**base, 'kiss_registration_diagnostics': 'true', 'slam_directory': str(Path(tmp) / 'diag')}) if a.kwargs.get('package')}
            self.assertTrue(diag_nodes['g1_kiss_odometry'].kwargs['parameters'][0]['registration.diagnostics'])
            rec_actions = self.launch._start_nodes({**base, 'kiss_record_scans': 'true', 'slam_directory': str(Path(tmp) / 'recorded')})
            rec = [a for a in rec_actions if a.kwargs.get('name') == 'g1_kiss_recorder']
            self.assertEqual(len(rec), 1)
            self.assertIn(str(Path(tmp) / 'recorded' / 'kiss-scans.sqlite'), rec[0].kwargs['cmd'])
            with self.assertRaisesRegex(ValueError, 'recording'):
                self.launch._start_nodes({**base, 'fusion_odometry': 'icp', 'kiss_record_scans': 'true'})
            self.assertEqual(kiss['parameters'][0]['base_frame'], 'g1_tracking_link')
            self.assertEqual(kiss['parameters'][0]['lidar_odom_frame'], 'odom')
            self.assertIn(('pointcloud_topic', '/g1/fusion/lidar_geometry'), kiss['remappings'])
            self.assertIn(('kiss/odometry', '/g1/fusion/icp_odom'), kiss['remappings'])
            self.assertEqual(nodes['g1_slam_monitor'].kwargs['parameters'][0]['odometry_mode'], 'kiss')
            self.assertFalse(any('ground_truth' in str(v) for v in kiss['remappings']))
            self.assertEqual(nodes['g1_sim'].kwargs['parameters'][0]['fusion_odometry'], 'kiss')
            invalid = {**base, 'slam_mode': 'localization', 'slam_directory': str(Path(tmp) / 'bad')}
            with self.assertRaises(ValueError):
                self.launch._start_nodes(invalid)
            self.assertFalse(Path(invalid['slam_directory']).exists())

    def test_slam_wrapper_disables_truth_based_robot_markers(self):
        path = Path(__file__).resolve().parent.parent / 'src/g1_sim/launch/slam.launch.py'
        spec = importlib.util.spec_from_file_location('test_slam_launch_module', path)
        slam = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(slam)
        description = slam.generate_launch_description()
        include = description.args[0][-1]
        args = dict(include.kwargs['launch_arguments'])
        self.assertEqual(args['robot_visuals'], 'false')
        self.assertEqual(args['motion_mode'], 'tethered_test')
        self.assertEqual(args['sensor_fusion'], 'true')

    def test_slam_mapping_tf_authority_and_validation(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            base = {**self.context, 'fusion_ablation': 'false', 'evaluate_fusion': 'false',
                    'slam_mode': 'mapping', 'fixture_profile': 'loop', 'fusion_odometry': 'icp',
                    'slam_directory': str(Path(tmp) / 'icp')}
            actions = self.launch._start_nodes(base)
            nodes = {a.kwargs['name']: a for a in actions if a.kwargs.get('package')}
            self.assertTrue(nodes['g1_geometry_odometry'].kwargs['parameters'][0]['publish_tf'])
            self.assertNotIn('g1_fusion_ekf', nodes)
            self.assertTrue(nodes['g1_sim'].kwargs['parameters'][0]['slam_landmarks'])
            mapper = nodes['rtabmap'].kwargs['parameters'][0]
            self.assertTrue(mapper['publish_tf'])
            self.assertEqual(mapper['frame_id'], 'g1_tracking_link')
            self.assertEqual(mapper['Mem/IncrementalMemory'].args[0], 'true')
            self.assertEqual(mapper['Grid/RayTracing'].args[0], 'false')
            self.assertEqual(mapper['Reg/Strategy'].args[0], '1')
            self.assertIn('g1_slam_monitor', nodes)
            self.assertFalse(Path(mapper['database_path']).exists())
            actions = self.launch._start_nodes({**base, 'fusion_odometry': 'fused',
                                                'slam_directory': str(Path(tmp) / 'fused')})
            nodes = {a.kwargs['name']: a for a in actions if a.kwargs.get('package')}
            self.assertFalse(nodes['g1_geometry_odometry'].kwargs['parameters'][0]['publish_tf'])
            self.assertTrue(nodes['g1_fusion_ekf'].kwargs['parameters'][0]['publish_tf'])
            invalid_run = Path(tmp) / 'invalid'
            for changes in ({'evaluate_fusion': 'true', 'fusion_odometry': 'fused'},
                            {'multi_lidar': 'false'}, {'motion_mode': 'kinematic_sweep'},
                            {'database_path': '/tmp/existing.db'}):
                with self.assertRaises(ValueError):
                    self.launch._start_nodes({**base, 'slam_directory': str(invalid_run), **changes})
                self.assertFalse(invalid_run.exists())

    def test_slam_evaluation_requires_bound_calibration_and_keeps_truth_separate(self):
        import tempfile
        from g1_sim.slam_evaluation import calibration_from_pair, seal_calibration, write_new_json
        with tempfile.TemporaryDirectory() as tmp:
            source_dir = Path(tmp) / 'map'
            source_dir.mkdir()
            source = source_dir / 'map.db'
            import sqlite3
            with sqlite3.connect(source) as db:
                db.executescript('CREATE TABLE Admin(version TEXT); CREATE TABLE Node(id INTEGER); '
                                 'CREATE TABLE Data(id INTEGER); INSERT INTO Node VALUES (1);')
            context = {**self.context, 'fusion_ablation': 'false', 'evaluate_fusion': 'false',
                       'slam_mode': 'localization', 'fixture_profile': 'loop', 'fusion_odometry': 'icp',
                       'slam_start': 'offset', 'evaluate_slam': 'true',
                       'slam_directory': str(Path(tmp) / 'new'), 'localization_map': str(source)}
            with self.assertRaises(FileNotFoundError):
                self.launch._start_nodes(context)
            self.assertFalse(Path(context['slam_directory']).exists())
            draft = calibration_from_pair(1., ((0, 0, 0), (1, 0, 0, 0)),
                                           ((0, 0, 0), (1, 0, 0, 0)), source)
            write_new_json(source_dir / 'calibration-draft.json', draft)
            seal_calibration(source_dir / 'calibration-draft.json')
            actions = self.launch._start_nodes(context)
            evaluator = next(a for a in actions if a.kwargs.get('name') == 'g1_slam_evaluation')
            self.assertIn('--calibration', evaluator.kwargs['cmd'])
            sim = next(a for a in actions if a.kwargs.get('name') == 'g1_sim')
            self.assertEqual(sim.kwargs['parameters'][0]['slam_start'], 'offset')
            mapper = next(a for a in actions if a.kwargs.get('name') == 'rtabmap')
            self.assertEqual(mapper.kwargs['parameters'][0]['RGBD/OptimizeFromGraphEnd'].args[0], 'false')
            self.assertNotIn('ground_truth', str(mapper.kwargs))
            invalid = {**context, 'slam_mode': 'mapping', 'slam_directory': str(Path(tmp) / 'bad')}
            with self.assertRaisesRegex(ValueError, 'Offset start'):
                self.launch._start_nodes(invalid)
            self.assertFalse(Path(invalid['slam_directory']).exists())

    def test_slam_localization_parameters_and_copy(self):
        import sqlite3
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'source.db'
            with sqlite3.connect(source) as db:
                db.executescript('CREATE TABLE Admin(version TEXT); CREATE TABLE Node(id INTEGER); '
                                 'CREATE TABLE Data(id INTEGER); INSERT INTO Node VALUES (1);')
            context = {**self.context, 'fusion_ablation': 'false', 'evaluate_fusion': 'false',
                       'slam_mode': 'localization', 'fixture_profile': 'loop', 'fusion_odometry': 'icp',
                       'slam_directory': str(Path(tmp) / 'run'), 'localization_map': str(source)}
            actions = self.launch._start_nodes(context)
            mapper = next(a for a in actions if a.kwargs.get('name') == 'rtabmap').kwargs['parameters'][0]
            self.assertEqual(mapper['Mem/IncrementalMemory'].args[0], 'false')
            self.assertEqual(mapper['Mem/InitWMWithAllNodes'].args[0], 'true')
            self.assertEqual(mapper['database_path'], str(Path(tmp) / 'run/map.db'))
            self.assertTrue(Path(mapper['database_path']).exists())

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
