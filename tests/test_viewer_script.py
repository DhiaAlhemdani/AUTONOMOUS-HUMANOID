"""Exercise the host viewer script without starting Docker or an X client."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parent.parent / 'docker/run-viewer.sh'


@unittest.skipUnless(SCRIPT.is_file() and Path('/tmp/.X11-unix').is_dir(),
                     'Host viewer script and X11 socket directory required')
class ViewerScriptTest(unittest.TestCase):
    def run_viewer(self, *args):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            xauth = directory / 'xauth'
            xauth.write_text('''#!/bin/sh
case "$*" in
  "nlist "*) echo '1234567890abcdef' ;;
  *" nmerge "*) cat >/dev/null ;;
  *" list") echo 'test cookie' ;;
esac
''')
            docker = directory / 'docker'
            docker.write_text('''#!/usr/bin/env python3
import json, sys
print(json.dumps(sys.argv[1:]))
''')
            xauth.chmod(0o755)
            docker.chmod(0o755)
            env = {**os.environ, 'DISPLAY': ':0', 'PATH': tmp + ':' + os.environ['PATH']}
            return subprocess.run([str(SCRIPT), *args], env=env, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def test_default_keeps_isolated_ipc(self):
        result = self.run_viewer('--cpu', '--mapping-sweep', '--map-viewer')
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout)
        self.assertNotIn('--ipc=host', args)
        self.assertIn('motion_mode:=kinematic_sweep', args)
        self.assertIn('map_viewer:=true', args)

    def test_slam_flags_and_isolated_run_directory(self):
        result = self.run_viewer('--cpu', '--slam', '--slam-directory', '/data/run1', '--map-viewer')
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout)
        self.assertIn('slam.launch.py', args)
        self.assertIn('run_directory:=/data/run1', args)
        self.assertIn('odometry:=icp', args)
        self.assertIn('g1-rtabmap:/data', args)
        result = self.run_viewer('--cpu', '--slam', '--slam-directory', '/data/run2', '--localize-map',
                                 '/data/run1/map.db', '--slam-odometry', 'fused')
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout)
        self.assertIn('mode:=localization', args)
        self.assertIn('source_map:=/data/run1/map.db', args)
        self.assertIn('odometry:=fused', args)
        result = self.run_viewer('--cpu', '--slam', '--slam-directory', '/data/run3', '--localize-map',
                                 '/data/run1/map.db', '--slam-start', 'offset', '--slam-evaluate')
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout)
        self.assertIn('start:=offset', args)
        self.assertIn('evaluate:=true', args)
        self.assertNotEqual(self.run_viewer('--cpu', '--slam', '--slam-directory', '/data/run4', '--slam-start', 'offset').returncode, 0)
        for opts in [('--slam',), ('--slam', '--slam-directory', 'relative'),
                     ('--slam', '--slam-directory', '/data/a', '--sensor-fusion'),
                     ('--mapping', '--localize-map', '/data/a'),
                     ('--slam', '--slam-directory', '/data/a', '--slam-odometry', 'bad')]:
            self.assertNotEqual(self.run_viewer(*opts).returncode, 0)

    def test_gpu_physics_is_default_and_never_used_for_tethered_modes(self):
        result = self.run_viewer()
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout)
        self.assertIn('--gpus', args)
        self.assertIn('autonomous-humanoid:sim', args)
        self.assertIn('g1-warp-cache:/var/cache/g1-warp', args)
        self.assertIn('physics_backend:=warp_cuda', args)
        self.assertIn('LIBGL_ALWAYS_SOFTWARE=0', args)
        self.assertIn('G1_PHYSICS_BACKEND=warp_cuda', args)
        result = self.run_viewer('--gpu', '--mapping')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('physics_backend:=warp_cuda', json.loads(result.stdout))
        for options in [('--gpu', '--mapping-sweep'), ('--gpu', '--slam', '--slam-directory', '/data/run'),
                        ('--gpu', '--mapping', '--sensor-fusion')]:
            self.assertNotEqual(self.run_viewer(*options).returncode, 0)

    def test_locomotion_is_explicit_gpu_standalone_only(self):
        result = self.run_viewer('--locomotion')
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout)
        self.assertIn('autonomous-humanoid:sim', args)
        self.assertIn('locomotion:=true', args)
        self.assertIn('physics_backend:=warp_cuda', args)
        for options in [('--locomotion', '--mapping'), ('--cpu', '--locomotion', '--slam', '--slam-directory', '/data/run'),
                        ('--cpu', '--locomotion', '--mapping-sweep')]:
            self.assertNotEqual(self.run_viewer(*options).returncode, 0)

    def test_walking_slam_defaults_to_gpu_and_rejects_unsupported_options(self):
        result = self.run_viewer('--walking-slam', '--slam-directory', '/data/walk1', '--map-viewer')
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout)
        self.assertIn('walking_slam.launch.py', args)
        self.assertIn('run_directory:=/data/walk1', args)
        self.assertIn('autonomous-humanoid:sim', args)
        self.assertIn('--gpus', args)
        self.assertIn('physics_backend:=warp_cuda', args)
        self.assertIn('map_viewer:=true', args)
        cpu = self.run_viewer('--cpu', '--walking-slam', '--slam-directory', '/data/walk2')
        self.assertEqual(cpu.returncode, 0, cpu.stderr)
        self.assertIn('physics_backend:=cpu', json.loads(cpu.stdout))
        for options in [('--walking-slam',), ('--walking-slam', '--slam-directory', 'relative'),
                        ('--walking-slam', '--slam-directory', '/data/a', '--localize-map', '/data/m'),
                        ('--walking-slam', '--slam-directory', '/data/a', '--slam-evaluate'),
                        ('--walking-slam', '--slam-directory', '/data/a', '--slam-odometry', 'fused'),
                        ('--walking-slam', '--slam-directory', '/data/a', '--locomotion'),
                        ('--walking-slam', '--slam-directory', '/data/a', '--sensor-fusion')]:
            with self.subTest(options=options):
                self.assertNotEqual(self.run_viewer(*options).returncode, 0)

    def test_walking_slam_control_panel_is_opt_in(self):
        normal = self.run_viewer('--walking-slam', '--slam-directory', '/data/walk1')
        self.assertEqual(normal.returncode, 0, normal.stderr)
        self.assertNotIn('control_panel:=true', json.loads(normal.stdout))
        for backend in ('--cpu', '--gpu'):
            result = self.run_viewer(backend, '--walking-slam', '--slam-directory', '/data/walk2', '--control-panel')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('control_panel:=true', json.loads(result.stdout))
        self.assertNotEqual(self.run_viewer('--control-panel').returncode, 0)
        for backend, expected in (('--cpu', 'cpu'), ('--gpu', 'warp_cuda')):
            standalone = self.run_viewer(backend, '--locomotion', '--control-panel')
            self.assertEqual(standalone.returncode, 0, standalone.stderr)
            args = json.loads(standalone.stdout)
            self.assertIn('locomotion_panel.launch.py', args)
            self.assertIn(f'physics_backend:={expected}', args)
            self.assertNotIn('-p', args)

    def test_cuda_graph_is_explicit_and_forwarded(self):
        for options, argument in [
            (('--cuda-graph',), 'cuda_graph:=true'),
            (('--cuda-graph', '--locomotion', '--control-panel'), 'cuda_graph:=true'),
            (('--cuda-graph', '--walking-slam', '--slam-directory', '/data/walk'), 'cuda_graph:=true'),
            (('--cuda-graph', '--mapping'), 'cuda_graph:=true'),
        ]:
            result = self.run_viewer(*options)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(argument, json.loads(result.stdout))
        result = self.run_viewer('--cpu', '--cuda-graph')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('requires --gpu', result.stderr)

    def test_glim_viewer_sync_cap_is_opt_in_and_validated(self):
        base = ('--glim-slam', '--glim-backend', 'gpu', '--glim-feature-fixture',
                '--slam-directory', '/data/glim')
        result = self.run_viewer(*base)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any(a.startswith('viewer_max_fps:=') for a in json.loads(result.stdout)))
        for value, expected in [('20', '20.0'), ('0', '0.0'), ('030', '30.0'), ('240', '240.0')]:
            result = self.run_viewer(*base, '--viewer-max-fps', value)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('viewer_max_fps:=' + expected, json.loads(result.stdout))
        for value in ('-1', '241', '20.5', 'nan', 'inf', '999999999999999999'):
            result = self.run_viewer(*base, '--viewer-max-fps', value)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('--viewer-max-fps requires', result.stderr)
        self.assertNotEqual(self.run_viewer(*base, '--viewer-max-fps').returncode, 0)
        self.assertNotEqual(self.run_viewer('--viewer-max-fps', '20').returncode, 0)

    def test_physics_profiling_is_opt_in_and_forwarded(self):
        for options in [('--physics-profile',),
                        ('--physics-profile', '--locomotion', '--control-panel'),
                        ('--physics-profile', '--walking-slam', '--slam-directory', '/data/walk'),
                        ('--physics-profile', '--glim-slam', '--glim-backend', 'gpu', '--glim-feature-fixture', '--slam-directory', '/data/glim'),
                        ('--physics-profile', '--mapping')]:
            result = self.run_viewer(*options)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('physics_profiling:=true', json.loads(result.stdout))
        self.assertNotIn('physics_profiling:=true', json.loads(self.run_viewer().stdout))
        result = self.run_viewer('--cpu', '--physics-profile')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('requires --gpu', result.stderr)

    def test_kiss_icp_is_explicit_and_incompatible_with_legacy_diagnostics(self):
        result = self.run_viewer('--walking-slam', '--slam-directory', '/data/kiss', '--kiss-icp', '--icp-evaluate')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('odometry_backend:=kiss', json.loads(result.stdout))
        self.assertIn('icp_evaluate:=true', json.loads(result.stdout))
        for opts in [('--kiss-icp',), ('--walking-slam', '--slam-directory', '/data/kiss', '--kiss-icp', '--icp-smooth-guess'),
                     ('--walking-slam', '--slam-directory', '/data/kiss', '--kiss-icp', '--icp-lidar-comparison')]:
            self.assertNotEqual(self.run_viewer(*opts).returncode, 0)

    def test_kiss_recording_is_opt_in_and_requires_kiss(self):
        default = self.run_viewer('--walking-slam', '--slam-directory', '/data/run', '--kiss-icp')
        self.assertEqual(default.returncode, 0, default.stderr)
        self.assertNotIn('kiss_record_scans:=true', json.loads(default.stdout))
        recorded = self.run_viewer('--walking-slam', '--slam-directory', '/data/run', '--kiss-icp', '--kiss-record-scans')
        self.assertEqual(recorded.returncode, 0, recorded.stderr)
        self.assertIn('kiss_record_scans:=true', json.loads(recorded.stdout))
        self.assertNotEqual(self.run_viewer('--walking-slam', '--slam-directory', '/data/run', '--kiss-record-scans').returncode, 0)

    def test_kiss_registration_diagnostics_are_explicit_and_walking_kiss_only(self):
        base = ('--walking-slam', '--slam-directory', '/data/kiss')
        default = self.run_viewer(*base, '--kiss-icp')
        self.assertNotIn('kiss_registration_diagnostics:=true', json.loads(default.stdout))
        result = self.run_viewer(*base, '--kiss-icp', '--kiss-registration-diagnostics')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('kiss_registration_diagnostics:=true', json.loads(result.stdout))
        self.assertNotEqual(self.run_viewer('--kiss-registration-diagnostics').returncode, 0)
        self.assertNotEqual(self.run_viewer(*base, '--kiss-registration-diagnostics').returncode, 0)

    def test_icp_lidar_comparison_is_opt_in_and_enables_evaluator(self):
        normal = self.run_viewer('--walking-slam', '--slam-directory', '/data/walk')
        self.assertNotIn('icp_lidar_comparison:=true', json.loads(normal.stdout))
        result = self.run_viewer('--walking-slam', '--slam-directory', '/data/walk2', '--icp-lidar-comparison')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('icp_lidar_comparison:=true', json.loads(result.stdout))
        self.assertIn('icp_evaluate:=true', json.loads(result.stdout))
        self.assertNotEqual(self.run_viewer('--icp-lidar-comparison').returncode, 0)

    def test_icp_evaluation_is_explicit_walking_only(self):
        normal = self.run_viewer('--walking-slam', '--slam-directory', '/data/walk')
        self.assertNotIn('icp_evaluate:=true', json.loads(normal.stdout))
        result = self.run_viewer('--walking-slam', '--slam-directory', '/data/walk2', '--icp-evaluate')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('icp_evaluate:=true', json.loads(result.stdout))
        invalid = self.run_viewer('--icp-evaluate')
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn('requires --walking-slam', invalid.stderr)

    def test_icp_guess_smoothing_is_explicit_walking_only(self):
        normal = self.run_viewer('--walking-slam', '--slam-directory', '/data/walk')
        self.assertEqual(normal.returncode, 0, normal.stderr)
        self.assertNotIn('icp_guess_smoothing:=0.5', json.loads(normal.stdout))
        result = self.run_viewer('--walking-slam', '--slam-directory', '/data/walk2', '--icp-smooth-guess')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('icp_guess_smoothing:=0.5', json.loads(result.stdout))
        invalid = self.run_viewer('--icp-smooth-guess')
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn('requires --walking-slam', invalid.stderr)

    def test_unsafe_icp_no_motion_guess_is_rejected(self):
        normal = self.run_viewer('--walking-slam', '--slam-directory', '/data/walk')
        self.assertEqual(normal.returncode, 0, normal.stderr)
        self.assertNotIn('icp_motion_guess:=false', json.loads(normal.stdout))
        result = self.run_viewer('--walking-slam', '--slam-directory', '/data/walk2', '--icp-no-motion-guess')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('null guess', result.stderr)

    def test_cpu_fallback_is_explicit_and_conflicting_flags_fail(self):
        result = self.run_viewer('--cpu')
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout)
        self.assertIn('autonomous-humanoid:sim', args)
        self.assertIn('G1_PHYSICS_BACKEND=cpu', args)
        self.assertNotIn('--gpus', args)
        self.assertNotIn('physics_backend:=warp_cuda', args)
        self.assertIn('LIBGL_ALWAYS_SOFTWARE=1', args)
        for options in [('--cpu', '--gpu'), ('--gpu', '--cpu'), ('--mapping-sweep',),
                        ('--slam', '--slam-directory', '/data/run'), ('--mapping', '--sensor-fusion')]:
            result = self.run_viewer(*options)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('--cpu', result.stderr)

    def test_all_cpu_viewer_modes_use_same_image_without_gpu(self):
        scenarios = [('--cpu',), ('--cpu', '--locomotion', '--control-panel'),
                     ('--cpu', '--mapping'), ('--cpu', '--mapping-sweep'),
                     ('--cpu', '--slam', '--slam-directory', '/data/test'),
                     ('--cpu', '--walking-slam', '--slam-directory', '/data/test')]
        for scenario in scenarios:
            with self.subTest(scenario=scenario):
                result = self.run_viewer(*scenario)
                self.assertEqual(result.returncode, 0, result.stderr)
                args = json.loads(result.stdout)
                self.assertIn('autonomous-humanoid:sim', args)
                self.assertIn('G1_PHYSICS_BACKEND=cpu', args)
                self.assertNotIn('--gpus', args)
                self.assertNotIn('physics_backend:=warp_cuda', args)

    def test_host_ipc_is_opt_in(self):
        result = self.run_viewer('--cpu', '--host-ipc', '--mapping-sweep', '--map-viewer')
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout)
        self.assertEqual(args.count('--ipc=host'), 1)
        self.assertIn('motion_mode:=kinematic_sweep', args)
        self.assertIn('map_viewer:=true', args)
        self.assertIn('reduces container isolation', result.stderr)

    def test_multi_lidar_is_forwarded(self):
        result = self.run_viewer('--cpu', '--mapping-sweep', '--multi-lidar')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('multi_lidar:=true', json.loads(result.stdout))

    def test_fusion_uses_tethered_physics_and_enables_lidars(self):
        result = self.run_viewer('--cpu', '--mapping', '--sensor-fusion')
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout)
        self.assertIn('multi_lidar:=true', args)
        self.assertIn('sensor_fusion:=true', args)
        self.assertIn('motion_mode:=tethered_test', args)

    def test_evaluation_flag_forwarded_only_with_fusion(self):
        result = self.run_viewer('--cpu', '--mapping', '--sensor-fusion', '--evaluate-fusion')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('evaluate_fusion:=true', json.loads(result.stdout))

    def test_ablation_requires_fusion_and_recorder(self):
        result = self.run_viewer('--cpu', '--mapping', '--sensor-fusion', '--evaluate-fusion', '--fusion-ablation')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('fusion_ablation:=true', json.loads(result.stdout))

    def test_seeded_noise_and_varied_motion_forwarded(self):
        result = self.run_viewer('--cpu', '--mapping', '--sensor-fusion', '--evaluate-fusion', '--fusion-ablation',
                                 '--varied-motion', '--imu-noise', '--imu-seed', '37')
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout)
        self.assertIn('fixture_profile:=varied', args)
        self.assertIn('imu_noise_profile:=moderate', args)
        self.assertIn('imu_noise_seed:=37', args)
        for options in [('--varied-motion',), ('--imu-noise',), ('--imu-seed', 'bad'),
                        ('--mapping', '--sensor-fusion', '--evaluate-fusion', '--fusion-ablation', '--imu-seed', '17')]:
            self.assertNotEqual(self.run_viewer(*options).returncode, 0)

    def test_invalid_combinations_are_rejected(self):
        for options in [('--map-viewer',), ('--multi-lidar',), ('--evaluate-fusion',), ('--fusion-ablation',), ('--mapping', '--sensor-fusion', '--fusion-ablation'), ('--sensor-fusion',), ('--mapping-sweep', '--sensor-fusion'), ('--mapping', '--mapping-sweep'), ('--invalid',)]:
            with self.subTest(options=options):
                self.assertNotEqual(self.run_viewer(*options).returncode, 0)

    def test_glim_overlay_launch_and_option_guards(self):
        result = self.run_viewer('--cpu', '--glim-slam', '--slam-directory', '/data/glim1',
                                 '--control-panel', '--map-viewer')
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout)
        for value in ('autonomous-humanoid:glim', 'glim_slam.launch.py',
                      'run_directory:=/data/glim1', 'physics_backend:=cpu',
                      'control_panel:=true', 'map_viewer:=true', 'g1-rtabmap:/data'):
            self.assertIn(value, args)
        for options in [('--glim-slam',), ('--glim-slam', '--slam-directory', 'relative'),
                        ('--glim-slam', '--slam-directory', '/data/a', '--localize-map', '/data/m'),
                        ('--glim-slam', '--slam-directory', '/data/a', '--slam-evaluate'),
                        ('--glim-slam', '--slam-directory', '/data/a', '--kiss-icp')]:
            self.assertNotEqual(self.run_viewer(*options).returncode, 0)

    def test_feature_fixture_image_is_explicit_and_default_off(self):
        common = ('--gpu', '--glim-slam', '--glim-backend', 'gpu', '--slam-directory', '/data/fixture-test')
        baseline = self.run_viewer(*common, '--glim-fixture-image')
        self.assertEqual(baseline.returncode, 0, baseline.stderr)
        args = json.loads(baseline.stdout)
        self.assertIn('autonomous-humanoid:glim-fixture', args)
        self.assertIn('feature_rich_fixture:=false', args)
        enabled = self.run_viewer(*common, '--glim-feature-fixture')
        self.assertEqual(enabled.returncode, 0, enabled.stderr)
        args = json.loads(enabled.stdout)
        self.assertIn('autonomous-humanoid:glim-fixture', args)
        self.assertIn('feature_rich_fixture:=true', args)
        self.assertNotEqual(self.run_viewer('--glim-feature-fixture').returncode, 0)
        self.assertNotEqual(self.run_viewer('--cpu', '--glim-slam', '--glim-backend', 'cpu',
                                            '--glim-feature-fixture', '--slam-directory', '/data/a').returncode, 0)

    def test_glim_gpu_backend_is_independent_of_physics_backend(self):
        # CPU physics still passes an NVIDIA GPU through for GLIM CUDA work.
        result = self.run_viewer('--cpu', '--glim-slam', '--glim-backend', 'gpu',
                                 '--slam-directory', '/data/gpu', '--map-viewer')
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout)
        for value in ('--gpus', 'autonomous-humanoid:glim-gpu', 'glim_backend:=gpu',
                      'physics_backend:=cpu', 'LIBGL_ALWAYS_SOFTWARE=1'):
            self.assertIn(value, args)
        self.assertNotIn('g1-warp-cache:/var/cache/g1-warp', args)
        result = self.run_viewer('--gpu', '--glim-slam', '--glim-backend', 'gpu',
                                 '--slam-directory', '/data/gpu')
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout)
        for value in ('--gpus', 'autonomous-humanoid:glim-gpu', 'glim_backend:=gpu',
                      'physics_backend:=warp_cuda', 'g1-warp-cache:/var/cache/g1-warp'):
            self.assertIn(value, args)
        result = self.run_viewer('--gpu', '--glim-slam', '--glim-backend', 'cpu',
                                 '--slam-directory', '/data/cpu')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('autonomous-humanoid:glim', json.loads(result.stdout))
        self.assertIn('glim_backend:=cpu', json.loads(result.stdout))
        graph = self.run_viewer('--gpu', '--glim-slam', '--glim-backend', 'gpu',
                                '--slam-directory', '/data/gpu-graph', '--cuda-graph')
        self.assertEqual(graph.returncode, 0, graph.stderr)
        self.assertIn('cuda_graph:=true', json.loads(graph.stdout))
        self.assertIn('glim_backend:=gpu', json.loads(graph.stdout))
        debug = self.run_viewer('--gpu', '--glim-slam', '--glim-backend', 'gpu',
                                '--slam-directory', '/data/gpu-debug', '--glim-debug')
        self.assertEqual(debug.returncode, 0, debug.stderr)
        self.assertIn('glim_debug:=true', json.loads(debug.stdout))
        self.assertNotEqual(self.run_viewer('--glim-debug').returncode, 0)
        self.assertNotEqual(self.run_viewer('--cpu', '--glim-slam', '--glim-backend', 'gpu',
                                            '--slam-directory', '/data/no-graph', '--cuda-graph').returncode, 0)
        self.assertNotEqual(self.run_viewer('--glim-backend', 'gpu').returncode, 0)
        self.assertNotEqual(self.run_viewer('--glim-slam', '--glim-backend', 'bad', '--slam-directory', '/data/x').returncode, 0)

    def test_image_override_selects_the_variant_tag(self):
        variant = 'autonomous-humanoid:glim-mars-holosoma-isolated-viewer-join-test'
        result = self.run_viewer('--cpu', '--glim-slam', '--glim-backend', 'gpu',
                                 '--viewer-max-fps', '20', '--image', variant,
                                 '--slam-directory', '/data/variant-run')
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout)
        self.assertIn(variant, args)
        self.assertNotIn('autonomous-humanoid:glim-gpu', args)
        self.assertIn('viewer_max_fps:=20.0', args)
        self.assertIn('physics_backend:=cpu', args)

    def test_image_override_applies_to_the_default_mode(self):
        result = self.run_viewer('--image', 'custom:tag')
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout)
        self.assertIn('custom:tag', args)
        self.assertNotIn('autonomous-humanoid:sim', args)

    def test_image_requires_a_clean_tag_value(self):
        self.assertNotEqual(self.run_viewer('--image').returncode, 0)
        self.assertNotEqual(self.run_viewer('--image', 'bad tag').returncode, 0)
        self.assertNotEqual(self.run_viewer('--image', '--cpu').returncode, 0)
        self.assertNotEqual(self.run_viewer('--image', '').returncode, 0)
