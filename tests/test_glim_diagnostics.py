"""Regression tests for interpreting the pinned upstream GLIM trace strings."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

PATH = Path(__file__).resolve().parent.parent / 'tools/glim_diagnostics/summarize.py'
spec = importlib.util.spec_from_file_location('glim_summary', PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class GlimSummaryTest(unittest.TestCase):
    def test_empty_and_incomplete_capture_never_claim_stalled(self):
        s = module.Summary()
        s.consume('[glim_rosnode-3] [glim] [info] load libodometry_estimation_gpu.so')
        result = s.result()
        self.assertTrue(result['gpu_module_loaded'])
        self.assertFalse(result['trace_observed'])
        self.assertIn('absence is not proof', result['interpretation'])

    def test_pipeline_stages_and_point_counts(self):
        log = '''G1_GLIM_CUDA_PROBE device=RTX kernel=ok
[glim_rosnode-3] [2026-01-01 00:00:00] [glim] [trace] preprocessed: 2700 -> 2580 points
[glim_rosnode-3] [submap] [trace] insert_frame frame_id=1 stamp=2
[glim_rosnode-3] [submap] [debug] insert frame as keyframe
[glim_rosnode-3] [submap] [debug] |keyframes|=15
[glim_rosnode-3] [submap] [debug] create_submap
[glim_rosnode-3] [submap] [debug] |merged_submap|=5000
[glim_rosnode-3] [global] [debug] insert_submap id=0 |frame|=2400
[glim_rosnode-3] [rviz] [warning] Publishing global map is computationally demanding and not recommended
'''
        process = subprocess.run([sys.executable, str(PATH)], input=log, text=True, capture_output=True, check=True)
        result = json.loads(process.stdout)
        for field in ('cuda_probe_ok', 'trace_observed'):
            self.assertTrue(result[field])
        self.assertEqual(result['preprocessed_points_last'], 2580)
        self.assertEqual(result['submap_frames'], 1)
        self.assertEqual(result['keyframes_last'], 15)
        self.assertEqual(result['submap_merged_events'], 1)
        self.assertEqual(result['global_last_points'], 2400)
        self.assertEqual(result['map_publish_attempts'], 1)
        self.assertIn('Global insertion observed', result['interpretation'])

    def test_limited_warnings_and_logger_filtering(self):
        s = module.Summary()
        for i in range(30):
            s.consume(f'[glim_rosnode-3] [submap] [warn] warning {i}')
        s.consume('[other-node] [submap] [debug] |keyframes|=15')
        self.assertEqual(len(s.warn_or_error), 12)
        self.assertIsNone(s.keyframes_last)
        self.assertIn('warning 29', s.warn_or_error[-1])

    def test_submap_failure_stages(self):
        s = module.Summary()
        s.consume('[glim_rosnode-3] [glim] [trace] preprocessed: 1000 -> 400 points')
        self.assertIn('No submap input', s.result()['interpretation'])
        s.consume('[glim_rosnode-3] [submap] [trace] insert_frame frame_id=1 stamp=2')
        s.consume('[glim_rosnode-3] [submap] [debug] |keyframes|=1')
        self.assertIn('no submap creation', s.result()['interpretation'])
        s.consume('[glim_rosnode-3] [submap] [debug] create_submap')
        self.assertIn('no global insertion', s.result()['interpretation'])


class NativeMotionProbeTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('G1_MODEL_PATH'), 'Set G1_MODEL_PATH to pinned Menagerie scene')
    def test_overlap_proxy_and_commanded_motion_on_pinned_cpu_scene(self):
        path = PATH.with_name('motion_probe.py')
        spec = importlib.util.spec_from_file_location('glim_motion_probe', path)
        probe = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(probe)
        slow = probe.run(os.environ['G1_MODEL_PATH'], 0.25)
        forward = probe.run(os.environ['G1_MODEL_PATH'], 0.4)
        self.assertLess(slow['max_base_displacement_m'], 0.8)
        self.assertGreater(forward['max_base_displacement_m'], 1.0)
        self.assertLess(len(slow['approx_overlap_keyframe_times_s']), 15)
        self.assertLess(len(forward['approx_overlap_keyframe_times_s']), 15)
        self.assertGreaterEqual(len(slow['truth_displacement_keyframe_times_s']), 3)


if __name__ == '__main__':
    unittest.main()
