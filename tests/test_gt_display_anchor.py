"""Zero-latency GT display bridge: pose math plus launcher wiring."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/g1_sim'))

from g1_sim.gt_display_anchor import compose_gt, quat_mul, quat_rotate  # noqa: E402


class ComposeGtTest(unittest.TestCase):
    def test_identity_parent_passes_child_through(self):
        position, orientation = compose_gt((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0),
                                           (1.0, 2.0, 3.0), (0.5, 0.5, 0.5, 0.5))
        self.assertEqual(position, (1.0, 2.0, 3.0))
        self.assertTrue(all(abs(a - b) < 1e-9 for a, b in zip(orientation, (0.5, 0.5, 0.5, 0.5))))

    def test_parent_translation_offsets_child(self):
        position, _ = compose_gt((10.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0),
                                 (1.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
        self.assertEqual(position, (11.0, 0.0, 0.0))

    def test_parent_yaw_rotates_child_translation(self):
        # 90 degrees about +z: (1, 0, 0) becomes (0, 1, 0).
        half = 0.7071067811865476
        position, orientation = compose_gt((0.0, 0.0, 0.0), (half, 0.0, 0.0, half),
                                           (1.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
        self.assertAlmostEqual(position[0], 0.0, places=9)
        self.assertAlmostEqual(position[1], 1.0, places=9)
        self.assertAlmostEqual(position[2], 0.0, places=9)
        self.assertAlmostEqual(abs(orientation[0]), half, places=9)
        self.assertAlmostEqual(abs(orientation[3]), half, places=9)

    def test_quat_mul_matches_rotate_composition(self):
        half = 0.7071067811865476
        yaw = (half, 0.0, 0.0, half)
        child = (half, 0.0, half, 0.0)  # 90 degrees about +y
        combined = quat_mul(yaw, child)
        direct = quat_rotate(yaw, quat_rotate(child, (1.0, 0.0, 0.0)))
        via_combined = quat_rotate(combined, (1.0, 0.0, 0.0))
        self.assertTrue(all(abs(a - b) < 1e-9 for a, b in zip(direct, via_combined)))


class WiringTest(unittest.TestCase):
    def test_launch_starts_the_bridge_with_sim_time(self):
        source = (ROOT / 'src/g1_sim/launch/glim_slam.launch.py').read_text()
        self.assertIn("name='g1_gt_display_anchor'", source)
        self.assertIn("'-m', 'g1_sim.gt_display_anchor'", source)
        self.assertIn("'use_sim_time:=true'", source)

    def test_glim_rviz_reads_the_gt_marker_topic(self):
        source = (ROOT / 'src/g1_sim/rviz/glim_slam.rviz').read_text()
        self.assertIn('Value: /g1/visual_markers_gt', source)
        self.assertNotIn('Value: /g1/visual_markers\n', source)

    def test_sim_snapshots_visuals_every_tick(self):
        source = (ROOT / 'src/g1_sim/g1_sim/node.py').read_text()
        self.assertIn('visuals = self.robot_visuals.snapshot() if self.robot_visuals else None', source)
        self.assertNotIn('tick_count % 20 == 0', source)

    def test_launcher_mounts_bridge_module_and_rviz_config(self):
        source = (ROOT / 'docker/run-glim-mars.sh').read_text()
        self.assertIn('gt_display_anchor.py:/workspace/install/lib/python3.12/site-packages/g1_sim/gt_display_anchor.py:ro', source)
        self.assertIn('g1_sim/node.py:/workspace/install/lib/python3.12/site-packages/g1_sim/node.py:ro', source)
        self.assertIn('glim_slam.rviz:/workspace/install/share/g1_sim/rviz/glim_slam.rviz:ro', source)
        # The launch file now comes from the repo, not from inside the image.
        self.assertIn('"$repo/src/g1_sim/launch/glim_slam.launch.py"', source)
        self.assertNotIn('entrypoint cat', source)


if __name__ == '__main__':
    unittest.main()
