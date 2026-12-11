"""Zero-latency GT display bridge: pose math plus launcher wiring."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/g1_sim'))

from g1_sim.gt_display_anchor import compose_gt, invert_gt, quat_mul, quat_rotate, smooth_pose  # noqa: E402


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


class SpawnAnchorTest(unittest.TestCase):
    def test_invert_gt_roundtrip(self):
        half = 0.7071067811865476
        pose_p, pose_q = (1.0, 2.0, 3.0), (half, 0.0, 0.0, half)
        inverse_p, inverse_q = invert_gt(pose_p, pose_q)
        position, orientation = compose_gt(pose_p, pose_q, inverse_p, inverse_q)
        self.assertTrue(all(abs(a - b) < 1e-9 for a, b in zip(position, (0.0, 0.0, 0.0))))
        self.assertTrue(all(abs(a - b) < 1e-9 for a, b in zip(orientation, (1.0, 0.0, 0.0, 0.0))))

    def test_spawn_anchor_lands_robot_on_odom_anchor(self):
        # F = map->odom x inverse(spawn); at t=0 truth equals spawn, so the
        # robot must land exactly on the odom anchor the terrain was built
        # with: F o spawn == map->odom.
        half = 0.7071067811865476
        spawn_p, spawn_q = (0.0, 0.0, 0.62), (half, 0.0, 0.0, half)
        map_odom_p, map_odom_q = (5.0, -2.0, 0.1), (0.9, 0.0, 0.0, 0.4358898943540673)
        origin_p, origin_q = invert_gt(spawn_p, spawn_q)
        anchor_p, anchor_q = compose_gt(map_odom_p, map_odom_q, origin_p, origin_q)
        landed_p, landed_q = compose_gt(anchor_p, anchor_q, spawn_p, spawn_q)
        self.assertTrue(all(abs(a - b) < 1e-9 for a, b in zip(landed_p, map_odom_p)))
        self.assertTrue(all(abs(a - b) < 1e-9 for a, b in zip(landed_q, map_odom_q)))


class DriftCorrectionTest(unittest.TestCase):
    def test_smooth_pose_converges(self):
        target = ((1.0, 2.0, 3.0), (0.7071067811865476, 0.0, 0.0, 0.7071067811865476))
        state = None
        for _ in range(5000):
            state = smooth_pose(state, target, 0.0025)
        self.assertTrue(all(abs(a - b) < 1e-6 for a, b in zip(state[0], target[0])))
        self.assertGreater(abs(sum(a * b for a, b in zip(state[1], target[1]))), 1 - 1e-6)

    def test_smooth_pose_takes_the_short_quaternion_path(self):
        previous = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
        same_rotation_opposite_sign = ((0.0, 0.0, 0.0), (-1.0, 0.0, 0.0, 0.0))
        state = smooth_pose(previous, same_rotation_opposite_sign, 0.5)
        self.assertTrue(all(abs(a - b) < 1e-9 for a, b in zip(state[1], previous[1])))

    def test_constant_discrepancy_glues_display_to_odom(self):
        # S = C o U o D with D = inverse(U) o O constant must converge to
        # C o O: the slow discrepancy is exactly the odom drift, and folding
        # it into the anchor removes it from the robot-vs-terrain error.
        half = 0.7071067811865476
        c_p, c_q = (5.0, -2.0, 0.1), (0.9, 0.0, 0.0, 0.4358898943540673)
        u_p, u_q = (1.0, 2.0, 0.5), (half, 0.0, 0.0, half)
        d_p, d_q = (0.0, 0.0, 0.07), (0.999, 0.0, 0.0, 0.0447213595499958)  # 5 cm z drift
        o_p, o_q = compose_gt(u_p, u_q, d_p, d_q)  # odom = truth o drift
        expected = compose_gt(c_p, c_q, o_p, o_q)
        state = None
        for _ in range(5000):
            state = smooth_pose(state, (d_p, d_q), 0.0025)
        s_p, s_q = compose_gt(c_p, c_q, u_p, u_q)
        s_p, s_q = compose_gt(s_p, s_q, state[0], state[1])
        self.assertTrue(all(abs(a - b) < 1e-6 for a, b in zip(s_p, expected[0])))
        self.assertLess(abs(abs(sum(a * b for a, b in zip(s_q, expected[1]))) - 1.0), 1e-6)


class WiringTest(unittest.TestCase):
    def test_relay_strips_slow_odom_drift(self):
        source = (ROOT / 'src/g1_sim/g1_sim/gt_display_anchor.py').read_text()
        self.assertIn("'odom', 'g1_tracking_link'", source)
        self.assertIn('smooth_pose(', source)
        self.assertIn('SMOOTH_ALPHA', source)

    def test_relay_anchors_through_the_spawn_pose(self):
        source = (ROOT / 'src/g1_sim/g1_sim/gt_display_anchor.py').read_text()
        self.assertIn('self.first_gt = None', source)
        self.assertIn('origin = invert_gt(*self.first_gt)', source)
        self.assertIn('compose_gt(', source)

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
