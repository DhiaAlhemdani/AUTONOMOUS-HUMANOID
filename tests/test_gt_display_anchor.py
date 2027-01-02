"""Zero-latency GT display bridge: pose math plus launcher wiring."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/g1_sim'))

from g1_sim.gt_display_anchor import (  # noqa: E402
    anchor_from_pairs,
    compose_gt,
    invert_gt,
    nearest_pose,
    quat_angle_between,
    quat_mul,
    quat_rotate,
    smooth_anchor,
)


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


class WiringTest(unittest.TestCase):
    def test_relay_anchors_from_matched_imu_pairs(self):
        source = (ROOT / 'src/g1_sim/g1_sim/gt_display_anchor.py').read_text()
        self.assertIn('anchor_from_pairs(', source)
        self.assertIn("'/g1/ground_truth/imu_pose'", source)
        self.assertIn("'/glim_ros/pose'", source)
        self.assertIn('nearest_pose(self.gt_imu_history', source)
        self.assertIn('compose_gt(', source)

    def test_launch_starts_the_bridge_with_sim_time(self):
        source = (ROOT / 'src/g1_sim/launch/glim_slam.launch.py').read_text()
        self.assertIn("name='g1_gt_display_anchor'", source)
        self.assertIn("'-m', 'g1_sim.gt_display_anchor'", source)
        self.assertIn("'use_sim_time:=true'", source)

    def test_rviz_accumulates_per_frame_scans_into_a_live_map(self):
        # glim_ros throttles /glim_ros/map to one publish per 10 s, so the
        # per-frame aligned scan with a decay longer than that throttle is
        # what keeps map generation in step with G1's motion.
        source = (ROOT / 'src/g1_sim/rviz/glim_slam.rviz').read_text()
        self.assertIn('Value: /glim_ros/aligned_points', source)
        self.assertIn('Decay Time: 30', source)
        self.assertIn('Value: /glim_ros/map', source)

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
        self.assertIn('glim_cloud.py:/workspace/install/lib/python3.12/site-packages/g1_sim/glim_cloud.py:ro', source)
        self.assertIn('g1_sim/node.py:/workspace/install/lib/python3.12/site-packages/g1_sim/node.py:ro', source)
        self.assertIn('glim_slam.rviz:/workspace/install/share/g1_sim/rviz/glim_slam.rviz:ro', source)
        # The launch file now comes from the repo, not from inside the image.
        self.assertIn('"$repo/src/g1_sim/launch/glim_slam.launch.py"', source)
        self.assertNotIn('entrypoint cat', source)


class NearestPoseLatchTest(unittest.TestCase):
    def test_nearest_pose_matches_stamp(self):
        history = [(0, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
                   (25_000_000, (1.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
                   (50_000_000, (2.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))]
        pose, skew = nearest_pose(history, 26_000_000)
        self.assertEqual(pose[0], (1.0, 0.0, 0.0))
        self.assertEqual(skew, 1_000_000)
        # First-GLIM-frame latch must pick the pose AT that stamp (the
        # robot already walking), not the spawn entry.
        pose, skew = nearest_pose(history, 50_000_000)
        self.assertEqual(pose[0], (2.0, 0.0, 0.0))
        self.assertEqual(nearest_pose([], 10), (None, None))

    def test_anchor_latch_wiring(self):
        source = (ROOT / 'src/g1_sim/g1_sim/gt_display_anchor.py').read_text()
        self.assertIn("'/glim_ros/pose'", source)
        self.assertIn('nearest_pose(self.gt_imu_history', source)


class AnchorFromPairsTest(unittest.TestCase):
    def test_recovers_true_transform_and_lands_torso(self):
        half = 0.7071067811865476
        # True map<-gt_world: yaw +90deg, t=(2, -1, 0.5).
        true_p, true_q = (2.0, -1.0, 0.5), (half, 0.0, 0.0, half)
        # GT IMU pose in gt_world; torso = IMU o static offset.
        imu_gt_p, imu_gt_q = (0.3, 0.8, 1.05), (0.9, 0.0, 0.0, 0.4358898943540673)
        static_p, static_q = (0.05, 0.0, -0.1), (1.0, 0.0, 0.0, 0.0)
        torso_gt_p, torso_gt_q = compose_gt(imu_gt_p, imu_gt_q,
                                            static_p, static_q)
        imu_glim_p, imu_glim_q = compose_gt(true_p, true_q,
                                            imu_gt_p, imu_gt_q)
        est_p, est_q = anchor_from_pairs((imu_glim_p, imu_glim_q),
                                         (imu_gt_p, imu_gt_q))
        for a, b in zip(est_p, true_p):
            self.assertAlmostEqual(a, b, places=9)
        for a, b in zip(est_q, true_q):
            self.assertAlmostEqual(a, b, places=9)
        # Rendered torso (anchor o GT torso) must equal the true
        # GLIM-frame torso pose (anchor_true o GT torso): on the map.
        rendered_p, rendered_q = compose_gt(est_p, est_q,
                                            torso_gt_p, torso_gt_q)
        expect_p, expect_q = compose_gt(true_p, true_q,
                                        torso_gt_p, torso_gt_q)
        for a, b in zip(rendered_p, expect_p):
            self.assertAlmostEqual(a, b, places=9)
        for a, b in zip(rendered_q, expect_q):
            self.assertAlmostEqual(abs(a), abs(b), places=9)


class SmoothAnchorTest(unittest.TestCase):
    def test_angle_between_known_rotations(self):
        half = 0.7071067811865476
        self.assertAlmostEqual(quat_angle_between((1, 0, 0, 0), (1, 0, 0, 0)), 0.0)
        self.assertAlmostEqual(quat_angle_between((1, 0, 0, 0), (half, 0, 0, half)),
                               1.57079632679, places=6)
        # Sign-flipped quaternion is the same rotation.
        self.assertAlmostEqual(quat_angle_between((1, 0, 0, 0), (-1, 0, 0, 0)), 0.0)

    def test_smoothing_shrinks_jitter(self):
        prev = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
        cur = prev
        for k in range(60):
            # Raw anchor jittering +-2 cm around truth at update rate.
            raw = ((0.02 if k % 2 else -0.02, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
            cur, _dist, _ang, snapped = smooth_anchor(cur, raw)
            self.assertFalse(snapped)
        # Smoothed anchor settles far closer to truth than raw jitter.
        self.assertLess(abs(cur[0][0]), 0.005)

    def test_big_step_snaps(self):
        prev = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
        new = ((2.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
        anchor, dist, _ang, snapped = smooth_anchor(prev, new)
        self.assertTrue(snapped)
        self.assertEqual(anchor, new)
        self.assertAlmostEqual(dist, 2.0)

    def test_first_anchor_passes_through(self):
        new = ((1.0, 2.0, 3.0), (1.0, 0.0, 0.0, 0.0))
        anchor, dist, ang, snapped = smooth_anchor(None, new)
        self.assertEqual(anchor, new)
        self.assertEqual((dist, ang, snapped), (0.0, 0.0, False))

    def test_tf_frame_composition_recovers_map_pose(self):
        # Pose topic in odom frame composed through T_map_odom (TF) must
        # give the same anchor as the map-frame pose directly: this is
        # the tf-frame path that guards against pose-frame semantics
        # differing in the pinned GLIM build.
        half = 0.7071067811865476
        map_odom = ((5.0, -2.0, 0.1), (0.9, 0.0, 0.0, 0.4358898943540673))
        imu_odom = ((1.0, 0.5, 1.2), (half, 0.0, 0.0, half))
        imu_in_map = compose_gt(map_odom[0], map_odom[1], imu_odom[0], imu_odom[1])
        gt_pose = ((0.3, 0.8, 1.05), (0.9, 0.0, 0.0, 0.4358898943540673))
        via_tf = anchor_from_pairs(imu_in_map, gt_pose)
        via_direct = anchor_from_pairs(
            compose_gt(map_odom[0], map_odom[1], imu_odom[0], imu_odom[1]), gt_pose)
        for a, b in zip(via_tf[0], via_direct[0]):
            self.assertAlmostEqual(a, b, places=9)

    def test_pose_topic_wiring(self):
        # Laptop logs: pose topic is map-frame and agrees with the TF
        # composition only to ~10-30 cm, so the anchor uses the pose
        # topic alone (TF-compose only if its frame is ever not map);
        # mixing sources per-update was itself a jitter source.
        source = (ROOT / 'src/g1_sim/g1_sim/gt_display_anchor.py').read_text()
        self.assertIn("lookup_transform(", source)
        self.assertIn("frame == 'map'", source)
        self.assertNotIn('tf-imu', source)
        self.assertIn('smooth_anchor(', source)
        self.assertIn('TransformListener', source)


if __name__ == '__main__':
    unittest.main()
