"""D4 GLIM elevation grid: contract checks, no ROS/mujoco required.

Feed semantics must match pmt_policy.vision_scan exactly: y-major
flat order (k = j*17 + i), rel = clip(torso_z - ground_z, -3, 3),
unknown cells rel = clip(torso_z - 30) with mask 0.
"""
import struct
import types
import unittest

import numpy as np

from g1_sim.glim_elevation import (
    GlimVisionCache,
    PlanarAlignment,
    decode_pointcloud2_xyz,
    nearest_stamp_index,
    vision_from_points,
    yaw_from_quat_wxyz,
)

HX, HY = 17, 11


def surface_points(zfun, extent=1.2, step=0.02):
    xs = np.arange(-extent, extent + step / 2, step)
    gx, gy = np.meshgrid(xs, xs)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    return np.column_stack([pts, zfun(pts[:, 0], pts[:, 1])])


def feed_grid(feed):
    return feed[:HX * HY].reshape(HY, HX), feed[HX * HY:].reshape(HY, HX)


class VisionFromPointsTest(unittest.TestCase):
    def test_flat_ground_all_known(self):
        pts = surface_points(lambda x, y: np.zeros_like(x))
        feed = vision_from_points(pts, [0.0, 0.0, 0.9], 0.0)
        rel, mask = feed_grid(feed)
        self.assertEqual(feed.shape, (374,))
        np.testing.assert_allclose(mask, 1.0)
        np.testing.assert_allclose(rel, 0.9, atol=1e-6)

    def test_step_terrain(self):
        pts = surface_points(lambda x, y: np.where(x < 0.0, 0.0, 0.2))
        rel, mask = feed_grid(vision_from_points(pts, [0, 0, 0.9], 0.0))
        np.testing.assert_allclose(mask, 1.0)
        # cell centers x = (i-8)*0.1; i<=8 mostly on the low half
        np.testing.assert_allclose(rel[:, :9], 0.9, atol=0.05)
        np.testing.assert_allclose(rel[:, 9:], 0.7, atol=0.05)

    def test_unknown_cells_when_no_points(self):
        feed = vision_from_points(np.empty((0, 3)), [0, 0, 0.9], 0.0)
        rel, mask = feed_grid(feed)
        np.testing.assert_allclose(mask, 0.0)
        np.testing.assert_allclose(rel, -3.0)  # clip(0.9 - 30)

    def test_wall_points_do_not_read_as_floor(self):
        ground = surface_points(lambda x, y: np.zeros_like(x))
        rng = np.random.default_rng(0)
        wall = np.column_stack([
            rng.uniform(-0.8, 0.8, 200), rng.uniform(-0.5, 0.5, 200),
            np.full(200, 1.5)])
        pts = np.vstack([ground, wall])
        rel, mask = feed_grid(vision_from_points(pts, [0, 0, 0.9], 0.0))
        np.testing.assert_allclose(rel, 0.9, atol=0.05)

    def test_yaw_rotation_equivalence(self):
        pts_local = surface_points(lambda x, y: np.where(x < 0.0, 0.0, 0.15))
        feed0 = vision_from_points(pts_local, [0, 0, 0.9], 0.0)
        th = 0.7
        c, s = np.cos(th), np.sin(th)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        pts_world = pts_local @ R.T + np.array([1.0, 2.0, 0.0])
        feed1 = vision_from_points(pts_world, [1.0, 2.0, 0.9], th)
        np.testing.assert_allclose(feed1, feed0, atol=1e-5)


class PlanarAlignmentTest(unittest.TestCase):
    def test_from_pairs_roundtrip(self):
        off, t = 0.4, np.array([2.0, -1.0, 0.3])
        c, s = np.cos(off), np.sin(off)
        sim_pos = np.array([3.0, 4.0, 0.9])
        glim_pos = np.array([c * sim_pos[0] - s * sim_pos[1] + t[0],
                             s * sim_pos[0] + c * sim_pos[1] + t[1],
                             sim_pos[2] + t[2]])
        al = PlanarAlignment.from_pairs(glim_pos, 0.9, sim_pos, 0.5)
        self.assertAlmostEqual(al.yaw_offset, off)
        np.testing.assert_allclose(al.apply_pos(sim_pos), glim_pos)
        self.assertAlmostEqual(al.apply_yaw(0.5), 0.9)

    def test_yaw_from_quat(self):
        yaw = 0.5
        q = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        self.assertAlmostEqual(yaw_from_quat_wxyz(q), yaw)


class DecodeTest(unittest.TestCase):
    def _msg(self, rows, datatype=7, truncate=False):
        data = b"".join(struct.pack("<4f", *r) for r in rows)
        if truncate:
            data = data[:-2]
        return types.SimpleNamespace(
            fields=[types.SimpleNamespace(name=n, offset=o, datatype=datatype)
                    for n, o in (("x", 0), ("y", 4), ("z", 8), ("time", 12))],
            point_step=16, width=len(rows), height=1,
            is_bigendian=False, data=data)

    def test_decode_xyz(self):
        out = decode_pointcloud2_xyz(
            self._msg([(1, 2, 3, 0.0), (4, 5, 6, 0.1)]))
        np.testing.assert_allclose(out, [[1, 2, 3], [4, 5, 6]])

    def test_bad_datatype_and_truncated_rejected(self):
        self.assertIsNone(decode_pointcloud2_xyz(
            self._msg([(1, 2, 3, 0.0)], datatype=6)))
        self.assertIsNone(decode_pointcloud2_xyz(
            self._msg([(1, 2, 3, 0.0)], truncate=True)))


class CacheTest(unittest.TestCase):
    def test_fifo_trim_and_alignment_once(self):
        cache = GlimVisionCache(max_points=5)
        cache.add_points(np.arange(12).reshape(4, 3).astype(float))
        cache.add_points(np.arange(12, 24).reshape(4, 3).astype(float), "odom")
        self.assertEqual(cache.points.shape[0], 5)
        np.testing.assert_allclose(cache.points[-1], [21, 22, 23])
        self.assertEqual(cache.frame_id, "odom")
        a1 = PlanarAlignment(0.1, 0, 0, 0)
        a2 = PlanarAlignment(0.2, 0, 0, 0)
        self.assertTrue(cache.set_alignment(a1))
        self.assertFalse(cache.set_alignment(a2))
        self.assertIs(cache.alignment, a1)


class PairSetsAlignmentTest(unittest.TestCase):
    def test_from_pair_sets_recovers_transform(self):
        rng = np.random.default_rng(7)
        true = PlanarAlignment(0.4, 1.0, -2.0, 0.5)
        sim_pos = rng.normal(size=(40, 3)) * np.array([2.0, 2.0, 0.3]) \
            + np.array([5.0, -3.0, 0.8])
        sim_yaw = rng.uniform(-3.0, 3.0, size=40)
        glim_pos = np.array([true.apply_pos(p) for p in sim_pos]) \
            + rng.normal(scale=0.005, size=(40, 3))
        glim_yaw = sim_yaw + true.yaw_offset \
            + rng.normal(scale=0.002, size=40)
        est = PlanarAlignment.from_pair_sets(glim_pos, glim_yaw,
                                             sim_pos, sim_yaw)
        self.assertAlmostEqual(est.yaw_offset, 0.4, places=2)
        self.assertAlmostEqual(est.tx, 1.0, places=2)
        self.assertAlmostEqual(est.ty, -2.0, places=2)
        self.assertAlmostEqual(est.tz, 0.5, places=2)

    def test_prune_around_drops_far_points(self):
        cache = GlimVisionCache()
        cache.add_points(np.array([[0.0, 0, 0], [5.0, 0, 0],
                                   [0.5, 0.5, 1.0], [-9.0, 9.0, 2.0]]))
        self.assertEqual(cache.prune_around((0.0, 0.0), 1.0), 2)
        self.assertEqual(cache.points.shape[0], 2)


class NearestStampTest(unittest.TestCase):
    def test_nearest_and_skew(self):
        stamps = [0, 25_000_000, 50_000_000, 100_000_000]
        self.assertEqual(nearest_stamp_index(stamps, 26_000_000), (1, 1_000_000))
        self.assertEqual(nearest_stamp_index(stamps, 90_000_000), (3, 10_000_000))
        self.assertEqual(nearest_stamp_index(stamps, -5), (0, 5))
        self.assertEqual(nearest_stamp_index([], 10), (None, None))
        # Late GLIM stamp arriving after GT advanced: nearest is in the
        # past of the buffer, not the newest entry.
        idx, skew = nearest_stamp_index(stamps, 52_000_000)
        self.assertEqual((idx, skew), (2, 2_000_000))


if __name__ == "__main__":
    unittest.main()
