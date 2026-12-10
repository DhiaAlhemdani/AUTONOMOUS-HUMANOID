"""Unit tests for map geometry and PointCloud2 decoding without ROS."""

from types import SimpleNamespace
import struct
import unittest

import numpy as np

from g1_sim.map_analysis import analyze, cloud_xyz, distance_to_box_surface, transform_points
from g1_sim.scene import MAPPING_BOXES


class MapAnalysisTest(unittest.TestCase):
    def test_box_surface_inside_outside_and_corner(self):
        points = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 2, 1]])
        np.testing.assert_allclose(distance_to_box_surface(points, (0, 0, 0), (1, 1, 1)),
                                   [1, 0, 1, np.sqrt(2)])

    def test_exact_scene_and_missing_wall(self):
        # Place points against the current MAPPING_BOXES geometry: two on
        # the mapping wall's front face, one on each mapping box's surface,
        # one on the floor. Deriving the positions keeps the expectations
        # valid when the scene geometry moves.
        left = next(b for b in MAPPING_BOXES if b[0] == 'mapping_box_left')
        right = next(b for b in MAPPING_BOXES if b[0] == 'mapping_box_right')
        wall = next(b for b in MAPPING_BOXES if b[0] == 'mapping_wall')
        front = wall[1][0] - wall[2][0]
        points = np.array([[front, 0.05, 0.05], [front, 0.15, 0.15],
                           [left[1][0] - left[2][0], left[1][1], left[1][2]],
                           [right[1][0] + right[2][0], right[1][1], right[1][2]],
                           [0, 0, 0]])
        report = analyze(points)
        self.assertEqual(report['point_count'], 5)
        self.assertAlmostEqual(report['median_m'], 0.0)
        self.assertEqual(report['within_tolerance_fraction'], 1.0)
        self.assertEqual(report['wall_hit_cells'], 2)
        ny = int(np.ceil(2 * wall[2][1] / 0.1))
        nz = int(np.ceil(2 * wall[2][2] / 0.1))
        self.assertEqual(report['wall_total_cells'], ny * nz)
        self.assertEqual(report['nearest_counts']['mapping_box_left'], 1)
        self.assertEqual(report['nearest_counts']['mapping_box_right'], 1)

    def test_no_finite_points_and_bad_inputs_fail(self):
        for points in [np.empty((0, 3)), np.array([[np.nan, 0, 0]]), np.zeros((2, 2))]:
            with self.assertRaises(ValueError):
                analyze(points)
        with self.assertRaises(ValueError):
            analyze([[0, 0, 0]], tolerance=0)
        with self.assertRaises(ValueError):
            transform_points([[0, 0, 0]], (0, 0, 0), (0, 0, 0, 0))

    def test_transform_with_rotation_and_translation(self):
        s = np.sqrt(0.5)
        np.testing.assert_allclose(transform_points(np.array([[1, 0, 0]]), (1, 2, 3), (0, 0, s, s)),
                                   [[1, 3, 3]], atol=1e-12)

    def test_cloud_decode_endian_row_padding_and_invalid_values(self):
        fields = [SimpleNamespace(name=n, offset=i*4, datatype=7, count=1)
                  for i, n in enumerate('xyz')]
        for big in (False, True):
            with self.subTest(big=big):
                endian = '>' if big else '<'
                data = (struct.pack(endian + 'ffffff', 1, 2, 3, float('nan'), 0, 0) + b'PAD!'
                        + struct.pack(endian + 'ffffff', 4, 5, 6, 7, 8, 9) + b'PAD!')
                message = SimpleNamespace(width=2, height=2, point_step=12, row_step=28,
                                          is_bigendian=big, fields=fields, data=data)
                np.testing.assert_array_equal(cloud_xyz(message), [[1, 2, 3], [4, 5, 6], [7, 8, 9]])
                message.data = data[:-1]
                with self.assertRaisesRegex(ValueError, 'Truncated'):
                    cloud_xyz(message)

    def test_empty_and_missing_fields_fail(self):
        message = SimpleNamespace(width=1, height=1, point_step=12, row_step=12,
                                  is_bigendian=False, fields=[], data=bytes(12))
        with self.assertRaisesRegex(ValueError, 'x'):
            cloud_xyz(message)
