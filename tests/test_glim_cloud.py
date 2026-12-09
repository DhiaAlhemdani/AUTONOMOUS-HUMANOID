"""No-ROS validation of the instantaneous cloud bridge."""
from types import SimpleNamespace as NS
import unittest
import numpy as np
from g1_sim.glim_cloud import encode_instantaneous


def cloud(points):
    pts = np.asarray(points, dtype='<f4').reshape(-1, 3)
    return NS(header=NS(frame_id='g1_tracking_link'), width=len(pts), height=1,
              fields=[NS(name=n, offset=i * 4, datatype=7, count=1) for i, n in enumerate(('x', 'y', 'z'))],
              is_bigendian=False, point_step=12, row_step=len(pts) * 12, data=pts.tobytes())


class GlimCloudTest(unittest.TestCase):
    def test_zero_relative_times_and_coordinates(self):
        msg = cloud([[1, -2, 3], [4, 5, 6]])
        output = np.frombuffer(encode_instantaneous(msg), dtype='<f4').reshape(-1, 4)
        np.testing.assert_array_equal(output, [[1, -2, 3, 0], [4, 5, 6, 0]])
        self.assertEqual(encode_instantaneous(cloud([])), b'')

    def test_bad_scans_rejected(self):
        msg = cloud([[1, 2, 3]])
        msg.header.frame_id = 'world'
        with self.assertRaises(ValueError):
            encode_instantaneous(msg)
        with self.assertRaises(ValueError):
            encode_instantaneous(cloud([[float('nan'), 0, 0]]))
