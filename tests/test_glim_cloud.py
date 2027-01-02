"""No-ROS validation of the instantaneous cloud bridge."""
from types import SimpleNamespace as NS
import unittest
import numpy as np
from g1_sim.glim_cloud import encode_instantaneous, gate_update, torso_up_z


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


class FallGateTest(unittest.TestCase):
    def test_up_z_known_orientations(self):
        half = 0.7071067811865476
        self.assertAlmostEqual(torso_up_z((1, 0, 0, 0)), 1.0)
        # Prone (pitch 90 deg about y): up axis horizontal -> up_z 0.
        self.assertAlmostEqual(torso_up_z((half, 0, half, 0)), 0.0)
        # Supine (pitch 180): up axis down -> up_z -1.
        self.assertAlmostEqual(torso_up_z((0, 0, 1, 0)), -1.0)
        # Yaw does not change up_z.
        self.assertAlmostEqual(torso_up_z((half, 0, 0, half)), 1.0)

    def test_gate_hysteresis(self):
        half = 0.7071067811865476
        upright = (1, 0, 0, 0)
        prone = (half, 0, half, 0)
        fallen, _ = gate_update(False, upright)
        self.assertFalse(fallen)
        fallen, _ = gate_update(False, prone)
        self.assertTrue(fallen)
        # Still fallen at upright-ish-but-not-recovered orientation:
        # pitch 45 deg -> up_z ~0.707 > exit 0.65 would recover...
        q45 = (0.9238795, 0, 0.3826834, 0)
        fallen, up_z = gate_update(True, q45)
        self.assertAlmostEqual(up_z, 0.7071, places=3)
        self.assertFalse(fallen)
        # Pitch 60 deg -> up_z 0.5, between thresholds: stays fallen.
        q60 = (0.8660254, 0, 0.5, 0)
        fallen, up_z = gate_update(True, q60)
        self.assertAlmostEqual(up_z, 0.5, places=3)
        self.assertTrue(fallen)
        # ...and does not trigger from upright either (hysteresis band).
        fallen, _ = gate_update(False, q60)
        self.assertFalse(fallen)
