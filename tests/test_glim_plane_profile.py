"""ROS-free tests for the offline GLIM map surface profile."""
import importlib.util
import io
import math
from pathlib import Path
import struct
import unittest

path = Path(__file__).resolve().parents[1] / 'tools/glim_diagnostics/plane_profile.py'
spec = importlib.util.spec_from_file_location('plane_profile', path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class PlaneProfileTest(unittest.TestCase):
    def test_ascii_two_separated_surfaces_and_roi(self):
        data = b'''ply
format ascii 1.0
element vertex 5
property float x
property float y
property float z
end_header
0.01 0 1
0.02 0 1
0.21 0 1
0.22 0 1
0.22 3 1
'''
        result = m.profile(io.BytesIO(data), 'x', (0, 1, -1, 1, 0, 2), .1)
        self.assertEqual(result['vertex_count'], 5)
        self.assertEqual(result['roi_points'], 4)
        self.assertEqual([b['points'] for b in result['nonempty_bins']], [2, 2])
        self.assertAlmostEqual(result['nonempty_bins'][1]['lower_m'], .2)

    def test_binary_both_byte_orders_and_extra_properties(self):
        for fmt, order in [('binary_little_endian', '<'), ('binary_big_endian', '>')]:
            header = (f'ply\nformat {fmt} 1.0\nelement vertex 2\n'
                      'property uchar intensity\nproperty float z\nproperty float x\nproperty float y\nend_header\n').encode()
            body = struct.pack(order + 'BfffBfff', 2, 1., .4, 0., 3, 1., math.nan, 0.)
            result = m.profile(io.BytesIO(header + body), 'x', (0, 1, -1, 1, 0, 2), .1)
            self.assertEqual(result['roi_points'], 1)
            self.assertEqual(result['nonfinite_vertices'], 1)

    def test_invalid_layout_truncation_and_limits(self):
        list_property = b'ply\nformat ascii 1.0\nelement vertex 1\nproperty list uchar float x\nend_header\n'
        with self.assertRaises(ValueError): m.profile(io.BytesIO(list_property), 'x', (0, 1, 0, 1, 0, 1), .1)
        header = b'ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n'
        with self.assertRaisesRegex(ValueError, 'truncated'): m.profile(io.BytesIO(header), 'x', (0, 1, 0, 1, 0, 1), .1)
        with self.assertRaises(ValueError): m.profile(io.BytesIO(header), 'x', (0, 1, 0, 1, 0, 1), 1e-9)
        with self.assertRaises(ValueError): m.profile(io.BytesIO(header), 'x', (1, 0, 0, 1, 0, 1), .1)


if __name__ == '__main__':
    unittest.main()
