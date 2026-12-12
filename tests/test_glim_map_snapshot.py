"""ROS-free tests for the live map-topic snapshot tool."""
import importlib.util
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

path = Path(__file__).resolve().parents[1] / 'tools/glim_diagnostics/map_snapshot.py'
spec = importlib.util.spec_from_file_location('map_snapshot', path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def field(name, offset):
    return SimpleNamespace(name=name, offset=offset, datatype=7, count=1)


def cloud(points, *, width=None, height=1, point_step=12, row_step=None,
          bigendian=False, fields=None, data=None, extra_rows=False):
    """Build a PointCloud2-like message from (x, y, z) tuples."""
    if width is None:
        width = len(points)
    if row_step is None:
        row_step = width * point_step
    if data is None:
        payload = bytearray()
        for x, y, z in points:
            payload += struct.pack('<fff', x, y, z)
        if extra_rows and height > 1:
            payload += b'\x00' * (row_step * height - len(payload))
        data = bytes(payload)
    return SimpleNamespace(
        fields=fields if fields is not None
        else [field('x', 0), field('y', 4), field('z', 8)],
        data=data, point_step=point_step, row_step=row_step,
        width=width, height=height, is_bigendian=bigendian,
        header=SimpleNamespace(frame_id='map'))


class DecodeTest(unittest.TestCase):
    def test_simple_cloud(self):
        points, skipped = m.decode_xyz(
            cloud([(1., 2., 3.), (4., 5., 6.)]))
        self.assertEqual(points, [(1., 2., 3.), (4., 5., 6.)])
        self.assertEqual(skipped, 0)

    def test_row_padding_uses_row_step(self):
        # Two rows of one point with 4 bytes of padding after each row.
        msg = cloud([(1., 0., 0.), (2., 0., 0.)], width=1, height=2,
                    row_step=16, data=struct.pack('<fff', 1., 0., 0.)
                    + b'\x00\x00\x00\x00'
                    + struct.pack('<fff', 2., 0., 0.)
                    + b'\x00\x00\x00\x00')
        points, skipped = m.decode_xyz(msg)
        self.assertEqual(points, [(1., 0., 0.), (2., 0., 0.)])
        self.assertEqual(skipped, 0)

    def test_nonfinite_points_are_skipped_and_counted(self):
        points, skipped = m.decode_xyz(
            cloud([(1., 2., 3.), (math.nan, 0., 0.), (0., math.inf, 0.)]))
        self.assertEqual(points, [(1., 2., 3.)])
        self.assertEqual(skipped, 2)

    def test_layout_rejections(self):
        with self.assertRaises(ValueError):
            m.decode_xyz(cloud([(1., 2., 3.)], bigendian=True))
        with self.assertRaises(ValueError):
            m.decode_xyz(cloud([(1., 2., 3.)],
                               fields=[field('x', 0), field('y', 4)]))
        with self.assertRaises(ValueError):
            m.decode_xyz(cloud([(1., 2., 3.)],
                               fields=[field('x', 0), field('y', 4),
                                       SimpleNamespace(name='z', offset=8,
                                                       datatype=8, count=1)]))
        with self.assertRaises(ValueError):
            m.decode_xyz(cloud([(1., 2., 3.)],
                               fields=[field('x', 0), field('y', 4),
                                       field('z', 10)]))  # outside point_step
        with self.assertRaises(ValueError):
            m.decode_xyz(cloud([(1., 2., 3.)], data=b'\x00\x00'))


class WritePlyTest(unittest.TestCase):
    def test_roundtrip_header_and_points(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'map.ply'
            m.write_ply(out, [(1.5, -2., 3.), (0., 0., 0.25)])
            text = out.read_text().splitlines()
            self.assertEqual(text[0], 'ply')
            self.assertEqual(text[1], 'format ascii 1.0')
            self.assertIn('element vertex 2', text)
            self.assertEqual(text[6], 'end_header')
            self.assertEqual(len(text), 9)
            self.assertEqual(text[7], '1.500000 -2.000000 3.000000')
            # map_accuracy's shared reader must accept the file.
            spec2 = importlib.util.spec_from_file_location(
                'map_accuracy',
                Path(__file__).resolve().parents[1]
                / 'tools/glim_diagnostics/map_accuracy.py')
            ma = importlib.util.module_from_spec(spec2)
            spec2.loader.exec_module(ma)
            self.assertEqual(len(ma.load_points(out)), 2)


class MainWithoutRosTest(unittest.TestCase):
    def test_main_errors_cleanly_without_a_map_publisher(self):
        import contextlib
        import importlib.util
        import io
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as ctx:
                m.main(['--output', '/tmp/never-written.ply', '--window', '0.1'])
        self.assertEqual(ctx.exception.code, 2)
        # Sandbox (no rclpy): refused up front with a run-inside-container
        # hint. CI container (rclpy present, no ROS graph): times out waiting
        # for a publisher. Both must exit 2 with a clear message.
        if importlib.util.find_spec('rclpy') is None:
            self.assertIn('inside the running container', err.getvalue())
        else:
            self.assertIn('no message on', err.getvalue())


if __name__ == '__main__':
    unittest.main()
