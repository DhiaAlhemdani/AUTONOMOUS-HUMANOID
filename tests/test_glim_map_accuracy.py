"""ROS-free tests for the offline map-accuracy diagnostic."""
import contextlib
import gzip
import importlib.util
import io
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

path = Path(__file__).resolve().parents[1] / 'tools/glim_diagnostics/map_accuracy.py'
spec = importlib.util.spec_from_file_location('map_accuracy', path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

SQUARE = '''v 0 0 0
v 2 0 0
v 2 2 0
v 0 2 0
f 1 2 3
f 1 3 4
'''

IDENTITY = 'identity'
TRANSLATE_Z_MINUS_3 = '1 0 0 0 0 1 0 0 0 0 1 -3 0 0 0 1'
TRANSLATE_Z_PLUS_3 = '1 0 0 0 0 1 0 0 0 0 1 3 0 0 0 1'
ROT_Z_90 = '0 -1 0 0 1 0 0 0 0 0 1 0 0 0 0 1'


def run_main(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = m.main(argv)
    assert code == 0
    return json.loads(out.getvalue())


class PointTriangleDistanceTest(unittest.TestCase):
    def setUp(self):
        self.a, self.b, self.c = (0., 0., 0.), (1., 0., 0.), (0., 1., 0.)

    def test_face_edge_and_vertex_regions(self):
        cases = [
            ((0.2, 0.2, 0.5), 0.5),      # face region: vertical offset
            ((0.25, 0.25, 0.), 0.),      # on the face
            ((2., 0., 0.), 1.),          # vertex B
            ((-1., -1., 0.), math.sqrt(2.)),  # vertex A
            ((0.5, -1., 0.), 1.),        # edge AB
            ((1., 1., 0.), math.sqrt(0.5)),   # edge BC
        ]
        for point, expected in cases:
            with self.subTest(point=point):
                self.assertAlmostEqual(
                    m.point_triangle_distance(point, self.a, self.b, self.c),
                    expected, places=9)

    def test_sloped_plane_reports_perpendicular_not_vertical(self):
        # Plane z = y through (0,0,0), (2,0,0), (0,2,2): a1 m vertical offset
        # is a1/sqrt(2) m perpendicular distance on this45 degree slope.
        d = m.point_triangle_distance(
            (0.5, 0.5, 1.5), (0., 0., 0.), (2., 0., 0.), (0., 2., 2.))
        self.assertAlmostEqual(d, 1. / math.sqrt(2.), places=9)


class MeshIndexTest(unittest.TestCase):
    def test_ring_search_finds_nearest_and_respects_cutoff(self):
        tris = m.array('d')
        for v in ((0., 0., 0.), (10., 0., 0.), (10., 10., 0.),
                  (0., 0., 0.), (10., 10., 0.), (0., 10., 0.)):
            tris.extend(v)
        index = m.MeshIndex(tris, cell_size=2.)
        self.assertAlmostEqual(index.closest((5., 5., 0.7), 10.), 0.7, places=9)
        self.assertAlmostEqual(index.closest((15., 0., 0.), 10.),
                               math.sqrt(25.), places=9)
        self.assertIsNone(index.closest((100., 0., 0.), 10.))


class EndToEndTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.mesh = root / 'mesh.obj'
        self.mesh.write_text(SQUARE)
        self.points = root / 'map.xyz'
        self.points.write_text(
            '0.5 0.5 0.0\n1.0 1.0 0.0\n1.5 1.5 0.0\n'
            '0.5 0.5 0.5\n1.0 1.0 0.5\n1.5 0.5 0.5\n'
            '0.5 1.5 0.5\n1.0 0.5 0.5\n')

    def test_identity_gauge_exact_statistics(self):
        result = run_main(['--points', str(self.points), '--mesh', str(self.mesh),
                           '--T-cloud-mesh', IDENTITY])
        self.assertEqual(result['matched'], 8)
        self.assertEqual(result['unmatched_beyond_max_distance'], 0)
        self.assertEqual(result['mesh_triangles'], 2)
        overall = result['overall']
        self.assertAlmostEqual(overall['mean_m'], 2.5 / 8., places=12)
        self.assertAlmostEqual(overall['rmse_m'], math.sqrt(1.25 / 8.), places=12)
        self.assertAlmostEqual(overall['median_m'], 0.5, places=12)
        self.assertAlmostEqual(overall['p95_m'], 0.5, places=12)
        self.assertAlmostEqual(overall['max_m'], 0.5, places=12)
        self.assertEqual(len(result['bins_by_radius']), 1)
        self.assertEqual(result['bins_by_radius'][0]['count'], 8)
        self.assertEqual(result['bins_by_radius'][0]['upper_m'], 5.)

    def test_gauge_directions_and_rotation(self):
        shifted = Path(self.tmp.name) / 'shifted.xyz'
        shifted.write_text(
            '0.5 0.5 3.0\n1.0 1.0 3.0\n1.5 1.5 3.0\n'
            '0.5 0.5 3.5\n1.0 1.0 3.5\n1.5 0.5 3.5\n'
            '0.5 1.5 3.5\n1.0 0.5 3.5\n')
        direct = run_main(['--points', str(shifted), '--mesh', str(self.mesh),
                           '--T-cloud-mesh', TRANSLATE_Z_MINUS_3])
        inverted = run_main(['--points', str(shifted), '--mesh', str(self.mesh),
                             '--T-mesh-cloud', TRANSLATE_Z_PLUS_3])
        self.assertAlmostEqual(direct['overall']['rmse_m'],
                               math.sqrt(1.25 / 8.), places=12)
        self.assertAlmostEqual(inverted['overall']['rmse_m'],
                               direct['overall']['rmse_m'], places=12)
        quat = run_main(['--points', str(shifted), '--mesh', str(self.mesh),
                         '--T-cloud-mesh-quat',
                         '0', '0', '-3', '0', '0', '0', '1'])
        self.assertAlmostEqual(quat['overall']['rmse_m'],
                               direct['overall']['rmse_m'], places=12)
        rotated = Path(self.tmp.name) / 'rotated.xyz'
        rotated.write_text('1 -1 0.5\n')
        result = run_main(['--points', str(rotated), '--mesh', str(self.mesh),
                           '--T-cloud-mesh', ROT_Z_90])
        self.assertAlmostEqual(result['overall']['max_m'], 0.5, places=12)

    def test_radius_bins_and_unmatched_cutoff(self):
        big = Path(self.tmp.name) / 'big.obj'
        big.write_text('v 0 0 0\nv 10 0 0\nv 10 10 0\nv 0 10 0\n'
                       'f 1 2 3\nf 1 3 4\n')
        pts = Path(self.tmp.name) / 'far.xyz'
        pts.write_text('3 0 0.4\n7 0 0.4\n15 0 0.5\n100 0 0\n')
        result = run_main(['--points', str(pts), '--mesh', str(big),
                           '--T-cloud-mesh', IDENTITY])
        self.assertEqual(result['matched'], 3)
        self.assertEqual(result['unmatched_beyond_max_distance'], 1)
        self.assertEqual([b['count'] for b in result['bins_by_radius']],
                         [1, 1, 1])
        self.assertAlmostEqual(result['overall']['max_m'],
                               math.sqrt(25.25), places=9)
        tight = run_main(['--points', str(pts), '--mesh', str(big),
                          '--T-cloud-mesh', IDENTITY, '--max-distance', '4'])
        self.assertEqual(tight['matched'], 2)
        self.assertEqual(tight['unmatched_beyond_max_distance'], 2)

    def test_bounds_roi_and_sample_stride(self):
        result = run_main(['--points', str(self.points), '--mesh', str(self.mesh),
                           '--T-cloud-mesh', IDENTITY,
                           '--bounds', '0', '2', '0', '2', '-1', '1'])
        self.assertEqual(result['points_considered'], 8)
        outside = Path(self.tmp.name) / 'outside.xyz'
        outside.write_text('1 1 0.5\n5 5 0.5\n')
        result = run_main(['--points', str(outside), '--mesh', str(self.mesh),
                           '--T-cloud-mesh', IDENTITY,
                           '--bounds', '0', '2', '0', '2', '-1', '1'])
        self.assertEqual(result['points_considered'], 1)
        self.assertEqual(result['matched'], 1)
        result = run_main(['--points', str(self.points), '--mesh', str(self.mesh),
                           '--T-cloud-mesh', IDENTITY, '--sample', '2'])
        self.assertEqual(result['points_considered'], 4)

    def test_quad_face_fan_and_gzip_mesh(self):
        quad = Path(self.tmp.name) / 'quad.obj.gz'
        with gzip.open(quad, 'wt') as fh:
            fh.write('v 0 0 0\nv 2 0 0\nv 2 2 0\nv 0 2 0\n'
                     'f 1/1/1 2/2/2 3/3/3 4/4/4\n')
        pts = Path(self.tmp.name) / 'one.xyz'
        pts.write_text('0.5 0.5 0.3\n')
        result = run_main(['--points', str(pts), '--mesh', str(quad),
                           '--T-cloud-mesh', IDENTITY])
        self.assertEqual(result['mesh_triangles'], 2)
        self.assertAlmostEqual(result['overall']['max_m'], 0.3, places=12)

    def test_invalid_inputs_exit_with_error(self):
        for bad in ('2 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1',   # scaled row
                    '1 0 0',                              # too few numbers
                    '1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 2'):   # bottom row
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                with self.assertRaises(SystemExit) as ctx:
                    m.main(['--points', str(self.points), '--mesh',
                            str(self.mesh), '--T-cloud-mesh', bad])
            self.assertEqual(ctx.exception.code, 2)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as ctx:
                m.main(['--points', str(self.points), '--mesh', str(self.mesh),
                        '--T-cloud-mesh-quat',
                        '0', '0', '0', '0', '0', '0', '0'])  # zero quaternion
        self.assertEqual(ctx.exception.code, 2)

    def test_nonfinite_points_are_skipped_not_crashing(self):
        bad = Path(self.tmp.name) / 'nan.xyz'
        bad.write_text('0.5 0.5 0.0\nnan 0 0\n1.0 1.0 0.5\n')
        result = run_main(['--points', str(bad), '--mesh', str(self.mesh),
                           '--T-cloud-mesh', IDENTITY])
        self.assertEqual(result['matched'], 2)
        self.assertEqual(result['nonfinite_points_skipped'], 1)
        # The JSON round-trip in run_main proves allow_nan=False still holds.
        self.assertAlmostEqual(result['overall']['rmse_m'],
                               math.sqrt(0.25 / 2.), places=12)

    def test_mesh_without_faces_is_rejected(self):
        empty = Path(self.tmp.name) / 'empty.obj'
        empty.write_text('v 0 0 0\nv 1 0 0\n')
        with self.assertRaises(ValueError):
            m.load_mesh(empty)


class PointLoadingTest(unittest.TestCase):
    def test_ascii_and_binary_ply(self):
        with tempfile.TemporaryDirectory() as tmp:
            ascii_ply = Path(tmp) / 'a.ply'
            ascii_ply.write_bytes(
                b'ply\nformat ascii 1.0\nelement vertex 2\n'
                b'property float x\nproperty float y\nproperty float z\n'
                b'end_header\n1 2 3\n4 5 6\n')
            self.assertEqual(m.load_points(ascii_ply), [(1., 2., 3.), (4., 5., 6.)])
            bin_ply = Path(tmp) / 'b.ply'
            header = (b'ply\nformat binary_little_endian 1.0\n'
                      b'element vertex 1\nproperty uchar intensity\n'
                      b'property float z\nproperty float x\n'
                      b'property float y\nend_header\n')
            bin_ply.write_bytes(header + struct.pack('<Bfff', 7, 1.5, 0.5, -0.5))
            self.assertEqual(m.load_points(bin_ply), [(0.5, -0.5, 1.5)])

    def test_xyz_and_csv_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            xyz = Path(tmp) / 'p.xyz'
            xyz.write_text('# comment\n1 2 3\n\n4,5,6  # trailing\n')
            self.assertEqual(m.load_points(xyz), [(1., 2., 3.), (4., 5., 6.)])
            bad = Path(tmp) / 'bad.xyz'
            bad.write_text('1 2\n')
            with self.assertRaises(ValueError):
                m.load_points(bad)
            with self.assertRaises(ValueError):
                m.load_points(Path(tmp) / 'p.pcd')


if __name__ == '__main__':
    unittest.main()
