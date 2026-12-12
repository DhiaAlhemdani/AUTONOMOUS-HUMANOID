#!/usr/bin/env python3
"""Offline map-accuracy diagnostic: exported GLIM map points vs the terrain mesh.

Computes the perpendicular point-to-triangle distance from every cloud point to
the mesh triangles after applying an explicit gauge, and reports median / RMSE /
P95 overall and in horizontal-radius bins around an origin. This is absolute
map *geometry* accuracy; it is not trajectory error and not loop-closure
accuracy, and every reported number depends on the stated gauge, ROI and
cutoff - state them together.

The cloud (GLIM map frame) and the mesh (simulator truth frame, e.g. the
exported mars_terrain.obj) live in different frames. The gauge is the spawn
pose - the first ground-truth pose, when map and odom still coincide - passed
as --T-cloud-mesh-quat (translation xyz + quaternion xyzw, tf2_echo order) or
as a row-major matrix via --T-cloud-mesh (map points into the mesh frame);
--T-mesh-cloud takes the opposite direction and is inverted internally. Do not
use a mid-run map-to-ground-truth relay value: it tracks the current
map-to-odom for display and changes as GLIM corrects.

Inputs: a PLY point cloud (ASCII or binary little/big-endian, as exported by
GLIM's offline viewer) or whitespace/comma-separated XYZ text; an OBJ mesh
(optionally gzipped). Read-only, standard library only.

Example (identity gauge - only valid if the cloud is already in the mesh
frame):
    python3 tools/glim_diagnostics/map_accuracy.py \
      --points exported-map.ply --mesh models/mars/mars_terrain.obj.gz \
      --T-cloud-mesh identity --bins 5 10 20 40 --max-distance 10
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import struct
import sys
from array import array
from pathlib import Path

try:
    from plane_profile import read_header
except ImportError:  # loaded by path from tests
    import importlib.util
    _spec = importlib.util.spec_from_file_location(
        'plane_profile', Path(__file__).resolve().with_name('plane_profile.py'))
    _pp = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_pp)
    read_header = _pp.read_header


# ----------------------------------------------------------------- transforms
def _validate_rigid(vals):
    """Reject non-finite or non-rigid row-major 4x4 transforms."""
    if not all(math.isfinite(v) for v in vals):
        raise argparse.ArgumentTypeError('transform has non-finite values')
    if abs(vals[12]) > 1e-6 or abs(vals[13]) > 1e-6 or abs(vals[14]) > 1e-6 \
            or abs(vals[15] - 1.) > 1e-6:
        raise argparse.ArgumentTypeError('bottom row must be 0 0 0 1')
    rows = (vals[0:3], vals[4:7], vals[8:11])
    for row in rows:
        if abs(sum(c * c for c in row) - 1.) > 1e-3:
            raise argparse.ArgumentTypeError(
                'rotation rows must be unit length (rigid transform, no scale)')
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))
    if abs(dot(rows[0], rows[1])) > 1e-3 or abs(dot(rows[0], rows[2])) > 1e-3 \
            or abs(dot(rows[1], rows[2])) > 1e-3:
        raise argparse.ArgumentTypeError('rotation rows must be orthogonal')
    det = (rows[0][0] * (rows[1][1] * rows[2][2] - rows[1][2] * rows[2][1])
           - rows[0][1] * (rows[1][0] * rows[2][2] - rows[1][2] * rows[2][0])
           + rows[0][2] * (rows[1][0] * rows[2][1] - rows[1][1] * rows[2][0]))
    if abs(det - 1.) > 1e-3:
        raise argparse.ArgumentTypeError('rotation determinant must be +1')
    return vals


def matrix16(text):
    """Parse a row-major 4x4 rigid transform from 16 comma/space numbers."""
    if text.strip().lower() == 'identity':
        return [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.]
    try:
        vals = [float(x) for x in text.replace(',', ' ').split()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            'transform must be 16 numbers or "identity"') from exc
    if len(vals) != 16:
        raise argparse.ArgumentTypeError(
            f'expected 16 transform numbers, got {len(vals)}')
    return _validate_rigid(vals)


def quat7(tx, ty, tz, qx, qy, qz, qw):
    """Build a rigid transform from translation xyz + quaternion xyzw."""
    vals = [float(v) for v in (tx, ty, tz, qx, qy, qz, qw)]
    if not all(math.isfinite(v) for v in vals):
        raise argparse.ArgumentTypeError('gauge has non-finite values')
    tx, ty, tz, qx, qy, qz, qw = vals
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-9:
        raise argparse.ArgumentTypeError('quaternion norm is zero')
    qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm
    matrix = [
        1. - 2. * (qy * qy + qz * qz), 2. * (qx * qy - qz * qw),
        2. * (qx * qz + qy * qw), tx,
        2. * (qx * qy + qz * qw), 1. - 2. * (qx * qx + qz * qz),
        2. * (qy * qz - qx * qw), ty,
        2. * (qx * qz - qy * qw), 2. * (qy * qz + qx * qw),
        1. - 2. * (qx * qx + qy * qy), tz,
        0., 0., 0., 1.,
    ]
    return _validate_rigid(matrix)


def invert_rigid(vals):
    """Invert a row-major rigid [R t; 0 1] transform."""
    r = [vals[0:3], vals[4:7], vals[8:11]]
    t = (vals[3], vals[7], vals[11])
    out = [0.] * 16
    for i in range(3):
        for j in range(3):
            out[4 * i + j] = r[j][i]
        out[4 * i + 3] = -sum(r[j][i] * t[j] for j in range(3))
    out[15] = 1.
    return out


def apply_rigid(vals, p):
    x, y, z = p
    return (vals[0] * x + vals[1] * y + vals[2] * z + vals[3],
            vals[4] * x + vals[5] * y + vals[6] * z + vals[7],
            vals[8] * x + vals[9] * y + vals[10] * z + vals[11])


# -------------------------------------------------------------------- inputs
def load_points(path):
    """Load x/y/z points from PLY or whitespace/comma-separated text."""
    suffix = Path(path).suffix.lower()
    if suffix == '.ply':
        with open(path, 'rb') as stream:
            encoding, count, properties = read_header(stream)
            names = [name for name, _ in properties]
            indices = [names.index(key) for key in 'xyz']
            unpacker = None
            if encoding != 'ascii':
                unpacker = struct.Struct(
                    ('<' if encoding == 'binary_little_endian' else '>')
                    + ''.join(fmt for _, fmt in properties))
            points = []
            for _ in range(count):
                if unpacker:
                    raw = stream.read(unpacker.size)
                    if len(raw) != unpacker.size:
                        raise ValueError('truncated binary vertices')
                    values = unpacker.unpack(raw)
                else:
                    raw = stream.readline(1024 * 1024 + 1)
                    if not raw or len(raw) > 1024 * 1024:
                        raise ValueError('truncated or oversized ASCII vertex')
                    values = raw.split()
                    if len(values) != len(properties):
                        raise ValueError('invalid ASCII vertex property count')
                p = tuple(float(values[i]) for i in indices)
                if not all(math.isfinite(v) for v in p):
                    continue
                points.append(p)
            return points
    if suffix in ('.xyz', '.txt', '.csv'):
        points = []
        with open(path, 'rt', encoding='utf-8', errors='replace') as stream:
            for lineno, line in enumerate(stream, 1):
                text = line.split('#', 1)[0].replace(',', ' ').strip()
                if not text:
                    continue
                parts = text.split()
                if len(parts) < 3:
                    raise ValueError(f'{path}:{lineno}: expected x y z')
                p = (float(parts[0]), float(parts[1]), float(parts[2]))
                if not all(math.isfinite(v) for v in p):
                    continue
                points.append(p)
        return points
    raise ValueError(f'unsupported points format: {path} '
                     '(use .ply, .xyz, .txt or .csv)')


def load_mesh(path):
    """Load OBJ triangles (gzipped or plain) into a flat array of9-tuples."""
    text = None
    with open(path, 'rb') as probe:
        gzipped = probe.read(2) == b'\x1f\x8b'
    if gzipped:
        text = gzip.open(path, 'rt', encoding='utf-8', errors='replace')
    else:
        text = open(path, 'rt', encoding='utf-8', errors='replace')
    verts = []
    tris = array('d')
    faces =0
    with text as stream:
        for line in stream:
            if line.startswith('v '):
                parts = line.split()
                if len(parts) < 4:
                    raise ValueError('malformed vertex line')
                v = (float(parts[1]), float(parts[2]), float(parts[3]))
                if not all(math.isfinite(c) for c in v):
                    raise ValueError('non-finite mesh vertex')
                verts.append(v)
            elif line.startswith('f '):
                corners = []
                for token in line.split()[1:]:
                    head = token.split('/')[0]
                    if not head:
                        raise ValueError('malformed face corner')
                    index = int(head)
                    if index < 0:
                        index = len(verts) + index + 1
                    if not (1 <= index <= len(verts)):
                        raise ValueError('face references missing vertex')
                    corners.append(verts[index - 1])
                if len(corners) < 3:
                    raise ValueError('face has fewer than3 corners')
                for k in range(1, len(corners) -1):  # fan triangulation
                    for v in (corners[0], corners[k], corners[k +1]):
                        tris.extend(v)
                    faces +=1
    if faces ==0:
        raise ValueError(f'mesh has no faces: {path}')
    return tris, faces


# -------------------------------------------------------- geometry: distance
def _closest_on_triangle2(p, a, b, c):
    """Squared perpendicular distance from p to triangle (a, b, c)."""
    ab = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    ac = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
    ap = (p[0] - a[0], p[1] - a[1], p[2] - a[2])
    d1 = ab[0] * ap[0] + ab[1] * ap[1] + ab[2] * ap[2]
    d2 = ac[0] * ap[0] + ac[1] * ap[1] + ac[2] * ap[2]
    if d1 <= 0. and d2 <= 0.:
        q = a
    else:
        bp = (p[0] - b[0], p[1] - b[1], p[2] - b[2])
        d3 = ab[0] * bp[0] + ab[1] * bp[1] + ab[2] * bp[2]
        d4 = ac[0] * bp[0] + ac[1] * bp[1] + ac[2] * bp[2]
        if d3 >= 0. and d4 <= d3:
            q = b
        elif d1 * d4 - d3 * d2 <= 0. and d1 >= 0. and d3 <= 0.:
            v = d1 / (d1 - d3)
            q = (a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2])
        else:
            cp = (p[0] - c[0], p[1] - c[1], p[2] - c[2])
            d5 = ab[0] * cp[0] + ab[1] * cp[1] + ab[2] * cp[2]
            d6 = ac[0] * cp[0] + ac[1] * cp[1] + ac[2] * cp[2]
            if d6 >= 0. and d5 <= d6:
                q = c
            elif d5 * d2 - d1 * d6 <= 0. and d2 >= 0. and d6 <= 0.:
                w = d2 / (d2 - d6)
                q = (a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2])
            elif d3 * d6 - d5 * d4 <= 0. and (d4 - d3) >= 0. and (d5 - d6) >= 0.:
                w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
                q = (b[0] + w * (c[0] - b[0]),
                     b[1] + w * (c[1] - b[1]),
                     b[2] + w * (c[2] - b[2]))
            else:
                denom = 1. / ((d3 * d6 - d5 * d4) + (d1 * d4 - d3 * d2)
                              + (d5 * d2 - d1 * d6))
                v = (d5 * d2 - d1 * d6) * denom
                w = (d1 * d4 - d3 * d2) * denom
                q = (a[0] + v * ab[0] + w * ac[0],
                     a[1] + v * ab[1] + w * ac[1],
                     a[2] + v * ab[2] + w * ac[2])
    dx, dy, dz = p[0] - q[0], p[1] - q[1], p[2] - q[2]
    return dx * dx + dy * dy + dz * dz


def point_triangle_distance(p, a, b, c):
    """Perpendicular distance from point p to triangle (a, b, c), in metres."""
    return math.sqrt(_closest_on_triangle2(p, a, b, c))


class MeshIndex:
    """XY-bucketed triangle index with ring search and an exact early exit."""

    def __init__(self, tris, cell_size=2.0, giant_cells=1024):
        if cell_size <= 0:
            raise ValueError('cell size must be positive')
        self.tris = tris
        self.cell = float(cell_size)
        self.buckets = {}
        self.giant = []
        total = len(tris) // 9
        for i in range(total):
            base = 9 * i
            xs = (tris[base], tris[base + 3], tris[base + 6])
            ys = (tris[base + 1], tris[base + 4], tris[base + 7])
            ix0, ix1 = math.floor(min(xs) / self.cell), math.floor(max(xs) / self.cell)
            iy0, iy1 = math.floor(min(ys) / self.cell), math.floor(max(ys) / self.cell)
            if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) > giant_cells:
                self.giant.append(i)
                continue
            for ix in range(ix0, ix1 + 1):
                for iy in range(iy0, iy1 + 1):
                    self.buckets.setdefault((ix, iy), []).append(i)

    def _distance2(self, p, i):
        base = 9 * i
        t = self.tris
        return _closest_on_triangle2(
            p, (t[base], t[base + 1], t[base + 2]),
            (t[base + 3], t[base + 4], t[base + 5]),
            (t[base + 6], t[base + 7], t[base + 8]))

    def closest(self, p, max_distance):
        """Perpendicular distance to the nearest triangle within max_distance,
        or None when nothing is close enough (outlier / void)."""
        if not math.isfinite(max_distance) or max_distance <= 0:
            raise ValueError('max distance must be positive')
        best2 = max_distance * max_distance
        found = False
        ix = math.floor(p[0] / self.cell)
        iy = math.floor(p[1] / self.cell)
        for i in self.giant:
            d2 = self._distance2(p, i)
            if d2 < best2:
                best2, found = d2, True
        max_ring = math.ceil(max_distance / self.cell)
        for ring in range(max_ring + 1):
            for cx in range(ix - ring, ix + ring + 1):
                for cy in range(iy - ring, iy + ring + 1):
                    if max(abs(cx - ix), abs(cy - iy)) != ring:
                        continue
                    for i in self.buckets.get((cx, cy), ()):
                        d2 = self._distance2(p, i)
                        if d2 < best2:
                            best2, found = d2, True
            # Any triangle whose closest point beats best2 must live in a cell
            # within ceil(best / cell) rings; once scanned, nothing can change.
            if found and math.ceil(math.sqrt(best2) / self.cell) <= ring:
                break
        return math.sqrt(best2) if found else None


# ------------------------------------------------------------------ reporting
def stats(values):
    if not values:
        return None
    ordered = sorted(values)
    n = len(ordered)
    return {
        'count': n,
        'mean_m': sum(ordered) / n,
        'rmse_m': math.sqrt(sum(v * v for v in ordered) / n),
        'median_m': ordered[n // 2] if n % 2
        else .5 * (ordered[n // 2 - 1] + ordered[n // 2]),
        'p95_m': ordered[min(n - 1, math.ceil(.95 * n) - 1)],
        'max_m': ordered[-1],
    }


def measure(points, mesh_path, gauge, bounds=None, origin=(0., 0.),
            bins=(5., 10., 20., 40.), max_distance=10., cell_size=2.,
            sample=1):
    if sample < 1:
        raise ValueError('sample must be >=1')
    edges = tuple(float(b) for b in bins)
    if not edges or any(not math.isfinite(b) or b <= 0 for b in edges) \
            or tuple(sorted(edges)) != edges:
        raise ValueError('bin edges must be positive and increasing')
    if max_distance <= 0:
        raise ValueError('max distance must be positive')
    tris, faces = load_mesh(mesh_path)
    index = MeshIndex(tris, cell_size)
    considered = matched = unmatched = 0
    distances = []
    radii = []
    for i, p in enumerate(points):
        if i % sample:
            continue
        q = apply_rigid(gauge, p)
        if bounds is not None and not all(
                bounds[2 * k] <= q[k] < bounds[2 * k + 1] for k in range(3)):
            continue
        considered += 1
        d = index.closest(q, max_distance)
        if d is None:
            unmatched += 1
            continue
        matched += 1
        distances.append(d)
        radii.append(math.hypot(q[0] - origin[0], q[1] - origin[1]))
    radius_bins = []
    for lo, hi in zip((0.,) + edges[:-1], edges + (math.inf,)):
        members = [d for r, d in zip(radii, distances) if lo <= r < hi]
        if not members:
            continue
        radius_bins.append({
            'lower_m': lo,
            'upper_m': None if hi is math.inf else hi,
            **stats(members),
        })
    return {
        'tool': 'map_accuracy',
        'mesh_triangles': faces,
        'points_total': len(points),
        'points_considered': considered,
        'sample_stride': sample,
        'matched': matched,
        'unmatched_beyond_max_distance': unmatched,
        'gauge_matrix_row_major': list(gauge),
        'bounds_xyz_mesh_frame': list(bounds) if bounds else None,
        'origin_xy_m': list(origin),
        'bin_edges_m': list(edges),
        'max_distance_m': float(max_distance),
        'cell_size_m': float(cell_size),
        'overall': stats(distances),
        'bins_by_radius': radius_bins,
        'note': ('Perpendicular point-to-mesh distance after the stated gauge: '
                 'map geometry accuracy only - not trajectory error and not '
                 'loop-closure accuracy. Unmatched points beyond '
                 'max_distance are excluded from the statistics; state gauge, '
                 'bounds, origin, bins and cutoff with any reported number.'),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--points', required=True,
                        help='map cloud: .ply export or .xyz/.txt/.csv text')
    parser.add_argument('--mesh', required=True,
                        help='terrain mesh OBJ (gzipped or plain)')
    gauge = parser.add_mutually_exclusive_group(required=True)
    gauge.add_argument('--T-cloud-mesh', type=matrix16, metavar='MATRIX16',
                       help='row-major 4x4 taking cloud points into the mesh '
                            'frame ("identity" allowed)')
    gauge.add_argument('--T-mesh-cloud', type=matrix16, metavar='MATRIX16',
                       help='opposite direction; inverted internally')
    gauge.add_argument('--T-cloud-mesh-quat', nargs=7,
                       metavar=('TX', 'TY', 'TZ', 'QX', 'QY', 'QZ', 'QW'),
                       help='same gauge as translation xyz + quaternion xyzw '
                            '(tf2_echo / spawn-pose order)')
    parser.add_argument('--bounds', nargs=6, type=float, default=None,
                        metavar=('XMIN', 'XMAX', 'YMIN', 'YMAX', 'ZMIN', 'ZMAX'),
                        help='optional ROI in the mesh frame (after the gauge)')
    parser.add_argument('--origin', nargs=2, type=float, default=(0., 0.),
                        metavar=('X', 'Y'),
                        help='radius-bin origin in the mesh frame (default: 0 0)')
    parser.add_argument('--bins', nargs='+', type=float,
                        default=[5., 10., 20., 40.],
                        help='radius bin edges in metres (default: 5 10 20 40)')
    parser.add_argument('--max-distance', type=float, default=10.,
                        help='cutoff: nearest triangle must be within this '
                             'many metres (default: 10)')
    parser.add_argument('--cell-size', type=float, default=2.,
                        help='XY bucket size in metres (default: 2)')
    parser.add_argument('--sample', type=int, default=1,
                        help='use every Nth point (default: 1)')
    args = parser.parse_args(argv)
    try:
        if args.bounds is not None and any(
                args.bounds[i] >= args.bounds[i + 1] for i in (0, 2, 4)):
            raise ValueError('each bound must be smaller than its upper bound')
        if len(set(args.bins)) != len(args.bins):
            raise ValueError('bin edges must be distinct')
        if args.T_cloud_mesh is not None:
            gauge_matrix = args.T_cloud_mesh
        elif args.T_cloud_mesh_quat is not None:
            gauge_matrix = quat7(*args.T_cloud_mesh_quat)
        else:
            gauge_matrix = invert_rigid(args.T_mesh_cloud)
        points = load_points(args.points)
        result = measure(points, args.mesh, gauge_matrix,
                         bounds=args.bounds, origin=tuple(args.origin),
                         bins=tuple(args.bins),
                         max_distance=args.max_distance,
                         cell_size=args.cell_size, sample=args.sample)
        result['points_file'] = args.points
        result['mesh_file'] = args.mesh
    except (OSError, ValueError, OverflowError, struct.error,
            argparse.ArgumentTypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
