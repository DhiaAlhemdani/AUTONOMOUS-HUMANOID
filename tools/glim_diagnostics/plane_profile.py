#!/usr/bin/env python3
"""Profile point positions along one axis in a manually selected PLY region.

This is an offline geometry diagnostic, not automatic surface segmentation or
an absolute accuracy measurement. Supports scalar-vertex ASCII and binary PLY.
"""
import argparse
import json
import math
import struct


PLY_TYPES = {'char': 'b', 'int8': 'b', 'uchar': 'B', 'uint8': 'B',
             'short': 'h', 'int16': 'h', 'ushort': 'H', 'uint16': 'H',
             'int': 'i', 'int32': 'i', 'uint': 'I', 'uint32': 'I',
             'float': 'f', 'float32': 'f', 'double': 'd', 'float64': 'd'}


def read_header(stream):
    if stream.readline().strip() != b'ply':
        raise ValueError('not a PLY file')
    encoding = None
    element = None
    count = None
    properties = []
    for _ in range(10000):
        raw = stream.readline(4097)
        if not raw or len(raw) > 4096:
            raise ValueError('truncated or oversized PLY header')
        try:
            words = raw.decode('ascii').strip().split()
        except UnicodeDecodeError as exc:
            raise ValueError('non-ASCII PLY header') from exc
        if not words or words[0] in ('comment', 'obj_info'):
            continue
        if words[0] == 'format':
            if len(words) != 3 or words[2] != '1.0' or words[1] not in ('ascii', 'binary_little_endian', 'binary_big_endian'):
                raise ValueError('unsupported PLY format')
            encoding = words[1]
        elif words[0] == 'element':
            if len(words) != 3:
                raise ValueError('invalid PLY element')
            element = words[1]
            n = int(words[2])
            if n < 0:
                raise ValueError('negative element count')
            if element == 'vertex':
                if count is not None:
                    raise ValueError('duplicate vertex element')
                count = n
            elif count is None and n:
                raise ValueError('vertex must be the first nonempty element')
        elif words[0] == 'property' and element == 'vertex':
            if len(words) != 3 or words[1] not in PLY_TYPES:
                raise ValueError('only scalar vertex properties are supported')
            properties.append((words[2], PLY_TYPES[words[1]]))
        elif words[0] == 'end_header':
            names = [p[0] for p in properties]
            if encoding is None or count is None or any(names.count(axis) != 1 for axis in ('x', 'y', 'z')):
                raise ValueError('missing format, vertices, or unique x/y/z properties')
            return encoding, count, properties
    raise ValueError('PLY header too long')


def profile(stream, axis, bounds, bin_size):
    if axis not in 'xyz' or len(axis) != 1 or len(bounds) != 6:
        raise ValueError('expected x, y, or z and six bounds')
    if not math.isfinite(bin_size) or bin_size <= 0 or not all(math.isfinite(v) for v in bounds):
        raise ValueError('bounds and bin size must be finite, and bin size positive')
    if any(bounds[i] >= bounds[i+1] for i in (0, 2, 4)):
        raise ValueError('each lower bound must be smaller than its upper bound')
    direction = 'xyz'.index(axis)
    lower, upper = bounds[2 * direction:2 * direction + 2]
    bins = math.ceil((upper - lower) / bin_size)
    if not 1 <= bins <= 4096:
        raise ValueError('histogram must have between 1 and 4096 bins')
    encoding, count, properties = read_header(stream)
    indices = [[name for name, _ in properties].index(key) for key in 'xyz']
    unpacker = None
    if encoding != 'ascii':
        unpacker = struct.Struct(('<' if encoding == 'binary_little_endian' else '>') + ''.join(fmt for _, fmt in properties))
    counts = [0] * bins
    invalid = inside = 0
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
            invalid += 1
            continue
        if all(bounds[2*i] <= p[i] < bounds[2*i+1] for i in range(3)):
            inside += 1
            index = min(bins - 1, int((p[direction] - lower) / bin_size))
            counts[index] += 1
    return {'format': encoding, 'vertex_count': count, 'nonfinite_vertices': invalid,
            'roi_points': inside, 'axis': axis, 'bounds_xyz_min_max': list(bounds),
            'bin_size_m': bin_size,
            'nonempty_bins': [{'lower_m': lower + i * bin_size,
                               'upper_m': min(upper, lower + (i + 1) * bin_size), 'points': n}
                              for i, n in enumerate(counts) if n],
            'note': 'Manual ROI and map coordinates; peaks are not proof of duplicated surfaces or absolute error.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ply')
    parser.add_argument('--axis', required=True, choices=['x', 'y', 'z'], help='axis approximately normal to surface')
    parser.add_argument('--bounds', required=True, nargs=6, type=float, metavar=('XMIN', 'XMAX', 'YMIN', 'YMAX', 'ZMIN', 'ZMAX'))
    parser.add_argument('--bin-size', type=float, default=.02, help='histogram resolution in metres')
    args = parser.parse_args()
    try:
        with open(args.ply, 'rb') as stream:
            result = profile(stream, args.axis, args.bounds, args.bin_size)
    except (OSError, ValueError, OverflowError, struct.error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
