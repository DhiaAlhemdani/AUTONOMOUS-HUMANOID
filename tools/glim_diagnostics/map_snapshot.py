#!/usr/bin/env python3
"""Capture GLIM's live global map topic to a PLY file for offline evaluation.

The runtime image builds GLIM without its offline viewer
(-DBUILD_WITH_VIEWER=OFF), so the export path for map-accuracy evaluation is
the live /glim_ros/map topic (transient-local, republished every 10 s). Run
this script INSIDE the running container: it keeps the largest cloud seen
within --window seconds and writes an ASCII PLY with x/y/z vertex properties,
which map_accuracy.py and plane_profile.py read directly. Non-finite points
are dropped and counted (they would otherwise poison downstream JSON).

Host example (while ./docker/run-glim-mars.sh is up, second terminal):

    docker cp tools/glim_diagnostics/map_snapshot.py g1-sim:/tmp/
    docker exec g1-sim /glim-gpu-entrypoint.sh python3 /tmp/map_snapshot.py \\
      --output /data/map-snapshot.ply --window 15
    docker cp g1-sim:/data/map-snapshot.ply ./map-snapshot.ply

The entrypoint is not optional: docker exec skips the image ENTRYPOINT, and
without it python3 cannot import rclpy (the entrypoint sources ROS and the
workspace before exec'ing the command).

The layout decode and PLY writer are importable without rclpy for tests; the
subscription path imports rclpy lazily and must run in a ROS environment.
"""
import argparse
import json
import math
import struct
import sys
import time

FLOAT32 = 7


def xyz_layout(msg):
    """Validate a PointCloud2 and return the x/y/z byte offsets."""
    if getattr(msg, 'is_bigendian', False):
        raise ValueError('big-endian point clouds are unsupported')
    by_name = {}
    for field in msg.fields:
        if field.name in ('x', 'y', 'z'):
            if field.name in by_name:
                raise ValueError(f'duplicate {field.name} field')
            by_name[field.name] = field
    if set(by_name) != {'x', 'y', 'z'}:
        raise ValueError('cloud must provide x, y and z fields')
    offsets = {}
    for name, field in by_name.items():
        if field.datatype != FLOAT32 or field.count != 1:
            raise ValueError(f'field {name} must be a single float32')
        if field.offset < 0 or field.offset + 4 > msg.point_step:
            raise ValueError(f'field {name} offset outside point_step')
        offsets[name] = field.offset
    width, height = int(msg.width), int(msg.height)
    if width < 0 or height < 0 or msg.point_step <= 0:
        raise ValueError('invalid cloud dimensions')
    if msg.row_step < width * msg.point_step:
        raise ValueError('row_step smaller than a row of points')
    if len(msg.data) < msg.row_step * (height - 1 if height else 0) \
            + width * msg.point_step:
        raise ValueError('data shorter than the declared layout')
    return offsets


def decode_xyz(msg):
    """Decode finite (x, y, z) tuples from a PointCloud2 message.

    Returns (points, nonfinite_skipped). Layout problems raise ValueError.
    """
    offsets = xyz_layout(msg)
    ox, oy, oz = offsets['x'], offsets['y'], offsets['z']
    data = memoryview(msg.data)
    points = []
    skipped = 0
    for row in range(int(msg.height)):
        base = row * msg.row_step
        for col in range(int(msg.width)):
            start = base + col * msg.point_step
            x = _unpack_at(data, start + ox)
            y = _unpack_at(data, start + oy)
            z = _unpack_at(data, start + oz)
            if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
                points.append((x, y, z))
            else:
                skipped += 1
    return points, skipped


def _unpack_at(data, offset):
    return struct.unpack_from('<f', data, offset)[0]


def write_ply(path, points):
    """Write an ASCII PLY with x/y/z float vertex properties."""
    with open(path, 'w') as fh:
        fh.write('ply\nformat ascii 1.0\n'
                 f'element vertex {len(points)}\n'
                 'property float x\nproperty float y\nproperty float z\n'
                 'end_header\n')
        for x, y, z in points:
            fh.write(f'{x:.6f} {y:.6f} {z:.6f}\n')


def capture(topic, window_s):
    """Subscribe to topic and return the largest PointCloud2 seen in window_s."""
    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import PointCloud2
    except ImportError as exc:
        raise RuntimeError(
            'rclpy is unavailable: docker exec skips the image entrypoint '
            'that sources ROS - run as: docker exec g1-sim '
            '/glim-gpu-entrypoint.sh python3 /tmp/map_snapshot.py ...') from exc
    rclpy.init()
    node = Node('map_snapshot')
    best = {'msg': None, 'points': -1}
    # Match the publisher: transient-local (latched) + reliable, so a late
    # subscriber immediately receives the latest throttled map publish.
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     reliability=ReliabilityPolicy.RELIABLE)

    def callback(msg):
        count = int(msg.width) * int(msg.height)
        if count > best['points']:
            best['msg'], best['points'] = msg, count

    subscription = node.create_subscription(PointCloud2, topic, callback, qos)
    try:
        deadline = time.monotonic() + window_s
        while time.monotonic() < deadline and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.2)
    finally:
        node.destroy_subscription(subscription)
        node.destroy_node()
        rclpy.shutdown()
    if best['msg'] is None:
        raise RuntimeError(
            f'no message on {topic} within {window_s} s - is the stack up '
            'and GLIM publishing? (topic list: ros2 topic list | grep map)')
    return best['msg']


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--topic', default='/glim_ros/map',
                        help='PointCloud2 map topic (default: /glim_ros/map)')
    parser.add_argument('--output', default='/data/map-snapshot.ply',
                        help='destination PLY path inside the container '
                             '(default: /data/map-snapshot.ply)')
    parser.add_argument('--window', type=float, default=15.,
                        help='seconds to listen; the largest cloud wins '
                             '(default: 15; topic throttles to one publish '
                             'per 10 s)')
    args = parser.parse_args(argv)
    try:
        msg = capture(args.topic, args.window)
        points, skipped = decode_xyz(msg)
        if not points:
            raise ValueError('cloud contains no finite points')
        write_ply(args.output, points)
    except (RuntimeError, ValueError, OSError, struct.error) as exc:
        parser.error(str(exc))
    result = {
        'tool': 'map_snapshot',
        'topic': args.topic,
        'output': args.output,
        'window_s': args.window,
        'frame_id': str(msg.header.frame_id),
        'points_written': len(points),
        'nonfinite_skipped': skipped,
        'note': ('Snapshot of the live map topic for offline evaluation; '
                 'state topic, window and frame with any downstream number.'),
    }
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
