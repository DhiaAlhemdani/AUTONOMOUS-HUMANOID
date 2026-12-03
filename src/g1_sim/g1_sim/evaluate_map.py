"""Capture a live RTAB-Map cloud and compare it with the known MuJoCo scene."""

import argparse
import sys
import time

from .map_analysis import analyze, cloud_xyz, transform_points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timeout', type=float, default=45, help='Wall-clock seconds to wait (default 45)')
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error('--timeout must be positive')
    import rclpy
    from rclpy.duration import Duration
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
    from rclpy.time import Time
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import String
    from tf2_ros import Buffer, TransformListener, TransformException

    rclpy.init(args=[])
    node = Node('g1_map_evaluation')
    buffer = Buffer()
    listener = TransformListener(buffer, node)
    received, source = [], []
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(PointCloud2, '/rtabmap/cloud_map', lambda msg: received.__setitem__(slice(None), [msg]), qos)
    node.create_subscription(String, '/g1/odometry_source', lambda msg: source.__setitem__(slice(None), [msg.data]), qos)
    deadline = time.monotonic() + args.timeout
    error = 'No non-empty /rtabmap/cloud_map received'
    try:
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.2)
            if not source:
                error = 'No /g1/odometry_source; start a current ground-truth mapping run'
                continue
            if source[0] != 'ground_truth':
                raise RuntimeError('This scene evaluator requires ground-truth odom; visual odom is not the MuJoCo world frame')
            if not received or not received[0].width or not received[0].height:
                continue
            cloud = received[0]
            if cloud.header.frame_id != 'map':
                error = f'Expected cloud frame map, got {cloud.header.frame_id!r}'
                continue
            try:
                # The map cloud can be latched after its TF timestamp has aged out.
                # Use the latest map->odom transform; valid for a settled map only.
                transform = buffer.lookup_transform('odom', 'map', Time(), timeout=Duration(seconds=0.0))
            except TransformException as exc:
                error = f'Waiting for map-to-odom TF: {exc}'
                continue
            t, q = transform.transform.translation, transform.transform.rotation
            points = transform_points(cloud_xyz(cloud), (t.x, t.y, t.z), (q.x, q.y, q.z, q.w))
            stats = analyze(points)
            print('Live map comparison (ground-truth odometry; latest map-to-odom TF)')
            print(f'Cloud stamp: {cloud.header.stamp.sec}.{cloud.header.stamp.nanosec:09d}; '
                  f'TF stamp: {transform.header.stamp.sec}.{transform.header.stamp.nanosec:09d}')
            print(f'Finite cloud points: {stats["point_count"]}')
            print(f'Nearest known surface distance: median {stats["median_m"]:.3f} m; '
                  f'90th percentile {stats["p90_m"]:.3f} m')
            print(f'Points within 0.10 m of a known surface: {stats["within_tolerance_fraction"]:.1%}')
            print('Nearest-surface assignments (not object detections): ' +
                  ', '.join(f'{name}={count}' for name, count in stats['nearest_counts'].items()))
            print(f'Wall front (x={stats["wall_front_x_m"]:.2f} m): '
                  f'{stats["wall_hit_cells"]}/{stats["wall_total_cells"]} '
                  f'0.10 m cells contain a point within 0.10 m ({stats["wall_hit_fraction"]:.1%})')
            print('Descriptive only: includes occluded/unseen wall cells; no pass/fail or SLAM accuracy claim.')
            return
        raise RuntimeError(error)
    except (RuntimeError, ValueError) as exc:
        print(f'Map evaluation failed: {exc}', file=sys.stderr)
        raise SystemExit(1) from exc
    finally:
        del listener
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
