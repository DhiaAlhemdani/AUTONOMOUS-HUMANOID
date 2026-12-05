"""Record KISS input scans and evaluation-only truth; never publishes poses or TF."""
import argparse
import json
import sys

from .kiss_recording import Writer, scan_payload, stamp_ns, truth_tuple


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, help='New SQLite file in the SLAM run directory')
    args, ros_args = parser.parse_known_args()
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import PointCloud2
    from geometry_msgs.msg import PoseStamped

    writer = Writer(args.output)
    node = None
    clean = False
    try:
        rclpy.init(args=ros_args)
        node = Node('g1_kiss_recorder')
        def on_scan(msg):
            writer.scan(stamp_ns(msg.header.stamp), scan_payload(msg))
        def on_truth(msg):
            writer.truth(stamp_ns(msg.header.stamp), truth_tuple(msg))
        node.create_subscription(PointCloud2, '/g1/fusion/lidar_geometry', on_scan, 100)
        node.create_subscription(PoseStamped, '/g1/ground_truth/tracking_pose', on_truth, 1000)
        print('G1_KISS_RECORDING_READY ' + json.dumps({'output': args.output,
              'note': 'Only received samples are saved; truth is evaluation-only.'}), flush=True)
        try:
            rclpy.spin(node)
            clean = True
        except KeyboardInterrupt:
            clean = True
        except Exception:
            # ROS may shut down its context before spin returns during launch shutdown.
            if not rclpy.ok():
                clean = True
            else:
                raise
    except Exception as exc:
        print(f'G1_KISS_RECORDING_ERROR {exc}', file=sys.stderr, flush=True)
        raise
    finally:
        meta = writer.close(clean=clean)
        print('G1_KISS_RECORDING_CLOSED ' + json.dumps(meta, allow_nan=False), flush=True)
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
