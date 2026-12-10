"""Capture filtered IMU, ICP, IMU extrinsic TF and evaluation-only truth."""
import argparse
import json
import math
import os
import sys
import time

from .fusion_recording import write_recording


def stamp_ns(stamp):
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, help='New SQLite recording path; existing files are never overwritten')
    parser.add_argument('--duration', type=float, default=27.0)
    parser.add_argument('--timeout', type=float, default=1740.0)
    args = parser.parse_args()
    if not 1 < args.duration <= 60 or not 0 < args.timeout <= 3600:
        parser.error('duration must be >1 and <=60 seconds, timeout >0 and <=3600 seconds')
    if os.path.exists(args.output) or not os.path.isdir(os.path.dirname(os.path.abspath(args.output))):
        parser.error('Output must be a new file in an existing directory')

    import rclpy
    from rclpy.node import Node
    from rclpy.serialization import serialize_message
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu
    from std_msgs.msg import String
    from tf2_msgs.msg import TFMessage

    rclpy.init(args=[])
    node = Node('g1_fusion_recorder')
    events, config = [], []
    last = {}
    errors = []
    reached_at = [None]
    end_ns = int(round(args.duration * 1e9))

    def save(kind, msg, stamp):
        t = stamp_ns(stamp)
        if t > end_ns:
            return
        if t <= last.get(kind, 0):
            errors.append(f'Non-increasing {kind} timestamp: {t}')
            return
        last[kind] = t
        events.append((kind, t, bytes(serialize_message(msg))))

    def imu(msg):
        q = msg.orientation
        norm = math.sqrt(q.w*q.w + q.x*q.x + q.y*q.y + q.z*q.z)
        if (msg.header.frame_id != 'imu_link' or not math.isfinite(norm) or abs(norm - 1.0) > .01
                or not all(math.isfinite(x) for x in msg.orientation_covariance)
                or msg.orientation_covariance[0] < 0):
            errors.append('Invalid filtered IMU frame, quaternion or covariance')
        else:
            save('imu', msg, msg.header.stamp)

    def icp(msg):
        if msg.header.frame_id != 'odom' or msg.child_frame_id != 'g1_tracking_link':
            errors.append('Invalid ICP frame')
        else:
            save('icp', msg, msg.header.stamp)

    def truth(msg):
        if msg.header.frame_id != 'ground_truth_world':
            errors.append('Invalid ground-truth frame')
            return
        save('truth', msg, msg.header.stamp)
        if stamp_ns(msg.header.stamp) >= end_ns and reached_at[0] is None:
            reached_at[0] = time.monotonic()

    def tf(msg):
        selected = [t for t in msg.transforms if t.header.frame_id == 'g1_tracking_link' and t.child_frame_id == 'imu_link']
        if len(selected) > 1:
            errors.append('Ambiguous IMU transform')
        elif selected:
            isolated = TFMessage()
            isolated.transforms = selected
            save('tf', isolated, selected[0].header.stamp)

    def configuration(msg):
        try:
            value = json.loads(msg.data)
            if isinstance(value, dict):
                config[:] = [value]
        except (ValueError, TypeError):
            errors.append('Invalid experiment configuration')

    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    node.create_subscription(Imu, '/g1/fusion/imu', imu, 1000)
    node.create_subscription(Odometry, '/g1/fusion/icp_odom', icp, 1000)
    node.create_subscription(PoseStamped, '/g1/ground_truth/tracking_pose', truth, 1000)
    node.create_subscription(TFMessage, '/tf', tf, 1000)
    node.create_subscription(String, '/g1/fusion/test_config', configuration, qos)
    start = time.monotonic()
    try:
        while rclpy.ok() and time.monotonic() - start < args.timeout:
            rclpy.spin_once(node, timeout_sec=0.05)
            if errors:
                raise ValueError(errors[0])
            # Allow delayed ICP callbacks to arrive after the final truth sample.
            if reached_at[0] is not None and time.monotonic() - reached_at[0] >= 2.0:
                break
        if reached_at[0] is None:
            raise ValueError('Recording did not reach requested simulation duration')
        if not config or not config[-1].get('experiment_recording'):
            raise ValueError('Missing recording-enabled simulator configuration')
        meta = write_recording(args.output, events, {'duration_s': args.duration, 'test_config': config[-1],
                               'notes': 'CDR samples observed by recorder; coverage checks do not prove no delivery loss. Truth is evaluation-only.'})
        print(json.dumps({'output': args.output, 'recording': meta}, indent=2), flush=True)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f'Fusion recording failed: {exc}', file=sys.stderr, flush=True)
        raise SystemExit(1) from exc
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
