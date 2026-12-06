#!/usr/bin/env python3
"""Read-only live GLIM pose comparison against simulated IMU ground truth.

Run inside the ROS container. GLIM's odom and pose streams both describe the
IMU, not the torso. Gauge-align each stream using its first time-matched pose;
never publish or feed simulated truth to SLAM. Wall-clock duration is bounded.
"""
import argparse
from bisect import bisect_left
from collections import deque
import json
import math
import struct
import sys
import time


def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw*bx + ax*bw + ay*bz - az*by,
            aw*by - ax*bz + ay*bw + az*bx,
            aw*bz + ax*by - ay*bx + az*bw,
            aw*bw - ax*bx - ay*by - az*bz)


def qinv(q):
    return (-q[0], -q[1], -q[2], q[3])


def rotate(q, p):
    return qmul(qmul(q, (*p, 0.0)), qinv(q))[:3]


def pose_from_ros(pose):
    p = (float(pose.position.x), float(pose.position.y), float(pose.position.z))
    q = (float(pose.orientation.x), float(pose.orientation.y),
         float(pose.orientation.z), float(pose.orientation.w))
    norm = math.sqrt(sum(x*x for x in q))
    if not all(math.isfinite(x) for x in (*p, *q)) or not math.isfinite(norm) or norm < 1e-12:
        raise ValueError('invalid pose')
    return p, tuple(x / norm for x in q)


def stamp_ns(stamp):
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


class PoseSeries:
    """Match estimated IMU poses to nearest IMU truth, then fix first-pose gauge."""
    def __init__(self, max_delta_ns=20_000_000, on_match=None):
        self.max_delta_ns = max_delta_ns
        self.on_match = on_match
        self.pending = deque(maxlen=2000)
        self.received = self.unmatched = self.invalid = self.overflow = 0
        self.alignment = None
        self.first_truth = None
        self.first_stamp = None
        self.last_stamp = None
        self.errors_m = []
        self.errors_deg = []
        self.max_truth_displacement = 0.0
        self.max_match_delta_ms = 0.0

    def add(self, timestamp, pose):
        self.received += 1
        if timestamp <= 0:
            self.invalid += 1
            return
        if len(self.pending) == self.pending.maxlen:
            self.overflow += 1
        self.pending.append((timestamp, pose))

    def match(self, times, poses):
        if not times:
            return
        kept = deque(maxlen=self.pending.maxlen)
        while self.pending:
            timestamp, estimate = self.pending.popleft()
            # Wait for the truth stream to pass this timestamp; the streams
            # can arrive in either order and need not have equal wall latency.
            if timestamp > times[-1]:
                kept.append((timestamp, estimate))
                continue
            i = bisect_left(times, timestamp)
            candidates = [n for n in (i - 1, i) if 0 <= n < len(times)]
            if not candidates:
                self.unmatched += 1
                continue
            nearest = min(candidates, key=lambda n: abs(times[n] - timestamp))
            delta = abs(times[nearest] - timestamp)
            if delta > self.max_delta_ns:
                self.unmatched += 1
                continue
            truth_p, truth_q = poses[nearest]
            est_p, est_q = estimate
            if self.alignment is None:
                # T_truthWorld_estWorld = T_truthWorld_imu * inverse(T_estWorld_imu)
                alignment_q = qmul(truth_q, qinv(est_q))
                rotated = rotate(alignment_q, est_p)
                alignment_p = tuple(a-b for a, b in zip(truth_p, rotated))
                self.alignment = (alignment_p, alignment_q)
                self.first_truth = truth_p
                self.first_stamp = timestamp
            offset, rot = self.alignment
            aligned = tuple(a+b for a, b in zip(rotate(rot, est_p), offset))
            aligned_q = qmul(rot, est_q)
            dot = min(1.0, max(0.0, abs(sum(a*b for a, b in zip(aligned_q, truth_q)))))
            self.errors_m.append(math.dist(aligned, truth_p))
            self.errors_deg.append(math.degrees(2 * math.acos(dot)))
            self.max_truth_displacement = max(self.max_truth_displacement, math.dist(truth_p, self.first_truth))
            self.max_match_delta_ms = max(self.max_match_delta_ms, delta / 1e6)
            self.last_stamp = timestamp
            if self.on_match is not None:
                self.on_match({
                    'estimate_stamp_ns': timestamp, 'truth_stamp_ns': times[nearest],
                    'truth_minus_estimate_stamp_ns': times[nearest] - timestamp,
                    'truth_position_m': truth_p, 'truth_quaternion_xyzw': truth_q,
                    'estimate_position_m': est_p, 'estimate_quaternion_xyzw': est_q,
                    'aligned_position_m': aligned, 'aligned_quaternion_xyzw': aligned_q,
                    'translation_residual_m': tuple(a-b for a, b in zip(aligned, truth_p)),
                    'translation_error_m': self.errors_m[-1], 'rotation_error_deg': self.errors_deg[-1],
                })
        self.pending = kept

    def result(self):
        def stats(values):
            if not values:
                return None
            s = sorted(values)
            return {'last': values[-1], 'max': s[-1], 'p95': s[math.ceil(.95 * len(s)) - 1],
                    'rmse': math.sqrt(sum(v*v for v in values) / len(values))}
        return {'received': self.received, 'matched': len(self.errors_m), 'unmatched': self.unmatched,
                'invalid': self.invalid, 'pending': len(self.pending), 'pending_overflow': self.overflow,
                'matched_sim_duration_s': ((self.last_stamp-self.first_stamp)/1e9 if self.first_stamp is not None else None),
                'max_truth_displacement_m': self.max_truth_displacement if self.first_truth else None,
                'max_timestamp_difference_ms': self.max_match_delta_ms if self.first_truth else None,
                'translation_error_m': stats(self.errors_m), 'rotation_error_deg': stats(self.errors_deg)}



class StreamStats:
    """Bounded counters; rates are observer delivery rates, not producer rates."""
    def __init__(self):
        self.count = self.invalid_stamp = self.nonincreasing_stamp = 0
        self.first_stamp = self.last_stamp = None
        self.frames = set()

    def add(self, stamp, frame=None):
        self.count += 1
        if frame is not None and len(self.frames) < 16:
            self.frames.add(str(frame)[:128])
        if stamp <= 0:
            self.invalid_stamp += 1
            return
        if self.last_stamp is not None and stamp <= self.last_stamp:
            self.nonincreasing_stamp += 1
        if self.first_stamp is None:
            self.first_stamp = stamp
        self.last_stamp = stamp

    def result(self, wall_seconds):
        span = ((self.last_stamp - self.first_stamp) / 1e9
                if self.first_stamp is not None and self.last_stamp is not None else None)
        return {'messages': self.count, 'received_hz_wall': self.count / wall_seconds if wall_seconds > 0 else None,
                'stamp_span_s': span, 'invalid_stamp': self.invalid_stamp,
                'nonincreasing_stamp': self.nonincreasing_stamp, 'frames': sorted(self.frames)}


def sample_point_times(msg, sample_limit=32):
    """Examine a bounded sample of an XYZT cloud, not proof every point is zero."""
    fields = [f for f in msg.fields if f.name == 'time']
    if len(fields) != 1 or fields[0].datatype != 7 or fields[0].count != 1:
        return {'status': 'missing_or_not_float32', 'sampled': 0}
    field = fields[0]
    count = msg.width * msg.height
    if (count <= 0 or msg.point_step < 4 or field.offset < 0 or
            field.offset + 4 > msg.point_step or msg.row_step < msg.width * msg.point_step or
            len(msg.data) < msg.row_step * msg.height):
        return {'status': 'empty_or_invalid_layout', 'sampled': 0}
    indexes = [i * (count - 1) // (min(count, sample_limit) - 1)
               for i in range(min(count, sample_limit))] if count > 1 else [0]
    fmt = '>f' if msg.is_bigendian else '<f'
    values = [struct.unpack_from(fmt, msg.data,
              (i // msg.width) * msg.row_step + (i % msg.width) * msg.point_step + field.offset)[0]
              for i in indexes]
    finite = [v for v in values if math.isfinite(v)]
    return {'status': 'sampled', 'sampled': len(values), 'nonfinite': len(values) - len(finite),
            'nonzero': sum(v != 0.0 for v in finite),
            'min': min(finite) if finite else None, 'max': max(finite) if finite else None}


class Telemetry:
    def __init__(self, map_enabled=False):
        self.clock = StreamStats()
        self.lidar = StreamStats()
        self.imu = StreamStats()
        self.map = StreamStats()
        self.map_enabled = map_enabled
        self.first_clock = self.last_clock = None
        self.first_clock_wall = self.last_clock_wall = None
        self.last_scan_points = self.last_scan_time_sample = None
        self.imu_accel = None
        self.map_first_points = self.map_last_points = self.map_max_points = None
        self.map_last_bytes = None

    def clock_cb(self, msg):
        stamp = stamp_ns(msg.clock)
        now = time.monotonic()
        self.clock.add(stamp)
        if stamp > 0:
            if self.first_clock is None:
                self.first_clock, self.first_clock_wall = stamp, now
            self.last_clock, self.last_clock_wall = stamp, now

    def lidar_cb(self, msg):
        self.lidar.add(stamp_ns(msg.header.stamp), msg.header.frame_id)
        self.last_scan_points = msg.width * msg.height
        # Sampling one scan avoids per-point work on every callback.
        if self.last_scan_time_sample is None and self.last_scan_points:
            self.last_scan_time_sample = sample_point_times(msg)

    def imu_cb(self, msg):
        self.imu.add(stamp_ns(msg.header.stamp), msg.header.frame_id)
        if self.imu_accel is None:
            v = msg.linear_acceleration
            xyz = [float(v.x), float(v.y), float(v.z)]
            if all(math.isfinite(x) for x in xyz):
                self.imu_accel = {'xyz_m_s2': xyz, 'norm_m_s2': math.sqrt(sum(x*x for x in xyz))}

    def map_cb(self, msg):
        self.map.add(stamp_ns(msg.header.stamp), msg.header.frame_id)
        points = msg.width * msg.height
        if self.map_first_points is None:
            self.map_first_points = points
        self.map_last_points = points
        self.map_max_points = points if self.map_max_points is None else max(self.map_max_points, points)
        self.map_last_bytes = len(msg.data)

    def result(self, elapsed, map_subscribers):
        clock_wall = (self.last_clock_wall - self.first_clock_wall
                      if self.first_clock_wall is not None and self.last_clock_wall is not None else 0.)
        clock_sim = ((self.last_clock - self.first_clock) / 1e9
                     if self.first_clock is not None and self.last_clock is not None else None)
        return {'wall_seconds': elapsed, 'clock': self.clock.result(elapsed),
                'sim_seconds_between_clock_samples': clock_sim,
                'real_time_factor_between_clock_samples': clock_sim / clock_wall if clock_wall > 0 else None,
                'lidar': {**self.lidar.result(elapsed), 'last_points': self.last_scan_points,
                          'sampled_point_times': self.last_scan_time_sample},
                'imu': {**self.imu.result(elapsed), 'first_finite_acceleration': self.imu_accel},
                'global_map': {**self.map.result(elapsed), 'diagnostic_subscribed': self.map_enabled,
                               'observed_subscribers_including_this_node': map_subscribers,
                               'first_points': self.map_first_points, 'last_points': self.map_last_points,
                               'max_points': self.map_max_points, 'last_payload_bytes': self.map_last_bytes}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=int, default=90, help='wall-clock capture duration (1 to 600 s)')
    parser.add_argument('--telemetry', action='store_true', help='collect input and simulation clock counters')
    parser.add_argument('--subscribe-map', action='store_true', help='subscribe to full global map; affects GLIM workload')
    parser.add_argument('--checkpoint-seconds', type=int, default=15, help='telemetry checkpoint wall interval (1 to 600)')
    parser.add_argument('--samples-jsonl', action='store_true',
                        help='emit timestamped matched pose samples and summaries as JSON Lines on stdout')
    args = parser.parse_args()
    if not 1 <= args.seconds <= 600 or not 1 <= args.checkpoint_seconds <= 600:
        parser.error('durations must be between 1 and 600 seconds')
    if args.subscribe_map and not args.telemetry:
        parser.error('--subscribe-map requires --telemetry')
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry

    rclpy.init()
    node = Node('g1_glim_pose_diagnostic')
    truth_times, truth_poses = [], []
    matched_streams = set()

    def sample_sink(stream):
        if not args.samples_jsonl:
            return None
        def emit(sample):
            print(json.dumps({'kind': 'sample', 'stream': stream, **sample}, allow_nan=False), flush=True)
            if stream not in matched_streams:
                matched_streams.add(stream)
                if len(matched_streams) == 2:
                    print(json.dumps({'kind': 'ready', 'note': 'Both streams have a first matched pose.'}), flush=True)
                    print('READY: both pose streams matched truth; capture is running.', file=sys.stderr, flush=True)
        return emit

    odom = PoseSeries(on_match=sample_sink('local_odom_imu'))
    global_pose = PoseSeries(on_match=sample_sink('global_pose_imu'))
    counters = {'truth_received': 0, 'invalid_truth': 0, 'truth_out_of_order': 0,
                'wrong_odom_frame': 0, 'wrong_global_frame': 0, 'wrong_truth_frame': 0}

    def truth_cb(msg):
        counters['truth_received'] += 1
        if msg.header.frame_id != 'ground_truth_world':
            counters['wrong_truth_frame'] += 1
            return
        try:
            timestamp = stamp_ns(msg.header.stamp)
            pose = pose_from_ros(msg.pose)
            if timestamp <= 0:
                raise ValueError('invalid stamp')
        except ValueError:
            counters['invalid_truth'] += 1
            return
        if truth_times and timestamp <= truth_times[-1]:
            counters['truth_out_of_order'] += 1
            return
        truth_times.append(timestamp)
        truth_poses.append(pose)
        # The buffer is bounded (~120 simulated seconds at 100 Hz). If GLIM
        # lags further behind, unmatched samples will be reported, not guessed.
        if len(truth_times) > 12000:
            del truth_times[:1000]
            del truth_poses[:1000]
        odom.match(truth_times, truth_poses)
        global_pose.match(truth_times, truth_poses)

    def estimate_cb(series, msg, pose, frame_ok):
        if not frame_ok:
            return False
        try:
            series.add(stamp_ns(msg.header.stamp), pose_from_ros(pose))
            series.match(truth_times, truth_poses)
        except ValueError:
            series.invalid += 1
        return True

    def odom_cb(msg):
        if not estimate_cb(odom, msg, msg.pose.pose,
                           msg.header.frame_id == 'odom' and msg.child_frame_id == 'imu_link'):
            counters['wrong_odom_frame'] += 1

    def global_cb(msg):
        if not estimate_cb(global_pose, msg, msg.pose, msg.header.frame_id == 'map'):
            counters['wrong_global_frame'] += 1

    node.create_subscription(PoseStamped, '/g1/ground_truth/imu_pose', truth_cb, 100)
    node.create_subscription(Odometry, '/glim_ros/odom', odom_cb, 100)
    node.create_subscription(PoseStamped, '/glim_ros/pose', global_cb, 100)
    telemetry = None
    if args.telemetry:
        from sensor_msgs.msg import Imu, PointCloud2
        from rosgraph_msgs.msg import Clock
        from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy, ReliabilityPolicy
        telemetry = Telemetry(args.subscribe_map)
        node.create_subscription(Clock, '/clock', telemetry.clock_cb, 10)
        node.create_subscription(Imu, '/g1/imu', telemetry.imu_cb, qos_profile_sensor_data)
        node.create_subscription(PointCloud2, '/g1/glim/points', telemetry.lidar_cb, qos_profile_sensor_data)
        if args.subscribe_map:
            qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
            node.create_subscription(PointCloud2, '/glim_ros/map', telemetry.map_cb, qos)

    start = time.monotonic()
    def snapshot(kind):
        result = {'note': 'Diagnostic only: independently first-pose aligned streams, not an absolute map accuracy or loop-closure test.',
                  'counters': dict(counters), 'local_odom_imu': odom.result(), 'global_pose_imu': global_pose.result()}
        if telemetry is not None or args.samples_jsonl:
            result['kind'] = kind
        if args.samples_jsonl:
            result['wall_elapsed_s'] = time.monotonic() - start
        if telemetry is not None:
            result['telemetry'] = telemetry.result(time.monotonic() - start, node.count_subscribers('/glim_ros/map'))
        return result

    if args.samples_jsonl:
        print(json.dumps({'kind': 'start', 'schema': 'g1-glim-pose-samples-v1',
                          'wall_duration_s': args.seconds, 'max_match_delta_ns': odom.max_delta_ns,
                          'note': 'Passive observer; each estimate stream is independently first-pose aligned to IMU truth.'}), flush=True)
    else:
        print(f'Collecting for {args.seconds} wall-clock seconds; no commands will be sent.', flush=True)
    status = 'error'
    try:
        deadline = start + args.seconds
        next_checkpoint = start + args.checkpoint_seconds
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=min(.1, max(0., deadline - time.monotonic())))
            now = time.monotonic()
            if (telemetry is not None or args.samples_jsonl) and now >= next_checkpoint:
                print(json.dumps(snapshot('checkpoint'), allow_nan=False), flush=True)
                next_checkpoint = now + args.checkpoint_seconds
        status = 'completed' if rclpy.ok() else 'ros_shutdown'
    except KeyboardInterrupt:
        status = 'interrupted'
    finally:
        result = snapshot('final')
        if args.samples_jsonl:
            result['capture_status'] = status
        print(json.dumps(result, indent=None if args.samples_jsonl else 2, allow_nan=False), flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
