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
    def __init__(self, max_delta_ns=20_000_000):
        self.max_delta_ns = max_delta_ns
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=int, default=90, help='wall-clock capture duration (1 to 600 s)')
    args = parser.parse_args()
    if not 1 <= args.seconds <= 600:
        parser.error('--seconds must be between 1 and 600')
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry

    rclpy.init()
    node = Node('g1_glim_pose_diagnostic')
    truth_times, truth_poses = [], []
    odom, global_pose = PoseSeries(), PoseSeries()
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
    print(f'Collecting for {args.seconds} wall-clock seconds; no commands will be sent.', flush=True)
    try:
        deadline = time.monotonic() + args.seconds
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=min(.1, max(0., deadline - time.monotonic())))
    except KeyboardInterrupt:
        pass
    finally:
        result = {'note': 'Diagnostic only: independently first-pose aligned streams, not an absolute map accuracy or loop-closure test.',
                  'counters': counters, 'local_odom_imu': odom.result(), 'global_pose_imu': global_pose.result()}
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
