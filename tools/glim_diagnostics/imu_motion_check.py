#!/usr/bin/env python3
"""Passive simulator-only IMU/motion check. Ground truth is never published.

Each paired IMU/ground-truth pose has the same integer timestamp. For each
non-overlapping simulated-time window, truth-position finite differences
estimate velocity near both ends. IMU specific force is rotated into the truth
world frame and integrated with boundary weights, with assumed gravity added.
This is a consistency diagnostic, not an accuracy benchmark for GLIM.
"""
import argparse
import json
import math
import time


def rotate(q, v):
    x, y, z, w = q
    # q * [v, 0] * conjugate(q), with q normalized by the caller.
    tx, ty, tz = 2*(y*v[2]-z*v[1]), 2*(z*v[0]-x*v[2]), 2*(x*v[1]-y*v[0])
    return (v[0]+w*tx+y*tz-z*ty, v[1]+w*ty+z*tx-x*tz, v[2]+w*tz+x*ty-y*tx)


def stamp_ns(stamp):
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def vector(v):
    result = (float(v.x), float(v.y), float(v.z))
    if not all(map(math.isfinite, result)):
        raise ValueError('nonfinite vector')
    return result


def pose(p):
    position = vector(p.position)
    q = tuple(float(getattr(p.orientation, key)) for key in ('x', 'y', 'z', 'w'))
    if not all(map(math.isfinite, q)):
        raise ValueError('nonfinite quaternion')
    n = math.sqrt(sum(a*a for a in q))
    if not math.isfinite(n) or n < 1e-12:
        raise ValueError('invalid quaternion')
    return position, tuple(a/n for a in q)


def velocity(a, b):
    dt = (b[0] - a[0]) * 1e-9
    if dt <= 0:
        raise ValueError('non-increasing times')
    return tuple((b[1][k]-a[1][k])/dt for k in range(3))


def calculate_window(samples, gravity=9.81):
    """Compare change in average truth velocity with weighted IMU integration.

    Truth velocity is a position difference over the first and last ~0.2 s.
    The mathematically corresponding acceleration integral uses a ramp-up,
    plateau, and ramp-down weight. Ground-truth orientation rotates each
    specific-force sample into world coordinates; gravity is then added.
    Results retain sampling, integration and motion-model limitations.
    """
    if len(samples) < 21 or samples[-1][0] - samples[0][0] < 990_000_000:
        raise ValueError('incomplete window')
    if any(b[0] <= a[0] or b[0] - a[0] > 30_000_000 for a, b in zip(samples, samples[1:])):
        raise ValueError('invalid timestamps or gap')
    start_ns, end_ns = samples[0][0], samples[-1][0]
    first_end = min(range(len(samples)), key=lambda i: abs(samples[i][0] - (start_ns + 200_000_000)))
    last_start = min(range(len(samples)), key=lambda i: abs(samples[i][0] - (end_ns - 200_000_000)))
    if not 0 < first_end < last_start < len(samples)-1:
        raise ValueError('insufficient boundary samples')
    t_first, t_last = samples[first_end][0], samples[last_start][0]
    start_v = velocity(samples[0], samples[first_end])
    end_v = velocity(samples[last_start], samples[-1])
    truth_dv = tuple(end_v[i]-start_v[i] for i in range(3))
    def weighted_accel(sample):
        t = sample[0]
        weight = min(1., (t-start_ns)/(t_first-start_ns), (end_ns-t)/(end_ns-t_last))
        rotated = rotate(sample[2], sample[3])
        return (weight*rotated[0], weight*rotated[1], weight*(rotated[2]-gravity)), weight
    integral = [0., 0., 0.]
    effective_duration = 0.
    prev, prev_weight = weighted_accel(samples[0])
    for i in range(1, len(samples)):
        cur, cur_weight = weighted_accel(samples[i])
        dt = (samples[i][0]-samples[i-1][0])*1e-9
        for axis in range(3):
            integral[axis] += (prev[axis]+cur[axis])*.5*dt
        effective_duration += (prev_weight+cur_weight)*.5*dt
        prev, prev_weight = cur, cur_weight
    error = [integral[i]-truth_dv[i] for i in range(3)]
    return {'window_start_sim_s': start_ns*1e-9,
            'window_end_sim_s': end_ns*1e-9,
            'effective_integration_s': effective_duration,
            'samples': len(samples),
            'truth_delta_velocity_m_s': truth_dv, 'imu_delta_velocity_m_s': integral,
            'residual_m_s': error, 'residual_norm_m_s': math.sqrt(sum(x*x for x in error)),
            'truth_start_velocity_m_s': start_v, 'truth_end_velocity_m_s': end_v}


class Check:
    def __init__(self, gravity=9.81, emit=None):
        self.gravity = gravity
        self.emit = emit or (lambda report: None)
        self.pending_truth, self.pending_imu = {}, {}
        self.counters = dict(truth_received=0, imu_received=0, wrong_truth_frame=0,
                             wrong_imu_frame=0, invalid_truth=0, invalid_imu=0,
                             pending_dropped=0, duplicate_stamp=0, nonincreasing_pair=0,
                             gap_resets=0, invalid_windows=0, paired=0, windows=0)
        self.samples = []
        self.last_pair = 0
        self.first_pair = 0
        self.first_position = self.previous_position = None
        self.max_truth_displacement = 0.
        self.truth_path_length = 0.
        self.path_gaps = 0
        self.sum_squared = 0.
        self.worst = []

    def add(self, kind, stamp, frame, value):
        self.counters[kind+'_received'] += 1
        if frame != ('ground_truth_world' if kind == 'truth' else 'imu_link'):
            self.counters['wrong_'+kind+'_frame'] += 1
            return
        if stamp <= 0:
            self.counters['invalid_'+kind] += 1
            return
        pending = self.pending_truth if kind == 'truth' else self.pending_imu
        other = self.pending_imu if kind == 'truth' else self.pending_truth
        if stamp in pending:
            self.counters['duplicate_stamp'] += 1
            return
        if stamp not in other:
            pending[stamp] = value
            if len(pending) > 512:
                del pending[next(iter(pending))]
                self.counters['pending_dropped'] += 1
            return
        other_value = other.pop(stamp)
        truth, imu = (value, other_value) if kind == 'truth' else (other_value, value)
        self.add_pair(stamp, truth, imu)

    def add_pair(self, stamp, truth, imu):
        if stamp <= self.last_pair:
            self.counters['nonincreasing_pair'] += 1
            return
        has_gap = bool(self.last_pair and stamp - self.last_pair > 30_000_000)
        if has_gap:
            self.samples.clear()
            self.counters['gap_resets'] += 1
            self.path_gaps += 1
        if self.first_position is None:
            self.first_position, self.first_pair = truth[0], stamp
        else:
            self.max_truth_displacement = max(self.max_truth_displacement, math.dist(self.first_position, truth[0]))
            if not has_gap:
                self.truth_path_length += math.dist(self.previous_position, truth[0])
        self.previous_position = truth[0]
        self.last_pair = stamp
        self.counters['paired'] += 1
        self.samples.append((stamp, truth[0], truth[1], imu))
        if len(self.samples) > 512:
            self.samples.clear()
            self.counters['invalid_windows'] += 1
        elif stamp-self.samples[0][0] >= 1_000_000_000:
            try:
                result = calculate_window(self.samples, self.gravity)
            except ValueError:
                self.counters['invalid_windows'] += 1
            else:
                self.counters['windows'] += 1
                self.sum_squared += result['residual_norm_m_s'] ** 2
                self.worst = sorted(self.worst + [result], key=lambda x: x['residual_norm_m_s'], reverse=True)[:5]
                self.emit({'kind': 'window', **result})
            self.samples = []

    def result(self):
        count = self.counters['windows']
        return {'kind': 'final', 'note': 'Diagnostic only: truth is never published to SLAM. Residuals include finite-difference, timing, filtering and integration errors; do not interpret as calibrated sensor bias.',
                'assumed_gravity_m_s2': self.gravity, 'window_sim_s': 1.0,
                'max_accepted_gap_s': .03, 'exact_stamp_pairing': True,
                'counters': dict(self.counters),
                'pending_truth': len(self.pending_truth), 'pending_imu': len(self.pending_imu),
                'partial_window_samples': len(self.samples),
                'paired_sim_span_s': (self.last_pair-self.first_pair)*1e-9 if self.first_pair else None,
                'max_truth_displacement_m': self.max_truth_displacement if self.first_position is not None else None,
                'truth_sampled_path_length_m': self.truth_path_length if self.first_position is not None else None,
                'truth_path_gap_segments_excluded': self.path_gaps,
                'rms_window_residual_m_s': math.sqrt(self.sum_squared/count) if count else None,
                'worst_windows': self.worst}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=int, default=120, help='wall-clock duration, 1 to 600')
    parser.add_argument('--gravity', type=float, default=9.81, help='assumed positive world gravity in m/s^2')
    args = parser.parse_args()
    if not 1 <= args.seconds <= 600 or not math.isfinite(args.gravity) or args.gravity <= 0:
        parser.error('seconds must be 1..600 and gravity must be finite and positive')
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from geometry_msgs.msg import PoseStamped
    from sensor_msgs.msg import Imu
    rclpy.init()
    node = Node('g1_imu_motion_diagnostic')
    check = Check(args.gravity, emit=lambda r: print(json.dumps(r, allow_nan=False), flush=True))
    def truth_cb(msg):
        try:
            value = pose(msg.pose)
        except (ValueError, OverflowError):
            check.counters['truth_received'] += 1
            check.counters['invalid_truth'] += 1
            return
        check.add('truth', stamp_ns(msg.header.stamp), msg.header.frame_id, value)
    def imu_cb(msg):
        try:
            value = vector(msg.linear_acceleration)
        except (ValueError, OverflowError):
            check.counters['imu_received'] += 1
            check.counters['invalid_imu'] += 1
            return
        check.add('imu', stamp_ns(msg.header.stamp), msg.header.frame_id, value)
    node.create_subscription(PoseStamped, '/g1/ground_truth/imu_pose', truth_cb, 100)
    node.create_subscription(Imu, '/g1/imu', imu_cb, qos_profile_sensor_data)
    start = time.monotonic()
    print('Observing IMU and truth for %s wall seconds; no commands or truth will be published.' % args.seconds, flush=True)
    try:
        while rclpy.ok() and time.monotonic()-start < args.seconds:
            rclpy.spin_once(node, timeout_sec=min(.1, max(0., args.seconds-(time.monotonic()-start))))
    except KeyboardInterrupt:
        pass
    finally:
        result = check.result()
        result['wall_seconds'] = time.monotonic()-start
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
