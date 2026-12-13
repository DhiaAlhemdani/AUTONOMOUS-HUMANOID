#!/usr/bin/env python3
"""Read-only live GLIM pose comparison against simulated IMU ground truth.

Run inside the ROS container. GLIM's odom and pose streams both describe the
IMU, not the torso. Gauge-align each stream using its first time-matched pose;
never publish or feed simulated truth to SLAM. Wall-clock duration is bounded.

--ate adds the explicit absolute-trajectory-error block (the single
first-pose gauge, per stream); --rpe adds gauge-free relative pose error at
1 m, 10 m and 1 s on the optimized global stream (pair selection follows the
truth path). --loop adds the loop-closure analysis: revisit residuals on
truth-detected returns, correction epochs from both the matched-pair truth
residual and a truth-free full-estimate-stream jump detector, and ATE/RPE
before vs after the first epoch. Report the gauge with every ATE number and the delta
with every RPE number; never merge aligned ATE and unaligned RPE into one
figure.
"""
import argparse
from bisect import bisect_left
from collections import deque
import hashlib
import json
import math
import re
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


def stats(values):
    """Summary of an error sample list; None when empty."""
    if not values:
        return None
    s = sorted(values)
    return {'last': values[-1], 'max': s[-1],
            'p95': s[math.ceil(.95 * len(s)) - 1],
            'median': (s[(len(s) - 1) // 2] if len(s) % 2
                       else (s[len(s) // 2 - 1] + s[len(s) // 2]) / 2.),
            'mean': sum(values) / len(values),
            'rmse': math.sqrt(sum(v * v for v in values) / len(values))}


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
        self.pairs = []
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
            self.pairs.append((timestamp, est_p, est_q, truth_p, truth_q))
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
        return {'received': self.received, 'matched': len(self.errors_m), 'unmatched': self.unmatched,
                'invalid': self.invalid, 'pending': len(self.pending), 'pending_overflow': self.overflow,
                'matched_sim_duration_s': ((self.last_stamp-self.first_stamp)/1e9 if self.first_stamp is not None else None),
                'max_truth_displacement_m': self.max_truth_displacement if self.first_truth else None,
                'max_timestamp_difference_ms': self.max_match_delta_ms if self.first_truth else None,
                'translation_error_m': stats(self.errors_m), 'rotation_error_deg': stats(self.errors_deg)}



def _pose_inv(p, q):
    qi = qinv(q)
    return rotate(qi, tuple(-x for x in p)), qi


def _pose_compose(pa, qa, pb, qb):
    """Rigid composition (pa, qa) o (pb, qb)."""
    return tuple(a + b for a, b in zip(pa, rotate(qa, pb))), qmul(qa, qb)


def relative_pose(pi, qi, pj, qj):
    """T_i^-1 o T_j as (translation, quaternion_xyzw)."""
    ip, iq = _pose_inv(pi, qi)
    return _pose_compose(ip, iq, pj, qj)


def rotation_angle_deg(q):
    """Angle of a unit quaternion in degrees (0..180).

    atan2 form: well-conditioned near the identity, where acos would lose
    precision on the residuals this tool reports.
    """
    vnorm = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2])
    return math.degrees(2.0 * math.atan2(vnorm, abs(q[3])))


def pair_error(est_i, est_j, truth_i, truth_j):
    """Residual of relative motions: (T_truth_rel)^-1 o T_est_rel.

    Each argument is a (translation, quaternion_xyzw) pose. The result is how
    the estimate's relative motion over the interval disagrees with truth's;
    any constant frame transform cancels.
    """
    est_rel = relative_pose(est_i[0], est_i[1], est_j[0], est_j[1])
    truth_rel = relative_pose(truth_i[0], truth_i[1], truth_j[0], truth_j[1])
    inv_p, inv_q = _pose_inv(*truth_rel)
    return _pose_compose(inv_p, inv_q, est_rel[0], est_rel[1])


def rpe_pairs(pairs, delta_s=None, delta_m=None):
    """Gauge-free relative pose error for one delta.

    pairs: time-ordered (stamp_ns, est_p, est_q, truth_p, truth_q) matches.
    Each pair (i, j) is the first index crossing the delta measured along the
    truth path (arc length or stamps); the error compares relative motions
    (T_i^-1 o T_j), so any constant frame transform cancels. Records carry the
    ACTUAL distance/time of every pair for normalisation.
    """
    if (delta_s is None) == (delta_m is None):
        raise ValueError('exactly one of delta_s or delta_m is required')
    n = len(pairs)
    stamps = [row[0] for row in pairs]
    if any(stamps[k] >= stamps[k + 1] for k in range(n - 1)):
        raise ValueError('pairs are not strictly time-ordered')
    arc = [0.0] * n
    for k in range(1, n):
        arc[k] = arc[k - 1] + math.dist(pairs[k - 1][3], pairs[k][3])
    records = []
    for i in range(n - 1):
        if delta_m is not None:
            j = bisect_left(arc, arc[i] + delta_m, i + 1)
        else:
            j = bisect_left(stamps, stamps[i] + int(delta_s * 1e9), i + 1)
        if j >= n:
            continue
        _, ep_i, eq_i, tp_i, tq_i = pairs[i]
        _, ep_j, eq_j, tp_j, tq_j = pairs[j]
        err_p, err_q = pair_error((ep_i, eq_i), (ep_j, eq_j),
                                  (tp_i, tq_i), (tp_j, tq_j))
        records.append({
            'i': i, 'j': j,
            'actual_distance_m': arc[j] - arc[i],
            'actual_time_s': (stamps[j] - stamps[i]) / 1e9,
            'translation_error_m': math.sqrt(sum(x * x for x in err_p)),
            'rotation_error_deg': rotation_angle_deg(err_q),
        })
    return records


def rpe_stats(records):
    """Aggregate pair records: raw errors plus distance-normalised forms."""
    if not records:
        return {'pairs': 0}
    block = {
        'pairs': len(records),
        'translation_m': stats([r['translation_error_m'] for r in records]),
        'rotation_deg': stats([r['rotation_error_deg'] for r in records]),
    }
    usable = [r for r in records if r['actual_distance_m'] >= 0.05]
    if usable:
        block['normalised_pairs'] = len(usable)
        block['translation_pct_of_distance'] = stats(
            [100. * r['translation_error_m'] / r['actual_distance_m']
             for r in usable])
        block['rotation_deg_per_m'] = stats(
            [r['rotation_error_deg'] / r['actual_distance_m']
             for r in usable])
    return block


def rpe_report(pairs):
    """Gauge-free RPE at 1 m, 10 m and 1 s on one matched trajectory."""
    report = {
        'gauge': ('none - relative pairs cancel any constant transform; '
                  'pair selection follows the truth path (first crossing)'),
        'stream': 'global (/glim_ros/pose), full-history optimized trajectory',
        'deltas': {
            '1m': rpe_stats(rpe_pairs(pairs, delta_m=1.0)),
            '10m': rpe_stats(rpe_pairs(pairs, delta_m=10.0)),
            '1s': rpe_stats(rpe_pairs(pairs, delta_s=1.0)),
        },
    }
    if not pairs:
        report['note'] = 'no matched pairs yet'
    return report


def ate_block(series):
    """Explicit ATE view of one gauge-aligned stream."""
    return {'matched': len(series.pairs),
            'gauge': 'one first-pose alignment, constant for the whole run',
            'translation_m': stats(series.errors_m),
            'rotation_deg': stats(series.errors_deg)}


REVISIT_RADIUS_M = 0.5
REVISIT_MIN_LOOP_M = 5.0
REVISIT_START_SPACING_M = 1.0
CORRECTION_TRANS_M = 0.05
CORRECTION_ROT_DEG = 3.0
EST_JUMP_WINDOW = 5
CORRECTION_MERGE_S = 0.3


def detect_revisits(pairs, radius_m=REVISIT_RADIUS_M,
                    min_loop_m=REVISIT_MIN_LOOP_M,
                    start_spacing_m=REVISIT_START_SPACING_M):
    """Truth-side revisit pairs: return to a previous place after a real loop.

    Detection uses TRUTH proximity only (evaluation-side; truth never feeds
    SLAM). Starts are considered every start_spacing_m of truth arc and take
    their FIRST later pose back within radius_m after at least min_loop_m of
    travel. Residuals compare relative motions via pair_error - for an exact
    return this is T_est_end o T_est_start^-1 against identity.
    """
    n = len(pairs)
    truth = [row[3] for row in pairs]
    stamps = [row[0] for row in pairs]
    arc = [0.0] * n
    for k in range(1, n):
        arc[k] = arc[k - 1] + math.dist(truth[k - 1], truth[k])
    closures = []
    next_start_arc = 0.0
    for i in range(n):
        if arc[i] < next_start_arc:
            continue
        next_start_arc = arc[i] + start_spacing_m
        for j in range(i + 1, n):
            if arc[j] - arc[i] < min_loop_m:
                continue
            if math.dist(truth[i], truth[j]) > radius_m:
                continue
            err_p, err_q = pair_error(
                (pairs[i][1], pairs[i][2]), (pairs[j][1], pairs[j][2]),
                (pairs[i][3], pairs[i][4]), (pairs[j][3], pairs[j][4]))
            closures.append({
                'start_index': i, 'end_index': j,
                'start_time_s': (stamps[i] - stamps[0]) / 1e9,
                'end_time_s': (stamps[j] - stamps[0]) / 1e9,
                'loop_length_m': arc[j] - arc[i],
                'revisit_gap_m': math.dist(truth[i], truth[j]),
                'translation_error_m': math.sqrt(sum(x * x for x in err_p)),
                'rotation_error_deg': rotation_angle_deg(err_q),
            })
            break
    return closures


def detect_corrections(pairs, trans_threshold_m=CORRECTION_TRANS_M,
                       rot_threshold_deg=CORRECTION_ROT_DEG):
    """Instantaneous est-vs-truth motion disagreement between matches.

    Truth is smooth step to step; an optimization correction makes the
    estimate jump. Records every consecutive pair whose relative-motion
    residual crosses a threshold.
    """
    events = []
    for k in range(1, len(pairs)):
        a, b = pairs[k - 1], pairs[k]
        err_p, err_q = pair_error((a[1], a[2]), (b[1], b[2]),
                                  (a[3], a[4]), (b[3], b[4]))
        trans = math.sqrt(sum(x * x for x in err_p))
        rot = rotation_angle_deg(err_q)
        if trans >= trans_threshold_m or rot >= rot_threshold_deg:
            events.append({
                'index': k,
                'time_s': (b[0] - pairs[0][0]) / 1e9,
                'stamp_ns': b[0],
                'source': 'truth_residual',
                'translation_jump_m': trans,
                'rotation_jump_deg': rot,
                'estimate_step_m': math.dist(a[1], b[1]),
                'truth_step_m': math.dist(a[3], b[3]),
            })
    return events


def detect_est_jumps(entries, trans_floor_m=CORRECTION_TRANS_M,
                     rot_floor_deg=CORRECTION_ROT_DEG, window=EST_JUMP_WINDOW):
    """Truth-free correction jumps on the raw estimate stream.

    entries: time-ordered (stamp_ns, (position, quaternion_xyzw)) estimate
    poses - the FULL stream, matched or not, so epochs after truth stops
    are still visible. A jump is motion beyond the local pace: expected
    motion per step is the median rate of the neighbouring steps (window
    pairs each side) times that step's dt, so walking speed, sharp turns
    and dropped-message gaps do not read as corrections; only the excess
    over expectation crossing the floors (0.05 m / 3 deg - the same
    magnitudes as the truth-referenced detector) counts. Events carry
    translation_jump_m/rotation_jump_deg set to that excess so both
    sources aggregate alike; time_s is relative to entries[0] and is
    rebased by loop_report. Duplicate or non-increasing stamps are dropped.
    """
    ordered = [entries[0]] if entries else []
    for entry in entries[1:]:
        if entry[0] > ordered[-1][0]:
            ordered.append(entry)
    steps = []
    for k in range(1, len(ordered)):
        (ta, pa), (tb, pb) = ordered[k - 1], ordered[k]
        dt = (tb - ta) / 1e9
        rel_q = qmul(qinv(pa[1]), pb[1])
        steps.append((dt, math.dist(pa[0], pb[0]), rotation_angle_deg(rel_q)))
    events = []
    for k, (dt, step_m, step_rot) in enumerate(steps):
        neighbours = steps[max(0, k - window): k + window + 1]
        v_med = stats([s[1] / s[0] for s in neighbours])['median']
        w_med = stats([s[2] / s[0] for s in neighbours])['median']
        expected_m = v_med * dt
        expected_deg = w_med * dt
        excess_m = max(0.0, step_m - expected_m)
        excess_deg = max(0.0, step_rot - expected_deg)
        if excess_m >= trans_floor_m or excess_deg >= rot_floor_deg:
            stamp = ordered[k + 1][0]
            events.append({
                'index': k + 1,
                'time_s': (stamp - ordered[0][0]) / 1e9,
                'stamp_ns': stamp,
                'source': 'est_stream',
                'translation_jump_m': excess_m,
                'rotation_jump_deg': excess_deg,
                'translation_excess_m': excess_m,
                'rotation_excess_deg': excess_deg,
                'estimate_step_m': step_m,
                'expected_step_m': expected_m,
                'estimate_rotation_deg': step_rot,
                'expected_rotation_deg': expected_deg,
            })
    return events


def merge_corrections(truth_events, est_events, base_stamp_ns=None,
                      merge_s=CORRECTION_MERGE_S):
    """One event per physical epoch across both correction sources.

    Events whose stamps fall within merge_s are the same epoch: keep the
    truth-referenced residual when present (it is direction-complete),
    else the est-stream excess. time_s is rebased onto base_stamp_ns
    (the first matched pose) when given.
    """
    merged = sorted([dict(e) for e in truth_events] +
                    [dict(e) for e in est_events],
                    key=lambda e: e['stamp_ns'])
    out = []
    for event in merged:
        if out and event['stamp_ns'] - out[-1]['stamp_ns'] <= int(merge_s * 1e9):
            if out[-1].get('source') == 'est_stream' and event.get('source') == 'truth_residual':
                out[-1] = event
            continue
        out.append(event)
    if base_stamp_ns is not None:
        for event in out:
            event['time_s'] = (event['stamp_ns'] - base_stamp_ns) / 1e9
    return out


def loop_report(series, est_entries=None):
    """Loop-closure view of one gauge-aligned stream (pairs + ATE errors).

    est_entries: optional full estimate stream (stamp_ns, pose) feeding the
    truth-free jump detector; without it only the matched-pair truth
    residual is used.
    """
    pairs = series.pairs
    report = {
        'gauge': ('revisit detection uses truth proximity (evaluation only, '
                  "truth never feeds SLAM); residuals compare relative "
                  "motions; corrections merge the matched-pair truth "
                  "residual with a truth-free full-estimate-stream jump "
                  "detector; segment ATE shares the run's single first-pose "
                  'gauge'),
        'parameters': {'revisit_radius_m': REVISIT_RADIUS_M,
                       'min_loop_length_m': REVISIT_MIN_LOOP_M,
                       'start_spacing_m': REVISIT_START_SPACING_M,
                       'correction_trans_m': CORRECTION_TRANS_M,
                       'correction_rot_deg': CORRECTION_ROT_DEG,
                       'est_jump_window_pairs': EST_JUMP_WINDOW,
                       'correction_merge_window_s': CORRECTION_MERGE_S},
    }
    if not pairs:
        report['note'] = 'no matched pairs yet'
        return report
    closures = detect_revisits(pairs)
    corrections = merge_corrections(
        detect_corrections(pairs),
        detect_est_jumps(est_entries) if est_entries else [],
        base_stamp_ns=pairs[0][0])
    report['revisits'] = {
        'count': len(closures),
        'pairs': closures,
        'residual_translation_m': stats(
            [c['translation_error_m'] for c in closures]),
        'residual_rotation_deg': stats(
            [c['rotation_error_deg'] for c in closures]),
    }
    report['corrections'] = {
        'count': len(corrections),
        'events': corrections,
        'magnitude_translation_m': stats(
            [e['translation_jump_m'] for e in corrections]),
        'magnitude_rotation_deg': stats(
            [e['rotation_jump_deg'] for e in corrections]),
    }
    split = basis = None
    if corrections:
        split = corrections[0]['stamp_ns']
        basis = 'first_correction'
    elif closures:
        split = pairs[closures[0]['end_index']][0]
        basis = 'first_revisit_end'
    if split is None:
        report['segments'] = {
            'note': 'no correction or revisit epoch detected'}
    else:
        before = [k for k, row in enumerate(pairs) if row[0] < split]
        after = [k for k, row in enumerate(pairs) if row[0] >= split]

        def segment(idxs):
            if len(idxs) < 2:
                return {'matched': len(idxs)}
            sub = [pairs[k] for k in idxs]
            return {
                'matched': len(idxs),
                'duration_s': (sub[-1][0] - sub[0][0]) / 1e9,
                'ate_translation_m': stats([series.errors_m[k]
                                            for k in idxs]),
                'ate_rotation_deg': stats([series.errors_deg[k]
                                           for k in idxs]),
                'rpe_1m': rpe_stats(rpe_pairs(sub, delta_m=1.0)),
            }

        report['segments'] = {
            'split_basis': basis,
            'split_time_s': (split - pairs[0][0]) / 1e9,
            'before': segment(before),
            'after': segment(after),
        }
    return report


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


def read_scan_config(path):
    """Read a snapshot of the image config, not GLIM's live internal state."""
    try:
        with open(path, 'rb') as f:
            data = f.read()
        # The pinned config uses C/C++ comments and no comment markers in strings.
        text = re.sub(r'/\*.*?\*/|//[^\n]*', '', data.decode('utf-8'), flags=re.S)
        cfg = json.loads(text)['preprocess']
        near, far = cfg['distance_near_thresh'], cfg['distance_far_thresh']
        target, rate = cfg['random_downsample_target'], cfg['random_downsample_rate']
        random_grid = cfg['use_random_grid_downsampling']
        if (type(random_grid) is not bool or type(target) is not int or
            any(type(v) not in (int, float) or not math.isfinite(v) for v in (near, far, rate)) or
            near < 0 or far <= near or rate < 0):
            raise ValueError('invalid preprocess parameters')
        return {'status': 'loaded', 'path': path, 'sha256': hashlib.sha256(data).hexdigest(),
                'distance_near_thresh': near, 'distance_far_thresh': far,
                'use_random_grid_downsampling': random_grid,
                'random_downsample_target': target, 'random_downsample_rate': rate}
    except (OSError, ValueError, KeyError, TypeError, UnicodeError) as exc:
        return {'status': 'unavailable', 'path': path, 'error': str(exc)}


def scan_counts(msg, config):
    """Count observed XYZT adapter input; predict only the passthrough branch.

    No GLIM callback is tapped. Invalid/unsupported layouts are reported instead
    of claiming a preprocessing result. The adapter sends one packed LE row.
    """
    import numpy as np
    width, height = int(msg.width), int(msg.height)
    fields = {n: [f for f in msg.fields if f.name == n] for n in ('x', 'y', 'z', 'time')}
    if (height != 1 or width < 0 or msg.is_bigendian or msg.point_step != 16 or
        msg.row_step != width * 16 or len(msg.data) < msg.row_step or
        any(len(fields[n]) != 1 or fields[n][0].datatype != 7 or fields[n][0].count != 1 or
            fields[n][0].offset != offset
            for n, offset in (('x', 0), ('y', 4), ('z', 8), ('time', 12)))):
        raise ValueError('unsupported adapter cloud layout (expected packed little-endian XYZT float32)')
    xyz = np.frombuffer(msg.data, dtype='<f4', count=width * 4).reshape(width, 4)[:, :3].astype(np.float64)
    finite = np.isfinite(xyz).all(axis=1)
    result = {'observed_input_points': width, 'finite_xyz_points': int(finite.sum()),
              'nonfinite_xyz_points': int((~finite).sum()),
              'predicted_downsampled_points': None, 'predicted_filtered_points': None,
              'prediction_status': 'config_unavailable'}
    if config.get('status') != 'loaded':
        return result
    squared = np.sum(xyz[finite] * xyz[finite], axis=1)
    near2, far2 = config['distance_near_thresh']**2, config['distance_far_thresh']**2
    result.update({'input_points_within_range': int(((squared > near2) & (squared < far2)).sum()),
                   'input_points_at_or_inside_near': int((squared <= near2).sum()),
                   'input_points_at_or_beyond_far': int((squared >= far2).sum())})
    target = config['random_downsample_target']
    rate = target / width if target > 0 and width else config['random_downsample_rate']
    result['sampling_rate_parameter'] = rate if width else None
    if width and config['use_random_grid_downsampling'] and rate >= .99:
        # Pinned gtsam_points returns a full clone before voxelizing at >= .99.
        result.update({'prediction_status': 'random_grid_passthrough_assuming_config_and_delivery',
                       'predicted_downsampled_points': width,
                       'predicted_filtered_points': result['input_points_within_range']})
    else:
        result['prediction_status'] = 'not_predicted_for_this_sampling_branch'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=int, default=90, help='wall-clock capture duration (1 to 600 s)')
    parser.add_argument('--telemetry', action='store_true', help='collect input and simulation clock counters')
    parser.add_argument('--subscribe-map', action='store_true', help='subscribe to full global map; affects GLIM workload')
    parser.add_argument('--checkpoint-seconds', type=int, default=15, help='telemetry checkpoint wall interval (1 to 600)')
    parser.add_argument('--samples-jsonl', action='store_true',
                        help='emit timestamped matched pose samples and summaries as JSON Lines on stdout')
    parser.add_argument('--scan-stats', action='store_true', help='stream adapter input and conditional preprocess predictions')
    parser.add_argument('--scan-config', default='/workspace/install/share/g1_sim/glim_gpu_config/config_preprocess.json',
                        help='image preprocess config snapshot (default: GPU profile)')
    parser.add_argument('--ate', action='store_true',
                        help='add the explicit absolute-trajectory-error block (single first-pose gauge, per stream)')
    parser.add_argument('--rpe', action='store_true',
                        help='add gauge-free relative pose error at 1 m, 10 m and 1 s on the optimized global stream')
    parser.add_argument('--loop', action='store_true',
                        help='add loop-closure analysis: revisit residuals, full-stream correction epochs, and ATE/RPE before vs after the first epoch')
    args = parser.parse_args()
    if not 1 <= args.seconds <= 600 or not 1 <= args.checkpoint_seconds <= 600:
        parser.error('durations must be between 1 and 600 seconds')
    if args.scan_stats and not args.samples_jsonl:
        parser.error('--scan-stats requires --samples-jsonl')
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

    scan_config = read_scan_config(args.scan_config) if args.scan_stats else None
    scan_counters = {'received': 0, 'valid_layout': 0, 'invalid_layout': 0,
                     'invalid_stamp': 0, 'nonincreasing_stamp': 0, 'last_stamp_ns': None}
    if args.scan_stats:
        from sensor_msgs.msg import PointCloud2
        from rclpy.qos import qos_profile_sensor_data
        def scan_cb(msg):
            now = time.time_ns()  # observer callback wall time; not GLIM processing time
            stamp = stamp_ns(msg.header.stamp)
            scan_counters['received'] += 1
            if stamp <= 0:
                scan_counters['invalid_stamp'] += 1
            if scan_counters['last_stamp_ns'] is not None and stamp <= scan_counters['last_stamp_ns']:
                scan_counters['nonincreasing_stamp'] += 1
            scan_counters['last_stamp_ns'] = stamp
            row = {'kind': 'scan', 'stamp_ns': stamp, 'observer_wall_time_ns': now,
                   'frame_id': str(msg.header.frame_id)}
            try:
                row.update(scan_counts(msg, scan_config))
                scan_counters['valid_layout'] += 1
                if scan_counters['valid_layout'] == 1:
                    print('SCAN READY: received an adapter cloud.', file=sys.stderr, flush=True)
            except (ValueError, TypeError, BufferError) as exc:
                row['error'] = str(exc)
                scan_counters['invalid_layout'] += 1
            print(json.dumps(row, allow_nan=False), flush=True)
        node.create_subscription(PointCloud2, '/g1/glim/points', scan_cb, qos_profile_sensor_data)

    start = time.monotonic()
    def snapshot(kind):
        result = {'note': 'Diagnostic only: independently first-pose aligned streams, not an absolute map accuracy or loop-closure test.',
                  'counters': dict(counters), 'local_odom_imu': odom.result(), 'global_pose_imu': global_pose.result()}
        if args.ate:
            result['ate'] = {
                'gauge': ('one first-pose alignment per estimate stream, taken '
                          'at its first time-matched pose and held constant; '
                          'simulated truth never feeds SLAM'),
                'streams': {'odom': ate_block(odom),
                            'global': ate_block(global_pose)},
            }
        if args.rpe:
            result['rpe'] = rpe_report(global_pose.pairs)
        if args.loop:
            est_rows = [(row[0], (row[1], row[2])) for row in global_pose.pairs]
            est_rows.extend(global_pose.pending)
            est_rows.sort(key=lambda e: e[0])
            result['loop_closure'] = loop_report(global_pose, est_rows)
        if telemetry is not None or args.samples_jsonl:
            result['kind'] = kind
        if args.samples_jsonl:
            result['wall_elapsed_s'] = time.monotonic() - start
        if args.scan_stats:
            result['scan_counters'] = dict(scan_counters)
        if telemetry is not None:
            result['telemetry'] = telemetry.result(time.monotonic() - start, node.count_subscribers('/glim_ros/map'))
        return result

    if args.samples_jsonl:
        metadata = {'kind': 'start', 'schema': 'g1-glim-pose-samples-v1',
                    'wall_duration_s': args.seconds, 'max_match_delta_ns': odom.max_delta_ns,
                    'note': 'Passive observer; each estimate stream is independently first-pose aligned to IMU truth.'}
        if args.scan_stats:
            metadata['scan_config_snapshot'] = scan_config
            metadata['scan_note'] = 'Observed adapter input; predicted preprocess counts are conditional, not GLIM internal measurements.'
        print(json.dumps(metadata, allow_nan=False), flush=True)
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
