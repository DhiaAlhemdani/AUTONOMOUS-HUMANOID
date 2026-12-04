"""Time-aligned trajectory comparison; no ROS dependencies.

Each pose is (timestamp seconds, position xyz, quaternion wxyz). Frame alignment
uses only the first synchronized pair; later truth is never used to fit a path.
"""
import bisect
import math

import numpy as np

from .fusion_geometry import rotation


def _normalize(q):
    q = np.asarray(q, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-9:
        raise ValueError('Invalid quaternion')
    return q / np.linalg.norm(q)


def _prepare(samples):
    """Remove invalid samples, duplicates and out-of-order timestamps; retain arrival order."""
    result, rejected = [], 0
    for stamp, p, q in samples:
        try:
            p = np.asarray(p, dtype=float)
            q = _normalize(q)
            if not math.isfinite(stamp) or p.shape != (3,) or not np.isfinite(p).all():
                raise ValueError('Invalid position or timestamp')
            if result and stamp <= result[-1][0]:
                raise ValueError('Non-increasing timestamp')
            result.append((float(stamp), p, q))
        except (ValueError, TypeError):
            rejected += 1
    return result, rejected


def _slerp(q1, q2, fraction):
    dot = float(np.dot(q1, q2))
    if dot < 0:
        q2, dot = -q2, -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        return _normalize(q1 + fraction * (q2 - q1))
    angle = math.acos(dot)
    return (math.sin((1 - fraction) * angle) * q1 + math.sin(fraction * angle) * q2) / math.sin(angle)


def _interpolate(truth, times, timestamp, max_gap):
    i = bisect.bisect_left(times, timestamp)
    if i < len(times) and abs(times[i] - timestamp) <= 1e-9:
        return truth[i][1], truth[i][2]
    if i == 0 or i == len(times):
        return None  # never extrapolate
    t0, p0, q0 = truth[i - 1]
    t1, p1, q1 = truth[i]
    if t1 - t0 > max_gap:
        return None
    alpha = (timestamp - t0) / (t1 - t0)
    return p0 * (1 - alpha) + p1 * alpha, _slerp(q0, q1, alpha)


def _summary(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None
    return {'samples': len(values), 'median': float(np.median(values)),
            'rmse': float(np.sqrt(np.mean(values ** 2))),
            'p90': float(np.percentile(values, 90)), 'max': float(np.max(values)),
            'final': float(values[-1])}


def analyze(truth_samples, estimate_samples, *, max_truth_gap=0.05, moving_speed=0.01):
    if not math.isfinite(max_truth_gap) or max_truth_gap <= 0 or not math.isfinite(moving_speed) or moving_speed < 0:
        raise ValueError('Invalid maximum interpolation gap or movement threshold')
    truth, truth_rejected = _prepare(truth_samples)
    estimates, estimate_rejected = _prepare(estimate_samples)
    if len(truth) < 2 or len(estimates) < 2:
        raise ValueError('Need at least two valid samples from both truth and estimate')
    times = [s[0] for s in truth]
    pairs = []
    for t, p, q in estimates:
        matched = _interpolate(truth, times, t, max_truth_gap)
        if matched is not None:
            pairs.append((t, p, q, *matched))
    if len(pairs) < 2:
        raise ValueError('Fewer than two timestamps match; check clocks, frames and interpolation gap')
    _, p0, q0, gt0, gq0 = pairs[0]
    # T_truth_est = T_truth_first * inverse(T_est_first).
    alignment = rotation(gq0) @ rotation(q0).T
    offset = gt0 - alignment @ p0
    errors, angles, moving, truth_positions, est_positions = [], [], [], [], []
    for t, p, q, gp, gq in pairs:
        aligned = alignment @ p + offset
        error = float(np.linalg.norm(aligned - gp))
        angle_matrix = rotation(gq).T @ alignment @ rotation(q)
        angle = math.degrees(math.acos(float(np.clip((np.trace(angle_matrix) - 1) / 2, -1, 1))))
        errors.append(error)
        angles.append(angle)
        truth_positions.append(gp)
        est_positions.append(aligned)
        if len(truth_positions) > 1:
            dt = t - pairs[len(truth_positions) - 2][0]
            speed = np.linalg.norm(gp - truth_positions[-2]) / dt
            # A long tracking gap cannot tell us when motion occurred.
            if dt <= 0.5 and speed >= moving_speed:
                moving.append(error)
    gaps = np.diff([p[0] for p in pairs])
    gt_displacement = float(np.linalg.norm(truth_positions[-1] - truth_positions[0]))
    est_displacement = float(np.linalg.norm(est_positions[-1] - est_positions[0]))
    return {
        'first_stamp_s': pairs[0][0], 'last_stamp_s': pairs[-1][0],
        'recording_truth_start_s': truth[0][0], 'recording_truth_end_s': truth[-1][0],
        'leading_unmatched_s': max(0.0, pairs[0][0] - truth[0][0]),
        'trailing_unmatched_s': max(0.0, truth[-1][0] - pairs[-1][0]),
        'matched_samples': len(pairs), 'unmatched_estimate_samples': len(estimates) - len(pairs),
        'rejected_truth_samples': truth_rejected, 'rejected_estimate_samples': estimate_rejected,
        'max_matched_gap_s': float(max(gaps)), 'gaps_over_0_5s': int(np.count_nonzero(gaps > 0.5)),
        'truth_displacement_m': gt_displacement, 'estimate_displacement_m': est_displacement,
        'truth_matched_path_length_m': float(sum(np.linalg.norm(b - a) for a, b in zip(truth_positions, truth_positions[1:]))),
        'translation_error_m': _summary(errors), 'rotation_error_deg': _summary(angles),
        'moving_translation_error_m': _summary(moving),
        'moving_speed_threshold_m_s': moving_speed,
        'moving_definition': 'ground-truth displacement between consecutive matches divided by interval; intervals over 0.5 s excluded',
    }
