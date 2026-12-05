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
    errors, angles, moving, truth_positions, est_positions, axes, stamps = [], [], [], [], [], [], []
    for t, p, q, gp, gq in pairs:
        aligned = alignment @ p + offset
        error = float(np.linalg.norm(aligned - gp))
        angle_matrix = rotation(gq).T @ alignment @ rotation(q)
        angle = math.degrees(math.acos(float(np.clip((np.trace(angle_matrix) - 1) / 2, -1, 1))))
        errors.append(error)
        angles.append(angle)
        # ZYX Euler decomposition of truth^-1 * aligned-estimate rotation.
        axes.append(np.degrees([math.atan2(angle_matrix[2, 1], angle_matrix[2, 2]),
                                math.atan2(-angle_matrix[2, 0], math.hypot(angle_matrix[2, 1], angle_matrix[2, 2])),
                                math.atan2(angle_matrix[1, 0], angle_matrix[0, 0])]))
        stamps.append(t)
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
    axes = np.asarray(axes)
    phases = {}
    for name, lo, hi in [('settling_0_5s', 0, 5), ('motion_5_25s', 5, 25), ('post_motion_25s_plus', 25, math.inf)]:
        phase_axes = axes[[lo <= t < hi for t in stamps]]
        phases[name] = {axis: {'mean_signed': float(np.mean(phase_axes[:, i])),
                               'rmse': float(np.sqrt(np.mean(phase_axes[:, i] ** 2))),
                               'final_signed': float(phase_axes[-1, i])}
                        for i, axis in enumerate(('roll', 'pitch', 'yaw'))} if len(phase_axes) else None
        if phases[name] is not None:
            phases[name]['samples'] = len(phase_axes)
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
        'first_error_threshold_exceedance': {
            'translation_0_5m': next(({'stamp_s': t, 'error_m': e} for t, e in zip(stamps, errors) if e > 0.5), None),
            'rotation_10deg': next(({'stamp_s': t, 'error_deg': e} for t, e in zip(stamps, angles) if e > 10.0), None),
            'note': 'Evaluation-only truth comparison, first-pose aligned; thresholds are diagnostic, not tracking-loss claims.'},
        'moving_translation_error_m': _summary(moving),
        'rotation_components_by_fixture_phase_deg': phases,
        'rotation_components_definition': 'ZYX Euler of truth_rotation^-1 times first-pose-aligned estimate; signed, local axes',
        'moving_speed_threshold_m_s': moving_speed,
        'moving_definition': 'ground-truth displacement between consecutive matches divided by interval; intervals over 0.5 s excluded',
    }


def compare_common(truth_samples, streams, reference='icp', *, max_truth_gap=0.05, max_estimate_gap=0.3):
    """Compare all streams on common reference timestamps without extrapolation.

    Each is aligned using the same first common truth pose; interpolation does not
    bridge a longer gap. The reference is typically the full-geometry ICP stream.
    """
    if reference not in streams or len(streams) < 2:
        raise ValueError('A reference and at least two streams are required')
    if not math.isfinite(max_truth_gap) or max_truth_gap <= 0 or not math.isfinite(max_estimate_gap) or max_estimate_gap <= 0:
        raise ValueError('Interpolation gaps must be finite and positive')
    truth, _ = _prepare(truth_samples)
    prepared = {name: _prepare(samples)[0] for name, samples in streams.items()}
    if len(truth) < 2 or any(len(samples) < 2 for samples in prepared.values()):
        raise ValueError('Need two valid truth samples and two valid samples from every comparison stream')
    times = {name: [s[0] for s in values] for name, values in prepared.items()}
    truth_times = [s[0] for s in truth]
    common_truth = []
    common_estimates = {name: [] for name in streams}
    for t, _, _ in prepared[reference]:
        gt = _interpolate(truth, truth_times, t, max_truth_gap)
        matches = {name: _interpolate(values, times[name], t, max_estimate_gap)
                   for name, values in prepared.items()}
        if gt is None or any(value is None for value in matches.values()):
            continue
        common_truth.append((t, *gt))
        for name, value in matches.items():
            common_estimates[name].append((t, *value))
    if len(common_truth) < 2:
        raise ValueError('Fewer than two timestamps are shared by all streams')
    # Exact timestamps prevent a later matching operation from bridging missing data.
    results = {name: analyze(common_truth, samples, max_truth_gap=max_truth_gap)
               for name, samples in common_estimates.items()}
    return {'reference': reference, 'reference_samples': len(prepared[reference]),
            'common_samples': len(common_truth), 'reference_samples_excluded': len(prepared[reference]) - len(common_truth),
            'common_first_stamp_s': common_truth[0][0], 'common_last_stamp_s': common_truth[-1][0],
            'max_estimate_interpolation_gap_s': max_estimate_gap,
            'method': 'Reference timestamps common to all streams; interpolate without extrapolation, independently align each at the same first common time.',
            'streams': results}


def initialization_diagnostic(truth_samples, estimate_samples, *, max_truth_gap=0.05):
    """First-aligned early orientation trace and sensitivity to later anchors.

    Timestamps are absolute simulation seconds. Anchor selection may include a
    different remaining interval; this is not an independent accuracy benchmark.
    """
    if not math.isfinite(max_truth_gap) or max_truth_gap <= 0:
        raise ValueError('Truth interpolation gap must be finite and positive')
    truth, _ = _prepare(truth_samples)
    estimates, _ = _prepare(estimate_samples)
    if len(truth) < 2 or len(estimates) < 2:
        raise ValueError('Need valid truth and orientation estimates')
    times = [x[0] for x in truth]
    pairs = []
    for t, p, q in estimates:
        gt = _interpolate(truth, times, t, max_truth_gap)
        if gt is not None:
            pairs.append((t, p, q, *gt))
    if len(pairs) < 2:
        raise ValueError('Fewer than two matched poses for initialization diagnostic')
    alignment = rotation(pairs[0][4]) @ rotation(pairs[0][2]).T
    trace = []
    for target in (0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0):
        candidates = [p for p in pairs if target <= p[0] <= target + 0.1]
        if not candidates:
            trace.append({'target_stamp_s': target, 'sample': None})
            continue
        t, _, q, _, gtq = candidates[0]
        matrix = rotation(gtq).T @ alignment @ rotation(q)
        angle = math.degrees(math.acos(float(np.clip((np.trace(matrix) - 1) / 2, -1, 1))))
        roll = math.degrees(math.atan2(matrix[2, 1], matrix[2, 2]))
        pitch = math.degrees(math.atan2(-matrix[2, 0], math.hypot(matrix[2, 1], matrix[2, 2])))
        yaw = math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
        trace.append({'target_stamp_s': target, 'sample': {'stamp_s': t, 'angle_deg': angle,
                      'roll_deg': roll, 'pitch_deg': pitch, 'yaw_deg': yaw}})
    sensitivity = []
    for anchor in (0.0, 0.2, 0.5, 1.0, 3.0):
        selected = [p[:3] for p in pairs if p[0] >= anchor]
        if len(selected) < 2:
            sensitivity.append({'requested_anchor_s': anchor, 'error': 'Insufficient later samples'})
            continue
        stats = analyze(truth, selected, max_truth_gap=max_truth_gap)
        sensitivity.append({'requested_anchor_s': anchor, 'actual_anchor_s': stats['first_stamp_s'],
                            'last_stamp_s': stats['last_stamp_s'], 'samples': stats['matched_samples'],
                            'translation_rmse_m': stats['translation_error_m']['rmse'],
                            'rotation_rmse_deg': stats['rotation_error_deg']['rmse'],
                            'rotation_max_deg': stats['rotation_error_deg']['max']})
    return {'trace_alignment_stamp_s': pairs[0][0],
            'trace_definition': 'Relative to first matched truth and estimate orientation; ZYX body-axis error. No extrapolation.',
            'orientation_trace': trace, 'anchor_sensitivity': sensitivity,
            'anchor_note': 'Each anchor changes the alignment and the remaining evaluation interval; not a controlled performance ranking.'}
