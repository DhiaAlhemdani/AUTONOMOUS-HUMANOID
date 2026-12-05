"""Offline SE(3) calibration and absolute saved-map localization evaluation.

Calibration is established in the mapping run, never from localization truth.
No part of this module publishes a transform or feeds the estimator.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .fusion_geometry import rotation
from .trajectory_analysis import _interpolate, _prepare, _summary


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_new_json(path, result):
    with open(path, 'x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')


def calibration_from_pair(stamp, map_pose, truth_pose, database_path):
    """World_T_map = World_T_tracking * inverse(Map_T_tracking)."""
    prepared, rejected = _prepare([(stamp, *map_pose), (stamp + 1, *truth_pose)])
    if rejected or len(prepared) != 2 or not 0 < stamp < 5:
        raise ValueError('Calibration needs a valid matched pose before fixture motion (0 < t < 5 s)')
    _, mp, mq = prepared[0]
    _, wp, wq = prepared[1]
    R = rotation(wq) @ rotation(mq).T
    translation = wp - R @ mp
    return {'schema': 'g1-slam-calibration-draft-v1', 'database_path': str(Path(database_path).resolve()),
            'stamp_s': float(stamp), 'world_from_map_rotation': R.tolist(),
            'world_from_map_translation_m': translation.tolist(),
            'mapping_anchor_truth_position_m': wp.tolist(), 'mapping_anchor_map_position_m': mp.tolist(),
            'method': 'One synchronized mapping-run truth/RTAB-Map pose pair before fixture motion; not fitted to localization.',
            'assumption': 'Saved map frame remains fixed relative to the map frame at this mapping timestamp.'}


def _calibration_transform(calibration):
    try:
        R = np.asarray(calibration['world_from_map_rotation'], dtype=float)
        t = np.asarray(calibration['world_from_map_translation_m'], dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('Invalid calibration transform') from exc
    if (R.shape != (3, 3) or t.shape != (3,) or not np.isfinite(R).all() or not np.isfinite(t).all()
            or not np.allclose(R.T @ R, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(R), 1, atol=1e-5)):
        raise ValueError('Invalid calibration transform')
    return R, t


def seal_calibration(draft_path):
    """Bind mapping calibration to the stopped map's exact database bytes."""
    draft_path = Path(draft_path).resolve()
    with draft_path.open(encoding='utf-8') as f:
        draft = json.load(f)
    if draft.get('schema') != 'g1-slam-calibration-draft-v1':
        raise ValueError('Not a mapping calibration draft')
    _calibration_transform(draft)
    database = Path(draft['database_path']).resolve()
    if database != draft_path.parent / 'map.db' or not database.is_file():
        raise ValueError('Draft must be beside its stopped mapping map.db')
    if not 0 < float(draft['stamp_s']) < 5:
        raise ValueError('Invalid calibration timestamp')
    result = dict(draft, schema='g1-slam-calibration-v1', source_map_sha256=sha256_file(database))
    target = draft_path.parent / 'calibration.json'
    write_new_json(target, result)
    return str(target)


def validate_calibration(path, source_map):
    if not source_map or not Path(source_map).is_file():
        raise ValueError('Evaluation requires a closed source map')
    with open(path, encoding='utf-8') as f:
        result = json.load(f)
    if result.get('schema') != 'g1-slam-calibration-v1':
        raise ValueError('Invalid or unsealed mapping calibration')
    _calibration_transform(result)
    if sha256_file(source_map) != result.get('source_map_sha256'):
        raise ValueError('Calibration does not match the source map SHA-256')
    return result


def matches_test_config(config, start, odometry):
    return (isinstance(config, dict) and config.get('motion_mode') == 'tethered_test'
            and config.get('slam_landmarks') is True and config.get('slam_start') == start
            and config.get('fusion_odometry') == odometry)


def evaluate_absolute(truth_samples, pose_samples, events, calibration, max_truth_gap=0.05):
    """Evaluate map poses in the fixed world frame; no localization-time alignment.

    Event stamps are RTAB-Map Info samples, not a confidence or accuracy flag.
    """
    if not math.isfinite(max_truth_gap) or max_truth_gap <= 0:
        raise ValueError('Invalid truth interpolation gap')
    R, shift = _calibration_transform(calibration)
    truth, truth_rejected = _prepare(truth_samples)
    poses, pose_rejected = _prepare(pose_samples)
    if len(truth) < 2:
        raise ValueError('Insufficient valid ground truth')
    times = [x[0] for x in truth]
    event_stamps = sorted(t for t, loop, proximity in events if math.isfinite(t) and (loop > 0 or proximity > 0))
    event_keys = {round(t * 1e9) for t in event_stamps}
    matched = []
    for t, p, q in poses:
        gt = _interpolate(truth, times, t, max_truth_gap)
        if gt is None:
            continue
        gp, gq = gt
        err = float(np.linalg.norm(R @ p + shift - gp))
        delta = rotation(gq).T @ R @ rotation(q)
        angle = math.degrees(math.acos(float(np.clip((np.trace(delta) - 1) / 2, -1, 1))))
        matched.append((t, err, angle, gp.tolist(), p.tolist(), (R @ p + shift).tolist()))
    if not matched:
        raise ValueError('No map poses matched to ground truth without extrapolation')

    def metrics(rows):
        return {'translation_error_m': _summary([r[1] for r in rows]),
                'rotation_error_deg': _summary([r[2] for r in rows])}

    first = event_stamps[0] if event_stamps else None
    matched_events = [row for row in matched if round(row[0] * 1e9) in event_keys]
    post = [row for row in matched if first is not None and row[0] >= first]
    gaps = np.diff([r[0] for r in matched])
    return {'method': 'Absolute error using mapping-run world-from-map calibration; no localization-time alignment or trajectory fit.',
            'pose_samples': len(poses), 'truth_samples': len(truth), 'matched_samples': len(matched),
            'unmatched_pose_samples': len(poses) - len(matched), 'rejected_truth_samples': truth_rejected,
            'rejected_pose_samples': pose_rejected, 'first_matched_stamp_s': matched[0][0],
            'last_matched_stamp_s': matched[-1][0],
            'first_matched_truth_position_m': matched[0][3], 'first_matched_map_position_m': matched[0][4],
            'first_matched_estimate_in_world_m': matched[0][5],
            'max_matched_gap_s': float(max(gaps)) if len(gaps) else None,
            'truth_start_s': truth[0][0], 'truth_end_s': truth[-1][0],
            'reported_event_info_samples': len(event_stamps), 'first_reported_event_stamp_s': first,
            'event_stamp_matched_pose_samples': len(matched_events), 'post_first_event_pose_samples': len(post),
            'all_map_pose_errors': metrics(matched), 'event_timestamp_errors': metrics(matched_events),
            'post_first_event_errors': metrics(post),
            'interpretation': 'Pose output can precede localization; events are reports, not correctness or continuing confidence. Calibration assumes a fixed saved map frame.'}
