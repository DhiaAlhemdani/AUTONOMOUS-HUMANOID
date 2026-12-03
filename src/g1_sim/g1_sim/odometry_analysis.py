"""Exact-timestamp pairing and first-pose-aligned RGB-D odometry diagnostics."""

from collections import OrderedDict
import math

import numpy as np

from .pose_math import rotation_matrix


def pose_values(pose):
    p = pose.position
    q = pose.orientation
    position = np.asarray([p.x, p.y, p.z], dtype=float)
    if not np.isfinite(position).all():
        raise ValueError('Non-finite position')
    return position, rotation_matrix([q.w, q.x, q.y, q.z])


def stamp_ns(stamp):
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


class OdometryComparison:
    """Join stamped GT/VO samples; never substitutes an unmatched or lost pose."""

    def __init__(self, max_pending=1500):
        self.max_pending = max_pending
        self.gt = OrderedDict()
        self.vo = OrderedDict()
        self.count = 0
        self.lost = 0
        self.bad = 0
        self.unmatched_evicted = 0
        self.out_of_order = 0
        self.first = None
        self.last_ns = None
        self.last_vo_ns = None
        self.last_vo_status = 'no VO received'
        self.sum_squared = 0.0
        self.max_error = 0.0
        self.latest = None

    def _store(self, pending, key, value):
        pending[key] = value
        while len(pending) > self.max_pending:
            pending.popitem(last=False)
            self.unmatched_evicted += 1

    def add_ground_truth(self, msg):
        if msg.header.frame_id != 'ground_truth':
            self.bad += 1
            return
        key = stamp_ns(msg.header.stamp)
        try:
            value = pose_values(msg.pose)
        except ValueError:
            self.bad += 1
            return
        self._store(self.gt, key, value)
        self._match(key)

    def add_odometry(self, msg):
        key = stamp_ns(msg.header.stamp)
        is_latest = self.last_vo_ns is None or key >= self.last_vo_ns
        if is_latest:
            self.last_vo_ns = key
        if msg.header.frame_id != 'odom' or msg.child_frame_id != 'base_link':
            self.bad += 1
            if is_latest:
                self.last_vo_status = 'invalid frame'
            return
        # RTAB-Map's null/lost odometry uses pose covariance 9999 and zero quaternion.
        cov = msg.pose.covariance
        if any(not math.isfinite(cov[i]) or cov[i] >= 9999 for i in (0, 7, 14, 21, 28, 35)):
            self.lost += 1
            if is_latest:
                self.last_vo_status = 'lost or invalid covariance'
            return
        try:
            value = pose_values(msg.pose.pose)
        except ValueError:
            self.bad += 1
            if is_latest:
                self.last_vo_status = 'invalid pose'
            return
        if is_latest:
            self.last_vo_status = 'valid VO message'
        self._store(self.vo, key, value)
        self._match(key)

    def _match(self, key):
        if key not in self.gt or key not in self.vo:
            return
        gt_p, gt_R = self.gt.pop(key)
        vo_p, vo_R = self.vo.pop(key)
        if self.last_ns is not None and key <= self.last_ns:
            self.out_of_order += 1
            return
        if self.first is None:
            self.first = (key, gt_p, gt_R, vo_p, vo_R)
        first_ns, gt0, gtR0, vo0, voR0 = self.first
        gt_d = gtR0.T @ (gt_p - gt0)
        vo_d = voR0.T @ (vo_p - vo0)
        error = float(np.linalg.norm(gt_d - vo_d))
        R_error = (gtR0.T @ gt_R).T @ (voR0.T @ vo_R)
        angle = math.degrees(math.acos(float(np.clip((np.trace(R_error) - 1) / 2, -1, 1))))
        self.count += 1
        self.last_ns = key
        self.sum_squared += error * error
        self.max_error = max(self.max_error, error)
        self.latest = {
            'start_sim_s': first_ns / 1e9, 'last_matched_sim_s': key / 1e9,
            'ground_truth_displacement_m': float(np.linalg.norm(gt_d)),
            'visual_displacement_m': float(np.linalg.norm(vo_d)),
            'latest_translation_error_m': error,
            'translation_rmse_m': math.sqrt(self.sum_squared / self.count),
            'maximum_translation_error_m': self.max_error,
            'latest_rotation_error_deg': angle,
        }

    def summary(self):
        return {'matched_samples': self.count, 'lost_frames': self.lost,
                'invalid_messages': self.bad, 'unmatched_evicted': self.unmatched_evicted,
                'out_of_order_pairs': self.out_of_order,
                'pending_visual_samples': len(self.vo),
                'last_vo_sim_s': None if self.last_vo_ns is None else self.last_vo_ns / 1e9,
                'last_vo_status': self.last_vo_status,
                'metrics': self.latest}
