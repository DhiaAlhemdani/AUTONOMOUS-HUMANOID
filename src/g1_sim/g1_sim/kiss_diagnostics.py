"""Subscriber-only KISS diagnostics; heuristics are not a tracking-loss detector."""
from collections import deque
import math

import numpy as np


class KissDiagnostics:
    # Deliberately generous anomaly thresholds; not policy or estimator guarantees.
    MAX_SPEED_M_S = 3.0
    MAX_ANGULAR_SPEED_RAD_S = 3.0
    MAX_INTERVAL_S = .5
    SPARSE_POINTS = 50

    def __init__(self, history_size=50):
        self.scans = deque(maxlen=history_size)
        self.odometry = deque(maxlen=history_size)
        self.coverage = None
        self.coverage_history = deque(maxlen=history_size)
        self.previous = None
        self.warning = None  # Latched until process restart, not automatically cleared.
        self.warning_event = None

    def observe_scan(self, stamp, wall, frame, width, height, points=None):
        count = max(0, int(width) * int(height))
        sample = {'stamp_s': stamp, 'received_wall_s': wall, 'frame_id': frame, 'point_slots': count,
                  'azimuth_sectors_occupied': None, 'azimuth_sector_count': 12}
        if points is not None:
            arr = np.asarray(points)
            if arr.ndim == 2 and arr.shape[1] == 3:
                arr = arr[np.isfinite(arr).all(axis=1)]
                angles = np.arctan2(arr[:, 1], arr[:, 0])
                sectors = np.minimum(((angles + math.pi) * (12 / (2 * math.pi))).astype(int), 11)
                sample['finite_points'] = len(arr)
                sample['azimuth_sectors_occupied'] = int(len(np.unique(sectors)))
        self.scans.append(sample)
        usable = sample.get('finite_points', count)
        if frame == 'g1_tracking_link' and usable <= self.SPARSE_POINTS:
            return self._warn('sparse_input_cloud', sample)
        return None

    def observe_coverage(self, value, wall):
        """Keep only bounded values from the simulator's existing coverage message."""
        if not isinstance(value, dict):
            return
        try:
            sensors = value['returns']
            stamp = float(value['sim_time_s'])
            if not math.isfinite(stamp):
                return
            self.coverage = {'stamp_s': stamp, 'received_wall_s': wall,
                             'rays_per_lidar': int(value['rays_per_lidar']),
                             'published_points': {s: int(sensors[s]['published_points']) for s in ('left', 'right')},
                             'self_blocked_rays': {s: int(sensors[s]['self_blocked_rays']) for s in ('left', 'right')},
                             'frame_wall_cells': {s: int(value['frame_wall_cells'][s]) for s in ('left', 'right')}}
            self.coverage_history.append(self.coverage)
        except (KeyError, ValueError, TypeError, OverflowError):
            return

    def observe_odom(self, stamp, wall, frame, child, position, quaternion):
        values = (*position, *quaternion, stamp, wall)
        if (frame != 'odom' or child != 'g1_tracking_link' or not all(math.isfinite(v) for v in values)):
            return self._warn('invalid_odometry', {'stamp_s': stamp if math.isfinite(stamp) else None,
                                                   'frame_id': frame, 'child_frame_id': child})
        norm = math.hypot(*quaternion)
        if not math.isfinite(norm) or norm < 1e-6:
            return self._warn('invalid_odometry', {'stamp_s': stamp, 'reason': 'zero quaternion'})
        q = tuple(v / norm for v in quaternion)
        sample = {'stamp_s': stamp, 'received_wall_s': wall, 'position_m': list(position),
                  'quaternion_xyzw': list(q), 'interval_s': None, 'translation_m': None,
                  'rotation_rad': None, 'speed_m_s': None, 'angular_speed_rad_s': None}
        event = None
        if self.previous is not None:
            prev = self.previous
            dt = stamp - prev['stamp_s']
            sample['interval_s'] = dt
            if dt <= 0:
                event = self._warn('non_increasing_odometry_stamp', sample)
            elif dt > self.MAX_INTERVAL_S:
                event = self._warn('odometry_time_gap', sample)
            else:
                distance = math.dist(position, prev['position_m'])
                dot = min(1., abs(sum(a*b for a, b in zip(q, prev['quaternion_xyzw']))))
                angle = 2 * math.acos(dot)
                speed, angular_speed = distance / dt, angle / dt
                if not all(math.isfinite(v) for v in (distance, angle, speed, angular_speed)):
                    return self._warn('invalid_odometry_increment', {'stamp_s': stamp})
                sample.update(translation_m=distance, rotation_rad=angle, speed_m_s=speed,
                              angular_speed_rad_s=angular_speed)
                if sample['speed_m_s'] > self.MAX_SPEED_M_S or sample['angular_speed_rad_s'] > self.MAX_ANGULAR_SPEED_RAD_S:
                    event = self._warn('implausible_odometry_increment', sample)
        self.odometry.append(sample)
        # Ignore duplicate/out-of-order timestamps as a new baseline.
        if self.previous is None or stamp > self.previous['stamp_s']:
            self.previous = sample
        return event

    def _warn(self, reason, sample):
        if self.warning is not None:
            return None
        self.warning = reason
        self.warning_event = {'reason': reason, 'trigger': dict(sample),
                              'recent_scans': list(self.scans), 'recent_odometry': list(self.odometry),
                              'latest_coverage': self.coverage,
                              'limits': {'sparse_points_at_or_below': self.SPARSE_POINTS,
                                         'max_interval_s': self.MAX_INTERVAL_S,
                                         'max_speed_m_s': self.MAX_SPEED_M_S,
                                         'max_angular_speed_rad_s': self.MAX_ANGULAR_SPEED_RAD_S},
                              'note': ('Heuristic warning, not proof of tracking loss. Samples are in receive order; '
                                       'scan and coverage timestamps may not match odometry. No reset or TF change.')}
        return self.warning_event

    def status(self):
        return {'warning_latched': self.warning, 'latest_scan': self.scans[-1] if self.scans else None,
                'latest_odometry_increment': self.odometry[-1] if self.odometry else None,
                'latest_coverage': self.coverage,
                'interpretation': 'Warning heuristics can miss drift and produce false alarms; tracking accuracy remains unknown.'}
