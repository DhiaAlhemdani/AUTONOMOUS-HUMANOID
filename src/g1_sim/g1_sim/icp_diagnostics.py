"""Bounded observations around ICP loss; never used as an odometry input."""
from collections import deque
import math


def finite(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def transform_components(transform):
    if transform is None:
        return None
    translation, rotation = transform.translation, transform.rotation
    return {'translation': [finite(getattr(translation, axis)) for axis in 'xyz'],
            'quaternion_xyzw': [finite(getattr(rotation, axis)) for axis in 'xyzw']}


def icp_sample(msg, stamp, wall):
    fields = ('interval', 'icp_inliers_ratio', 'icp_correspondences', 'icp_translation',
              'icp_rotation', 'icp_structural_complexity', 'icp_structural_distribution',
              'local_scan_map_size', 'time_estimation')
    sample = {name: finite(getattr(msg, name, None)) for name in fields}
    sample.update(stamp_s=finite(stamp), received_wall_s=finite(wall), lost=bool(msg.lost),
                  guess=transform_components(getattr(msg, 'guess', None)))
    return sample


class IcpDiagnostics:
    def __init__(self, history_size=8):
        self.history = deque(maxlen=history_size)
        self.cloud = None
        self.tracking_tf = None
        self.loss_events = 0

    def observe_cloud(self, stamp, wall, frame, width, height):
        self.cloud = {'stamp_s': finite(stamp), 'received_wall_s': finite(wall),
                      'frame_id': str(frame), 'point_slots': int(width) * int(height)}

    def observe_tracking_tf(self, stamp, wall):
        self.tracking_tf = {'stamp_s': finite(stamp), 'received_wall_s': finite(wall)}

    def observe_icp(self, msg, stamp, wall, transition_to_loss):
        sample = icp_sample(msg, stamp, wall)
        event = None
        if transition_to_loss:
            self.loss_events += 1
            event = {'loss_event': self.loss_events, 'prior_icp_samples': list(self.history),
                     'lost_sample': sample, 'latest_observed_cloud': self.cloud,
                     'latest_observed_tracking_tf': self.tracking_tf,
                     'note': ('Receive order is not timestamp order. The latest observed cloud/TF '
                              'may not correspond to the ICP sample; point_slots includes invalid points.')}
        self.history.append(sample)
        return event
