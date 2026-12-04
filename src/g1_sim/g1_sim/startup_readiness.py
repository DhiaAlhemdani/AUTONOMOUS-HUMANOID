"""ROS graph prerequisites for the opt-in same-run fusion experiment.

Endpoint discovery is necessary but not sufficient for deterministic delivery or
successful filter initialization. This does not wait for output samples: simulated
time and sensor publication must start before such samples can exist.
"""
import math

# A nonzero ROS clock unblocks robot_localization initialization while MuJoCo
# remains at t=0. The first physics tick is 10 ms in the pinned model.
BOOTSTRAP_CLOCK_NS = 1

# Each topic requires one publisher and the listed consumers. The nodes are named
# explicitly in mapping.launch.py; exact names avoid mistaking an unrelated reader
# for an experiment component.
REQUIRED_LINKS = {
    '/g1/imu': ('g1_sim', ('g1_imu_filter',)),
    '/g1/fusion/geometry': ('g1_sim', ('g1_geometry_odometry',)),
    '/g1/ablation/depth_only/geometry': ('g1_sim', ('g1_depth_only_icp',)),
    '/g1/ablation/lidar_only/geometry': ('g1_sim', ('g1_lidar_only_icp',)),
    '/g1/fusion/imu': ('g1_imu_filter', ('g1_fusion_ekf', 'g1_no_imu_attitude_ekf',
                                          'g1_delayed_attitude_ekf', 'g1_attitude_gate', 'g1_fusion_evaluation')),
    '/g1/fusion/icp_odom': ('g1_geometry_odometry', ('g1_fusion_ekf', 'g1_no_imu_ekf',
                                                    'g1_no_imu_attitude_ekf', 'g1_delayed_attitude_ekf',
                                                    'g1_fusion_evaluation')),
    '/g1/ablation/delayed_attitude/imu': ('g1_attitude_gate', ('g1_delayed_attitude_ekf', 'g1_fusion_evaluation')),
    '/g1/ground_truth/tracking_pose': ('g1_sim', ('g1_fusion_evaluation',)),
    '/g1/ground_truth/imu_pose': ('g1_sim', ('g1_fusion_evaluation',)),
    '/g1/fusion/odometry': ('g1_fusion_ekf', ('g1_fusion_evaluation',)),
    '/g1/ablation/depth_only/odometry': ('g1_depth_only_icp', ('g1_fusion_evaluation',)),
    '/g1/ablation/lidar_only/odometry': ('g1_lidar_only_icp', ('g1_fusion_evaluation',)),
    '/g1/ablation/no_imu/odometry': ('g1_no_imu_ekf', ('g1_fusion_evaluation',)),
    '/g1/ablation/no_imu_attitude/odometry': ('g1_no_imu_attitude_ekf', ('g1_fusion_evaluation',)),
    '/g1/ablation/delayed_attitude/odometry': ('g1_delayed_attitude_ekf', ('g1_fusion_evaluation',)),
    '/g1/ablation/delayed_attitude/gate_status': ('g1_attitude_gate', ('g1_fusion_evaluation',)),
    '/g1/fusion/startup_status': ('g1_sim', ('g1_fusion_evaluation',)),
    '/clock': ('g1_sim', ('g1_imu_filter', 'g1_geometry_odometry', 'g1_fusion_ekf',
                          'g1_depth_only_icp', 'g1_lidar_only_icp', 'g1_no_imu_ekf',
                          'g1_no_imu_attitude_ekf', 'g1_delayed_attitude_ekf', 'g1_attitude_gate')),
}


def missing_links(endpoint_lookup, compatible, *, recorder=False):
    """Return missing named or incompatible links (namespace must be root)."""
    missing = []
    links = dict(REQUIRED_LINKS)
    if recorder:
        for topic in ('/g1/fusion/imu', '/g1/fusion/icp_odom', '/g1/ground_truth/tracking_pose'):
            publisher, subscribers = links[topic]
            links[topic] = (publisher, subscribers + ('g1_fusion_recorder',))
        links['/tf'] = ('g1_sim', ('g1_fusion_recorder',))
        links['/g1/fusion/test_config'] = ('g1_sim', ('g1_fusion_recorder',))
    for topic, (publisher, subscribers) in links.items():
        pubs, subs = endpoint_lookup(topic)
        selected = [p for p in pubs if p.node_name == publisher and p.node_namespace == '/']
        if not selected:
            missing.append(f'{topic}:publisher:{publisher}')
        for name in subscribers:
            matches = [s for s in subs if s.node_name == name and s.node_namespace == '/']
            if not matches:
                missing.append(f'{topic}:subscriber:{name}')
            elif selected and not any(compatible(p, s) for p in selected for s in matches):
                missing.append(f'{topic}:incompatible:{publisher}->{name}')
    return missing


class StartupReadiness:
    """Wait for a continuously discovered graph or fail closed on wall timeout."""
    def __init__(self, *, settle_seconds=1.0, timeout_seconds=120.0):
        if not (math.isfinite(settle_seconds) and math.isfinite(timeout_seconds)
                and 0 < settle_seconds < timeout_seconds):
            raise ValueError('startup settle and timeout must be finite and positive')
        self.settle_seconds, self.timeout_seconds = settle_seconds, timeout_seconds
        self.first = self.good_since = None
        self.state = 'waiting'
        self.missing = []
        self.elapsed = 0.0

    def update(self, now, missing):
        if not math.isfinite(now) or (self.first is not None and now < self.first + self.elapsed):
            raise ValueError('startup wall clock must be finite and monotonic')
        if self.state != 'waiting':
            return self.state
        if self.first is None:
            self.first = now
        self.elapsed = now - self.first
        self.missing = list(missing)
        if self.elapsed >= self.timeout_seconds:
            self.state = 'failed'
        elif self.missing:
            self.good_since = None
        else:
            if self.good_since is None:
                self.good_since = now
            if now - self.good_since >= self.settle_seconds:
                self.state = 'ready'
        return self.state

    def status(self):
        return {'state': self.state, 'missing_links': self.missing, 'wall_elapsed_s': self.elapsed,
                'settle_seconds': self.settle_seconds, 'timeout_seconds': self.timeout_seconds,
                'bootstrap_clock_ns': BOOTSTRAP_CLOCK_NS,
                'method': 'named root-namespace DDS graph endpoints with no known QoS incompatibility, stable for wall-time settle interval; not output or delivery verification'}


def validate_startup_status(required, status, config):
    if not required:
        return None
    if not isinstance(config, dict) or config.get('experiment_startup_barrier') is not True:
        return 'Simulator did not report enabling the startup barrier'
    if not isinstance(status, dict) or status.get('state') != 'ready':
        return 'Startup barrier did not report ready'
    if status.get('missing_links') != []:
        return 'Ready status has missing or invalid links'
    return None
