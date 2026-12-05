"""Conservative RTAB-Map event/graph bookkeeping; no ground truth input."""


class SlamStatus:
    def __init__(self, mode, database_path, odometry_mode):
        if mode not in ('mapping', 'localization'):
            raise ValueError('Unknown SLAM mode')
        self.mode, self.database_path, self.odometry_mode = mode, database_path, odometry_mode
        self.info_samples = 0
        self.last_info_stamp = None
        self.graph_samples = 0
        self.last_graph_stamp = None
        self.node_count = 0
        self.graph_loop_links = {'global': 0, 'spatial': 0, 'temporal': 0, 'user': 0}
        self.loops, self.proximity = set(), set()
        self.loop_info_samples = self.proximity_info_samples = 0
        self.last_ref_id = None
        self.map_odom_seen = self.odom_tracking_seen = False
        self.icp_lost = None
        self.icp_stamp = None
        self.icp_interval = None

    def observe_info(self, stamp, ref_id, loop_id, proximity_id):
        self.info_samples += 1
        self.last_info_stamp, self.last_ref_id = stamp, int(ref_id)
        self.loop_info_samples += int(loop_id > 0)
        self.proximity_info_samples += int(proximity_id > 0)
        if ref_id > 0 and loop_id > 0:
            self.loops.add((int(ref_id), int(loop_id)))
        if ref_id > 0 and proximity_id > 0:
            self.proximity.add((int(ref_id), int(proximity_id)))

    def observe_graph(self, stamp, pose_ids, links):
        self.graph_samples += 1
        self.last_graph_stamp = stamp
        self.node_count = len({int(p) for p in pose_ids if p > 0})
        counts = {}
        for kind, name in ((1, 'global'), (2, 'spatial'), (3, 'temporal'), (4, 'user')):
            counts[name] = len({(min(int(a), int(b)), max(int(a), int(b))) for a, b, t in links
                                if int(t) == kind and a > 0 and b > 0 and a != b})
        self.graph_loop_links = counts

    def observe_icp(self, stamp, lost, interval):
        import math
        self.icp_lost = bool(lost)
        self.icp_stamp = float(stamp) if math.isfinite(stamp) else None
        self.icp_interval = float(interval) if math.isfinite(interval) and interval >= 0 else None

    def observe_tf(self, parent, child):
        if (parent, child) == ('map', 'odom'):
            self.map_odom_seen = True
        elif (parent, child) == ('odom', 'g1_tracking_link'):
            self.odom_tracking_seen = True

    def status(self):
        event_count = self.loop_info_samples + self.proximity_info_samples
        return {'mode': self.mode, 'database_path': self.database_path, 'odometry_mode': self.odometry_mode,
                'info_samples': self.info_samples, 'last_info_stamp_s': self.last_info_stamp,
                'last_ref_id': self.last_ref_id, 'graph_samples': self.graph_samples,
                'last_graph_stamp_s': self.last_graph_stamp, 'graph_nodes': self.node_count,
                'graph_loop_links_by_type': self.graph_loop_links,
                'info_samples_with_global_loop_id': self.loop_info_samples,
                'info_samples_with_proximity_id': self.proximity_info_samples,
                'unique_global_loop_id_pairs': len(self.loops), 'unique_proximity_id_pairs': len(self.proximity),
                'localization_event_ever_reported': bool(self.mode == 'localization' and event_count),
                'map_to_odom_tf_ever_seen': self.map_odom_seen, 'odom_to_tracking_tf_ever_seen': self.odom_tracking_seen,
                'icp_lost': self.icp_lost, 'icp_info_stamp_s': self.icp_stamp, 'icp_interval_s': self.icp_interval,
                'interpretation': 'RTAB-Map reported events/graph only, not verified closure accuracy or current localization confidence.'}
