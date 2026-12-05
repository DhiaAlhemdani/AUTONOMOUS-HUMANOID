"""Evaluation-only walking ICP trajectory diagnostic; never publishes truth or TF."""
import argparse
import json
import math
import time

from .trajectory_analysis import analyze, _prepare


def pose_sample(msg, pose):
    stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
    p, q = pose.position, pose.orientation
    return stamp, (p.x, p.y, p.z), (q.w, q.x, q.y, q.z)


def make_report(truth, odom, *, complete, duration, lost_updates, loss_transitions,
                frame_rejections, max_truth_gap=0.05, backend='icp'):
    report = {'odometry_backend': backend, 'tracking_loss_signal_available': backend == 'icp',
              'complete_duration': complete, 'requested_duration_s': duration,
              'truth_samples': len(truth), 'odometry_messages': len(odom),
              'icp_info_lost_updates': lost_updates if backend == 'icp' else None,
              'icp_loss_transitions': loss_transitions if backend == 'icp' else None,
              'frame_rejections': dict(frame_rejections),
              'alignment': 'First matched pose only; no trajectory fitting.',
              'limitations': ('Truth is used for offline-style evaluation only, never sent to SLAM. '
                              'Null odometry is rejected, tracking gaps are not filled; a growing graph '
                              'or low error does not validate map or loop-closure accuracy.')}
    try:
        report['icp'] = analyze(truth, odom, max_truth_gap=max_truth_gap)
        # Fixture phases from the shared helper do not describe untethered walking.
        report['icp'].pop('rotation_components_by_fixture_phase_deg', None)
    except ValueError as exc:
        report['icp'] = {'error': str(exc)}
    return report


def compare_exact_samples(truth, combined, lidar, max_truth_gap=0.05):
    """Compare only valid poses at identical sensor stamps; never bridge a loss gap."""
    combined_valid, combined_rejected = _prepare(combined)
    lidar_valid, lidar_rejected = _prepare(lidar)
    lidar_by_stamp = {int(round(sample[0] * 1e9)): sample for sample in lidar_valid}
    pairs = [(sample, lidar_by_stamp[int(round(sample[0] * 1e9))]) for sample in combined_valid
             if int(round(sample[0] * 1e9)) in lidar_by_stamp]
    if len(pairs) < 2:
        return {'error': 'Fewer than two valid identical-stamp pairs', 'common_samples': len(pairs),
                'combined_invalid': combined_rejected, 'lidar_invalid': lidar_rejected}
    try:
        reports = {name: analyze(truth, [pair[index] for pair in pairs], max_truth_gap=max_truth_gap)
                   for index, name in enumerate(('combined', 'lidar_only'))}
        for result in reports.values():
            result.pop('rotation_components_by_fixture_phase_deg', None)
        return {'common_samples': len(pairs), 'combined_valid': len(combined_valid),
                'lidar_valid': len(lidar_valid), 'combined_invalid': combined_rejected,
                'lidar_invalid': lidar_rejected, 'streams': reports,
                'method': 'Exact identical sensor stamps, valid poses only; no interpolation across odometry loss. Each aligned at the same first truth-matched stamp.'}
    except ValueError as exc:
        return {'error': str(exc), 'common_samples': len(pairs),
                'combined_invalid': combined_rejected, 'lidar_invalid': lidar_rejected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duration', type=float, default=120.0, help='Simulated seconds after the first truth sample')
    parser.add_argument('--timeout', type=float, default=600.0, help='Maximum wall-clock seconds')
    parser.add_argument('--report-period', type=float, default=20.0, help='Simulation seconds between progress reports')
    parser.add_argument('--backend', choices=['icp', 'kiss'], default='icp')
    parser.add_argument('--compare-lidar', choices=['true', 'false'], default='false',
                        help='Compare against a separate lidar-only estimator; evaluation only')
    args, ros_args = parser.parse_known_args()
    if any(not math.isfinite(v) or v <= 0 for v in (args.duration, args.timeout, args.report_period)) or args.duration > 300:
        parser.error('duration, timeout and report period must be positive and finite; duration <= 300')

    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry
    from rtabmap_msgs.msg import OdomInfo

    rclpy.init(args=ros_args)
    node = Node('g1_walking_icp_evaluation')
    truth, odom, lidar = [], [], []
    frame_rejections = {'truth': 0, 'odom': 0, 'lidar': 0}
    stats = {'last_lost': None, 'lost_updates': 0, 'transitions': 0}
    lidar_stats = {'last_lost': None, 'lost_updates': 0, 'transitions': 0}

    def on_truth(msg):
        if msg.header.frame_id == 'ground_truth_world':
            truth.append(pose_sample(msg, msg.pose))
        else:
            frame_rejections['truth'] += 1

    def on_odom(msg):
        if msg.header.frame_id == 'odom' and msg.child_frame_id == 'g1_tracking_link':
            # Null odometry is preserved and later rejected/counts as invalid by analyze().
            odom.append(pose_sample(msg, msg.pose.pose))
        else:
            frame_rejections['odom'] += 1

    def observe_info(msg, target):
        lost = bool(msg.lost)
        target['lost_updates'] += int(lost)
        if lost and target['last_lost'] is not True:
            target['transitions'] += 1
        target['last_lost'] = lost

    def on_lidar(msg):
        if msg.header.frame_id == 'odom' and msg.child_frame_id == 'g1_tracking_link':
            lidar.append(pose_sample(msg, msg.pose.pose))
        else:
            frame_rejections['lidar'] += 1

    node.create_subscription(PoseStamped, '/g1/ground_truth/tracking_pose', on_truth, 100)
    node.create_subscription(Odometry, '/g1/fusion/icp_odom', on_odom, 100)
    if args.backend == 'icp':
        node.create_subscription(OdomInfo, '/odom_info_lite', lambda msg: observe_info(msg, stats), 10)
    if args.compare_lidar == 'true':
        node.create_subscription(Odometry, '/g1/evaluation/lidar_icp_odom', on_lidar, 100)
        node.create_subscription(OdomInfo, '/g1/evaluation/lidar_icp/odom_info_lite',
                                 lambda msg: observe_info(msg, lidar_stats), 10)
    started = time.monotonic()
    next_report = args.report_period
    complete = False

    def output():
        report = make_report(truth, odom, complete=complete, duration=args.duration,
                             lost_updates=stats['lost_updates'], loss_transitions=stats['transitions'],
                             frame_rejections=frame_rejections, backend=args.backend)
        if args.compare_lidar == 'true':
            report['lidar_odometry_messages'] = len(lidar)
            report['lidar_info_lost_updates'] = lidar_stats['lost_updates']
            report['lidar_loss_transitions'] = lidar_stats['transitions']
            try:
                report['lidar_icp'] = analyze(truth, lidar, max_truth_gap=0.05)
                report['lidar_icp'].pop('rotation_components_by_fixture_phase_deg', None)
            except ValueError as exc:
                report['lidar_icp'] = {'error': str(exc)}
            report['common_time_geometry_comparison'] = compare_exact_samples(truth, odom, lidar)
        print('G1_WALKING_ICP_EVALUATION ' + json.dumps(report, allow_nan=False), flush=True)

    try:
        while rclpy.ok() and time.monotonic() - started < args.timeout:
            rclpy.spin_once(node, timeout_sec=0.2)
            if truth:
                elapsed = truth[-1][0] - truth[0][0]
                if elapsed >= args.duration:
                    complete = True
                    break
                if elapsed >= next_report:
                    output()
                    next_report = elapsed + args.report_period
    except KeyboardInterrupt:
        pass
    finally:
        output()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
