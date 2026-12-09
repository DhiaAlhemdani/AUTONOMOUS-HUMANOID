"""Collect a mapping calibration or evaluate localization against simulator truth."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

from .slam_evaluation import calibration_from_pair, evaluate_absolute, matches_test_config, validate_calibration, write_new_json
from .trajectory_analysis import _interpolate, _prepare


def sample(msg, pose):
    q, p = pose.orientation, pose.position
    return (msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
            (p.x, p.y, p.z), (q.w, q.x, q.y, q.z))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('mapping', 'localization'), required=True)
    parser.add_argument('--directory', required=True)
    parser.add_argument('--source-map', default='')
    parser.add_argument('--calibration', default='')
    parser.add_argument('--start', choices=('origin', 'offset'), default='origin')
    parser.add_argument('--odometry', choices=('icp', 'fused'), default='icp')
    parser.add_argument('--duration', type=float, default=50.0, help='Absolute simulated time to finish localization')
    parser.add_argument('--timeout', type=float, default=1200.0, help='Wall-clock timeout')
    args = parser.parse_args()
    if not all(math.isfinite(v) and v > 0 for v in (args.duration, args.timeout)):
        parser.error('duration and timeout must be positive and finite')
    directory = Path(args.directory)
    calibration = validate_calibration(args.calibration, args.source_map) if args.mode == 'localization' else None

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
    from rtabmap_msgs.msg import Info
    from std_msgs.msg import String

    rclpy.init(args=[])
    node = Node('g1_slam_evaluation')
    truth, poses, events, config, status = [], [], [], [], []
    frame_errors = {'truth': 0, 'map_pose': 0}

    def on_truth(msg):
        if msg.header.frame_id != 'ground_truth_world':
            frame_errors['truth'] += 1
        else:
            truth.append(sample(msg, msg.pose))

    def on_pose(msg):
        if msg.header.frame_id != 'map':
            frame_errors['map_pose'] += 1
        else:
            poses.append(sample(msg, msg.pose.pose))

    def on_info(msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        events.append((stamp, msg.loop_closure_id, msg.proximity_detection_id))

    def on_config(msg):
        try:
            value = json.loads(msg.data)
            if isinstance(value, dict):
                config[:] = [value]
        except (ValueError, TypeError):
            pass

    def on_status(msg):
        try:
            value = json.loads(msg.data)
            if isinstance(value, dict):
                status[:] = [value]
        except (ValueError, TypeError):
            pass

    node.create_subscription(PoseStamped, '/g1/ground_truth/tracking_pose', on_truth, 500)
    node.create_subscription(PoseWithCovarianceStamped, '/rtabmap/localization_pose', on_pose, 100)
    node.create_subscription(Info, '/rtabmap/info', on_info, 100)
    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(String, '/g1/fusion/test_config', on_config, latched)
    node.create_subscription(String, '/g1/slam/status', on_status, latched)
    start = time.monotonic()
    complete = False
    print(f'SLAM evaluation: collecting {args.mode} data independently (wall timeout {args.timeout:g}s)',
          file=sys.stderr, flush=True)
    try:
        while rclpy.ok() and time.monotonic() - start < args.timeout:
            rclpy.spin_once(node, timeout_sec=0.1)
            if (args.mode == 'mapping' and truth and poses and config
                    and matches_test_config(config[-1], args.start, args.odometry)):
                valid_truth = _prepare(truth)[0]
                times = [s[0] for s in valid_truth]
                for t, p, q in poses:
                    if not 0 < t < 5:
                        continue
                    match = _interpolate(valid_truth, times, t, 0.05)
                    if match is not None:
                        draft = calibration_from_pair(t, (p, q), match, directory / 'map.db')
                        draft['test_config'] = config[-1] if config else None
                        path = directory / 'calibration-draft.json'
                        write_new_json(path, draft)
                        print(f'SLAM calibration draft saved to {path} at sim t={t:.3f}s', flush=True)
                        complete = True
                        break
                if complete:
                    break
            if args.mode == 'mapping' and truth and truth[-1][0] >= 7:
                print('No valid mapping calibration before fixture motion; no draft saved.', file=sys.stderr, flush=True)
                break
            if args.mode == 'localization' and truth and truth[-1][0] >= args.duration:
                complete = True
                break
    except KeyboardInterrupt:
        pass
    finally:
        if args.mode == 'localization':
            result = {'schema': 'g1-slam-evaluation-v1', 'complete_duration': complete,
                      'target_sim_time_s': args.duration, 'wall_elapsed_s': time.monotonic() - start,
                      'source_map': args.source_map, 'source_map_sha256': calibration['source_map_sha256'],
                      'mapping_calibration_stamp_s': calibration['stamp_s'],
                      'mapping_anchor_truth_position_m': calibration.get('mapping_anchor_truth_position_m'),
                      'test_config': config[-1] if config else None, 'slam_status': status[-1] if status else None,
                      'frame_rejections': frame_errors,
                      'received': {'truth': len(truth), 'map_pose': len(poses), 'info': len(events)},
                      'valid_for_analysis': False}
            try:
                result['accuracy'] = evaluate_absolute(truth, poses, events, calibration)
                accuracy = result['accuracy']
                checks = {'duration_completed': complete, 'at_least_two_matches': accuracy['matched_samples'] >= 2,
                          'early_coverage': accuracy['first_matched_stamp_s'] <= 5.0,
                          'late_coverage': accuracy['last_matched_stamp_s'] >= args.duration - 5.0,
                          'no_large_match_gap': accuracy['max_matched_gap_s'] is not None and accuracy['max_matched_gap_s'] <= 5.0,
                          'no_frame_rejections': not any(frame_errors.values()),
                          'test_config_matches': bool(config and matches_test_config(config[-1], args.start, args.odometry)),
                          'slam_status_matches': bool(status and status[-1].get('mode') == args.mode
                              and status[-1].get('odometry_mode') == args.odometry
                              and status[-1].get('database_path') == str(directory / 'map.db'))}
                result['analysis_checks'] = checks
                result['valid_for_analysis'] = all(checks.values())
                result['validity_note'] = 'Coverage/data checks only; not proof of localization success or accuracy.'
            except ValueError as exc:
                result['error'] = str(exc)
            try:
                path = directory / 'localization-evaluation.json'
                write_new_json(path, result)
                print(f'SLAM evaluation saved to {path}: valid_for_analysis={result["valid_for_analysis"]}', flush=True)
            except (OSError, ValueError) as exc:
                print(f'Could not save SLAM evaluation: {exc}', file=sys.stderr, flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    if not complete:
        print('SLAM evaluation did not complete; see logs/report.', file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
