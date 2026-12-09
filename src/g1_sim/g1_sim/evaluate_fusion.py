"""Record and compare live fusion and ICP against simulator torso ground truth."""
import argparse
import json
import math
import sys
import time

from .trajectory_analysis import analyze, compare_common, initialization_diagnostic
from .attitude_gate import validate_gate_report
from .startup_readiness import validate_startup_status


def _pose_sample(msg, pose):
    t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
    p, q = pose.position, pose.orientation
    return (t, (p.x, p.y, p.z), (q.w, q.x, q.y, q.z))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ablation', action='store_true', help='Collect parallel sensor and IMU controls')
    parser.add_argument('--require-startup-ready', action='store_true', help='Require successful experiment startup barrier')
    parser.add_argument('--duration', type=float, default=27.0, help='Simulated seconds to record (default: 27)')
    parser.add_argument('--timeout', type=float, default=240.0, help='Maximum wall-clock seconds (default: 240)')
    parser.add_argument('--max-truth-gap', type=float, default=0.05, help='Maximum interpolation bracket in seconds')
    args = parser.parse_args()
    if args.require_startup_ready and not args.ablation:
        parser.error('--require-startup-ready requires --ablation')
    if not all(math.isfinite(v) and v > 0 for v in (args.duration, args.timeout, args.max_truth_gap)):
        parser.error('duration, timeout and max-truth-gap must be finite and positive')

    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
    from std_msgs.msg import String

    rclpy.init(args=[])
    node = Node('g1_fusion_evaluation')
    samples = {'truth': [], 'fused': [], 'icp': []}
    control_topics = {'depth_only': '/g1/ablation/depth_only/odometry',
                      'lidar_only': '/g1/ablation/lidar_only/odometry',
                      'no_imu': '/g1/ablation/no_imu/odometry',
                      'no_imu_attitude': '/g1/ablation/no_imu_attitude/odometry',
                      'delayed_attitude': '/g1/ablation/delayed_attitude/odometry'}
    if args.ablation:
        samples.update({key: [] for key in control_topics})
    frame_errors = {key: 0 for key in samples}
    imu_truth, imu_filtered = [], []
    source, configuration, gate_status, gate_stamps, startup_status = [], [], [], [], []

    def truth_callback(msg):
        if msg.header.frame_id != 'ground_truth_world':
            frame_errors['truth'] += 1
            return
        samples['truth'].append(_pose_sample(msg, msg.pose))

    def odom_callback(msg, key):
        if msg.header.frame_id != 'odom' or msg.child_frame_id != 'g1_tracking_link':
            frame_errors[key] += 1
            return
        samples[key].append(_pose_sample(msg, msg.pose.pose))

    def imu_truth_callback(msg):
        if msg.header.frame_id == 'ground_truth_world':
            t, _, q = _pose_sample(msg, msg.pose)
            imu_truth.append((t, (0.0, 0.0, 0.0), q))

    def filtered_imu_callback(msg):
        if msg.header.frame_id != 'imu_link' or msg.orientation_covariance[0] < 0:
            return
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        q = msg.orientation
        imu_filtered.append((t, (0.0, 0.0, 0.0), (q.w, q.x, q.y, q.z)))

    def config_callback(msg):
        try:
            value = json.loads(msg.data)
            if isinstance(value, dict):
                configuration[:] = [value]
        except (ValueError, TypeError):
            pass

    node.create_subscription(PoseStamped, '/g1/ground_truth/tracking_pose', truth_callback, 100)
    node.create_subscription(PoseStamped, '/g1/ground_truth/imu_pose', imu_truth_callback, 100)
    node.create_subscription(Imu, '/g1/fusion/imu', filtered_imu_callback, 100)
    node.create_subscription(Odometry, '/g1/fusion/odometry', lambda m: odom_callback(m, 'fused'), 100)
    node.create_subscription(Odometry, '/g1/fusion/icp_odom', lambda m: odom_callback(m, 'icp'), 100)
    if args.ablation:
        for key, topic in control_topics.items():
            node.create_subscription(Odometry, topic, lambda m, key=key: odom_callback(m, key), 100)
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(String, '/g1/odometry_source', lambda msg: source.__setitem__(slice(None), [msg.data]), qos)
    node.create_subscription(String, '/g1/fusion/test_config', config_callback, qos)
    if args.ablation:
        def startup_status_callback(msg):
            try:
                value = json.loads(msg.data)
                if isinstance(value, dict):
                    startup_status[:] = [value]
            except (ValueError, TypeError):
                pass
        node.create_subscription(String, '/g1/fusion/startup_status', startup_status_callback, qos)
        def gate_status_callback(msg):
            try:
                value = json.loads(msg.data)
                if isinstance(value, dict):
                    gate_status[:] = [value]
            except (ValueError, TypeError):
                pass
        def gated_imu_callback(msg):
            if msg.header.frame_id == 'imu_link':
                gate_stamps.append(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
        node.create_subscription(String, '/g1/ablation/delayed_attitude/gate_status', gate_status_callback, qos)
        node.create_subscription(Imu, '/g1/ablation/delayed_attitude/imu', gated_imu_callback, 100)
    print(f'Recording up to {args.duration:g} simulation seconds (wall timeout {args.timeout:g} s)...', file=sys.stderr, flush=True)
    start = time.monotonic()
    try:
        completed = False
        while rclpy.ok() and time.monotonic() - start < args.timeout:
            rclpy.spin_once(node, timeout_sec=0.2)
            if source and source[-1] != 'sensor_fusion':
                raise ValueError('Current simulator is not in sensor fusion mode')
            if samples['truth'] and samples['truth'][-1][0] - samples['truth'][0][0] >= args.duration:
                completed = True
                break
        if not source:
            raise ValueError('No odometry-source announcement; start a current fusion run')
        startup_error = validate_startup_status(args.require_startup_ready,
                                                startup_status[-1] if startup_status else None,
                                                configuration[-1] if configuration else None)
        result = {'complete_duration': completed, 'requested_duration_s': args.duration,
                  'wall_elapsed_s': time.monotonic() - start, 'source': source[-1],
                  'test_config': configuration[-1] if configuration else None,
                  'imu_orientation_received_samples': {'truth': len(imu_truth), 'filtered': len(imu_filtered)},
                  'received_samples': {key: len(value) for key, value in samples.items()},
                  'frame_rejections': frame_errors, 'max_truth_interpolation_gap_s': args.max_truth_gap,
                  'startup_readiness': {'required': args.require_startup_ready, 'validation_error': startup_error,
                                        'status': startup_status[-1] if startup_status else None,
                                        'first_received_stamps_s': {key: value[0][0] if value else None
                                                                    for key, value in samples.items()},
                                        'first_filtered_imu_stamp_s': imu_filtered[0][0] if imu_filtered else None,
                                        'first_imu_truth_stamp_s': imu_truth[0][0] if imu_truth else None},
                  'alignment': 'Each estimate independently aligned to truth at its first matched pose; no trajectory fitting.',
                  'limitations': ('Single-run ground-truth diagnostic; not loop-closure or general SLAM validation.' if args.ablation
                                  else 'Ground-truth simulation diagnostic, not sensor ablation or loop-closure validation.')}
        for key in ('fused', 'icp'):
            try:
                result[key] = analyze(samples['truth'], samples[key], max_truth_gap=args.max_truth_gap)
            except ValueError as exc:
                result[key] = {'error': str(exc)}
        result['initialization_diagnostics'] = {}
        init_streams = {'fused': (samples['truth'], samples['fused']),
                        'icp': (samples['truth'], samples['icp']),
                        'filtered_imu_orientation': (imu_truth, imu_filtered)}
        if args.ablation:
            init_streams.update({key: (samples['truth'], samples[key]) for key in ('no_imu', 'no_imu_attitude', 'delayed_attitude')})
        for key, (truth_data, estimate_data) in init_streams.items():
            try:
                result['initialization_diagnostics'][key] = initialization_diagnostic(
                    truth_data, estimate_data, max_truth_gap=args.max_truth_gap)
            except ValueError as exc:
                result['initialization_diagnostics'][key] = {'error': str(exc)}
        if args.ablation:
            gate_info = gate_status[-1] if gate_status else None
            gate_error = validate_gate_report(gate_info, gate_stamps, expected_delay=1.0)
            result['attitude_gate'] = {
                'status': gate_info, 'validation_error': gate_error,
                'observed_forwarded_messages': len(gate_stamps),
                'first_observed_stamp_s': gate_stamps[0] if gate_stamps else None,
                'last_observed_stamp_s': gate_stamps[-1] if gate_stamps else None,
                'method': 'Fixed one-simulation-second gate after first valid IMU stamp; no stillness detection. Gyro and acceleration are not gated.'}
            groups = {'geometry': ('icp', 'depth_only', 'lidar_only'),
                      'imu': ('icp', 'fused', 'no_imu', 'no_imu_attitude'),
                      'imu_delayed': ('icp', 'fused', 'no_imu_attitude', 'delayed_attitude')}
            result['common_time_ablation'] = {}
            for group, keys in groups.items():
                try:
                    result['common_time_ablation'][group] = compare_common(
                        samples['truth'], {key: samples[key] for key in keys}, max_truth_gap=args.max_truth_gap)
                except ValueError as exc:
                    result['common_time_ablation'][group] = {'error': str(exc)}
            if gate_error is None:
                post_open = gate_info['first_forwarded_stamp_s']
                post_keys = groups['imu_delayed']
                try:
                    result['common_time_ablation']['imu_delayed_post_gate'] = compare_common(
                        samples['truth'], {key: [sample for sample in samples[key] if sample[0] >= post_open]
                                           for key in post_keys}, max_truth_gap=args.max_truth_gap)
                except ValueError as exc:
                    result['common_time_ablation']['imu_delayed_post_gate'] = {'error': str(exc)}
            else:
                result['common_time_ablation']['imu_delayed_post_gate'] = {'error': gate_error}
            # Keep individual loss/coverage visible, even if a common comparison fails.
            result['ablation_individual'] = {}
            for key in control_topics:
                try:
                    result['ablation_individual'][key] = analyze(samples['truth'], samples[key], max_truth_gap=args.max_truth_gap)
                except ValueError as exc:
                    result['ablation_individual'][key] = {'error': str(exc)}
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)
        if (not completed or any('error' in result[k] for k in ('fused', 'icp')) or
                startup_error is not None or
                (args.ablation and (any('error' in item for item in result['common_time_ablation'].values()) or
                 gate_error is not None))):
            raise SystemExit(1)
    except (ValueError, RuntimeError) as exc:
        print(f'Fusion evaluation failed: {exc}', file=sys.stderr)
        raise SystemExit(1) from exc
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
