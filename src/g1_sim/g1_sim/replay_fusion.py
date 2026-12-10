"""Replay one captured IMU/ICP sequence to isolated parallel EKFs."""
import argparse
import itertools
import json
import math
import os
import sqlite3
import sys
import time

from .attitude_gate import AttitudeGate
from .fusion_recording import load_recording
from .replay_support import StreamAudit, input_readiness
from .trajectory_analysis import analyze, compare_common
from .evaluate_fusion import _pose_sample

MODES = ('baseline', 'no_imu', 'no_attitude', 'delayed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--speed', type=float, default=0.25)
    parser.add_argument('--startup-timeout', type=float, default=120.0)
    args = parser.parse_args()
    if not math.isfinite(args.speed) or not 0 < args.speed <= 0.5:
        parser.error('speed must be in (0, 0.5]')
    if not math.isfinite(args.startup_timeout) or args.startup_timeout <= 1:
        parser.error('startup timeout must be greater than one second')
    if os.path.exists(args.output) or not os.path.isdir(os.path.dirname(os.path.abspath(args.output))):
        parser.error('Output must be a new file in an existing directory')
    try:
        metadata, events = load_recording(args.input)
    except (OSError, ValueError, TypeError, KeyError, sqlite3.Error) as exc:
        parser.error(f'Invalid recording: {exc}')

    import rclpy
    from rclpy.node import Node
    from rclpy.serialization import deserialize_message
    from rclpy.qos import qos_check_compatible, QoSCompatibility
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import Imu
    from tf2_msgs.msg import TFMessage

    def _content_digest(msg):
        """Canonical field-value digest of a message.

        Raw CDR bytes vary (rmw leaves struct padding uninitialized) and
        message reprs vary with object identities and container types, so
        transport audits hash JSON-normalised field values instead.
        """
        from rosidl_runtime_py import message_to_ordereddict

        def jsonify(value):
            if isinstance(value, dict):
                return {key: jsonify(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [jsonify(item) for item in value]
            if hasattr(value, 'tolist'):
                return jsonify(value.tolist())
            if isinstance(value, (str, int, float, bool)) or value is None:
                return value
            return str(value)

        return json.dumps(jsonify(message_to_ordereddict(msg)),
                          sort_keys=True, separators=(',', ':')).encode('utf-8')

    rclpy.init(args=[])
    node = Node('g1_fusion_replay')
    clock_pub = node.create_publisher(Clock, '/clock', 100)
    tf_pub = node.create_publisher(TFMessage, '/tf', 1000)
    types = {'imu': Imu, 'icp': Odometry, 'tf': TFMessage, 'truth': PoseStamped}
    streams = {name: [] for name in MODES}
    errors = []
    sent, observed, pubs = {}, {}, {}
    for mode in MODES:
        kinds = ['icp'] + ([] if mode == 'no_imu' else ['imu']) + (['attitude'] if mode == 'delayed' else [])
        for kind in kinds:
            topic = f'/g1/replay/{mode}/{kind}'
            msgtype = Odometry if kind == 'icp' else Imu
            pubs[topic] = node.create_publisher(msgtype, topic, 1000)
            sent[topic], observed[topic] = StreamAudit(), StreamAudit()
            def witness(msg, topic=topic):
                t = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
                observed[topic].add(t, _content_digest(msg))
            node.create_subscription(msgtype, topic, witness, 1000)
        def odom(msg, mode=mode):
            if msg.header.frame_id != 'odom' or msg.child_frame_id != 'g1_tracking_link':
                errors.append(f'Invalid {mode} odometry frame')
            else:
                streams[mode].append(_pose_sample(msg, msg.pose.pose))
        node.create_subscription(Odometry, f'/g1/replay/{mode}/odometry', odom, 1000)
    truth, icp = [], []
    for kind, _, raw in events:
        if kind == 'truth':
            msg = deserialize_message(raw, PoseStamped)
            if msg.header.frame_id != 'ground_truth_world':
                raise ValueError('Invalid stored truth frame')
            truth.append(_pose_sample(msg, msg.pose))
        elif kind == 'icp':
            msg = deserialize_message(raw, Odometry)
            if msg.header.frame_id != 'odom' or msg.child_frame_id != 'g1_tracking_link':
                raise ValueError('Invalid stored ICP frame')
            icp.append(_pose_sample(msg, msg.pose.pose))

    def advance_clock(ns):
        msg = Clock()
        msg.clock.sec, msg.clock.nanosec = divmod(ns, 1_000_000_000)
        clock_pub.publish(msg)

    def spin_for(seconds):
        deadline = time.monotonic() + seconds
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=min(.01, max(0.0, deadline - time.monotonic())))

    def ready():
        def lookup(topic):
            return node.get_publishers_info_by_topic(topic), node.get_subscriptions_info_by_topic(topic)

        def compatible(pub, sub):
            result, reason = qos_check_compatible(pub.qos_profile, sub.qos_profile)
            return result != QoSCompatibility.ERROR, reason

        missing = input_readiness(pubs, lookup, compatible)
        for mode in MODES:
            topic = f'/g1/replay/{mode}/odometry'
            if not any(x.node_name == 'g1_replay_' + mode and x.node_namespace == '/'
                       for x in node.get_publishers_info_by_topic(topic)):
                missing.append(topic + ':publisher')
        if tf_pub.get_subscription_count() < len(MODES):
            missing.append('/tf:four transform listeners')
        return missing

    def send(topic, msg):
        ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
        sent[topic].add(ns, _content_digest(msg))
        pubs[topic].publish(msg)

    gate = AttitudeGate(1.0)
    started = time.monotonic()
    try:
        ready_since = None
        missing = []
        last_wait_log = started
        while rclpy.ok() and time.monotonic() - started < args.startup_timeout:
            advance_clock(1)
            spin_for(.25)
            allowed_tf = {'g1_fusion_replay', *('g1_replay_' + mode for mode in MODES)}
            external_tf = [x.node_name for x in node.get_publishers_info_by_topic('/tf')
                           if x.node_namespace != '/' or x.node_name not in allowed_tf]
            if node.count_publishers('/clock') > 1 or external_tf:
                raise ValueError('Replay requires an isolated ROS domain: another clock or TF publisher exists')
            missing = ready()
            if missing:
                ready_since = None
                if time.monotonic() - last_wait_log >= 15:
                    print('Replay waiting for endpoints: ' + '; '.join(missing), file=sys.stderr, flush=True)
                    last_wait_log = time.monotonic()
            elif ready_since is None:
                ready_since = time.monotonic()
            elif time.monotonic() - ready_since >= 1.0:
                break
        else:
            raise ValueError('Replay startup timed out: ' + ', '.join(missing))
        playback_start = time.monotonic()
        first_stamp = events[0][1]
        max_lateness = 0.0
        next_isolation_check = first_stamp
        for stamp, grouped in itertools.groupby(events, key=lambda item: item[1]):
            deadline = playback_start + (stamp - first_stamp) / (1e9 * args.speed)
            spin_for(max(0.0, deadline - time.monotonic()))
            if not rclpy.ok():
                raise ValueError('ROS stopped during playback')
            max_lateness = max(max_lateness, time.monotonic() - deadline)
            if stamp >= next_isolation_check:
                external = [x.node_name for x in node.get_publishers_info_by_topic('/tf')
                            if x.node_namespace != '/' or x.node_name not in allowed_tf]
                if node.count_publishers('/clock') > 1 or external:
                    raise ValueError('A conflicting clock or TF publisher appeared during replay')
                next_isolation_check = stamp + 1_000_000_000
            advance_clock(stamp)
            group = list(grouped)
            # Give transform listeners a head start; this is not an acknowledgment.
            for kind, _, raw in group:
                if kind == 'tf':
                    tf_pub.publish(deserialize_message(raw, TFMessage))
            if any(kind == 'tf' for kind, _, _ in group):
                spin_for(.005)
            for kind, _, raw in group:
                if kind == 'icp':
                    msg = deserialize_message(raw, Odometry)
                    for mode in MODES:
                        send(f'/g1/replay/{mode}/icp', msg)
                elif kind == 'imu':
                    msg = deserialize_message(raw, Imu)
                    for mode in ('baseline', 'no_attitude', 'delayed'):
                        send(f'/g1/replay/{mode}/imu', msg)
                    q = msg.orientation
                    norm = math.sqrt(q.w*q.w + q.x*q.x + q.y*q.y + q.z*q.z)
                    valid = (msg.header.frame_id == 'imu_link' and math.isfinite(norm) and abs(norm - 1.0) <= .01
                             and all(math.isfinite(x) for x in msg.orientation_covariance) and msg.orientation_covariance[0] >= 0)
                    if gate.accept(stamp, valid=valid):
                        send('/g1/replay/delayed/attitude', msg)
        spin_for(2.0)
        audits = {topic: {'sent': sent[topic].status(), 'witness': observed[topic].status(),
                          'matches': sent[topic].status() == observed[topic].status()}
                  for topic in pubs}
        if errors:
            raise ValueError(errors[0])
        cross_route = {
            'icp_identical': len({sent[f'/g1/replay/{mode}/icp'].status()['sha256'] for mode in MODES}) == 1,
            'imu_identical': len({sent[f'/g1/replay/{mode}/imu'].status()['sha256']
                                  for mode in ('baseline', 'no_attitude', 'delayed')}) == 1}
        if gate.failed or gate.open_ns is None:
            raise ValueError('Replay attitude gate did not open or failed closed')
        common = compare_common(truth, {'icp': icp, **streams})
        post = compare_common(truth, {name: [s for s in samples if s[0] >= gate.open_ns * 1e-9]
                                      for name, samples in {'icp': icp, **streams}.items()})
        status = {'recording': metadata, 'speed': args.speed, 'gate': gate.status(),
                  'transport_witness': audits, 'cross_route': cross_route,
                  'max_wall_schedule_lateness_s': max_lateness, 'output_samples': {name: len(v) for name, v in streams.items()},
                  'individual': {name: analyze(truth, stream) for name, stream in streams.items()},
                  'common_time': common, 'post_gate_common_time': post,
                  'limitations': 'Sent and witness counts/hashes audit independent subscribers, not EKF callback delivery or accepted updates. Playback is header-stamp ordered, not live arrival order. Output differences can reflect executor, TF or callback timing. Ground truth is evaluation only.'}
        status['valid'] = bool(not gate.failed and gate.open_ns is not None and all(v['matches'] for v in audits.values()) and all(cross_route.values()))
        # Exclusive open prevents accidental overwrite of a prior result.
        with open(args.output, 'x') as out:
            json.dump(status, out, indent=2, allow_nan=False)
            out.write('\n')
        print(f'Replay report: {args.output}; valid transport witnesses: {status["valid"]}', flush=True)
        if not status['valid']:
            raise ValueError('Replay witness mismatch or gate failure; inspect report')
    except (ValueError, RuntimeError, OSError) as exc:
        print(f'Fusion replay failed: {exc}', file=sys.stderr, flush=True)
        raise SystemExit(1) from exc
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
