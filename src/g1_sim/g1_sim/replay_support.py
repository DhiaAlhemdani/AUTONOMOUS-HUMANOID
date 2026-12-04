"""Helpers for auditing replay transport, not EKF internal update acceptance."""
import hashlib


class StreamAudit:
    def __init__(self):
        self.hash = hashlib.sha256()
        self.count = 0
        self.first = self.last = None
        self.out_of_order = 0

    def add(self, stamp_ns, data):
        if self.last is not None and stamp_ns <= self.last:
            self.out_of_order += 1
        self.first = stamp_ns if self.first is None else self.first
        self.last = stamp_ns
        self.count += 1
        self.hash.update(stamp_ns.to_bytes(8, 'big', signed=True))
        self.hash.update(len(data).to_bytes(8, 'big'))
        self.hash.update(data)

    def status(self):
        return {'count': self.count, 'first_stamp_ns': self.first, 'last_stamp_ns': self.last,
                'out_of_order': self.out_of_order, 'sha256': self.hash.hexdigest()}


def input_readiness(publishers, endpoint_lookup, compatible):
    """Check replay's named matched routes using middleware-discovered QoS.

    The publisher's configured QoS can contain unresolved system defaults, while
    graph endpoint QoS contains resolved values. Comparing one to the other can
    incorrectly report an incompatibility. Always compare like with like.
    """
    missing = []
    for topic, publisher in publishers.items():
        mode = topic.split('/')[3]
        offered, subscribers = endpoint_lookup(topic)
        offered = [p for p in offered if p.node_name == 'g1_fusion_replay' and p.node_namespace == '/']
        if not offered:
            missing.append(f'{topic}:publisher g1_fusion_replay not discovered')
        for name in ('g1_replay_' + mode, 'g1_fusion_replay'):
            matching = [s for s in subscribers if s.node_name == name and s.node_namespace == '/']
            if not matching:
                seen = ','.join(f'{s.node_namespace}{s.node_name}' for s in subscribers) or 'none'
                missing.append(f'{topic}:subscriber {name} not discovered (seen: {seen})')
            elif offered:
                results = [compatible(pub, sub) for pub in offered for sub in matching]
                if not any(ok for ok, _ in results):
                    reasons = '; '.join(sorted({reason or 'unspecified' for _, reason in results}))
                    missing.append(f'{topic}:subscriber {name} incompatible QoS ({reasons})')
        if publisher.get_subscription_count() < 2:
            missing.append(f'{topic}:only {publisher.get_subscription_count()} matched subscribers; need EKF and witness')
    return missing
