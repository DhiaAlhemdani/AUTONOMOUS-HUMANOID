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
