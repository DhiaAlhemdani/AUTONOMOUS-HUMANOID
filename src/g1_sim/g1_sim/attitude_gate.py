"""Fail-closed, timestamp-based startup gate for an IMU attitude experiment."""
import math


class AttitudeGate:
    def __init__(self, delay_seconds=1.0):
        if not math.isfinite(delay_seconds) or delay_seconds < 0:
            raise ValueError('Delay must be finite and nonnegative')
        self.delay_ns = round(delay_seconds * 1_000_000_000)
        self.first_ns = None
        self.last_ns = None
        self.open_ns = None
        self.failed = False
        self.reason = None
        self.received = 0
        self.rejected = 0
        self.published = 0

    def accept(self, timestamp_ns, *, valid=True):
        """Return True only for valid, monotonic messages after the startup delay.

        A backwards clock jump permanently closes this experiment until restart;
        duplicates and invalid samples are ignored without changing the epoch.
        """
        self.received += 1
        if (self.failed or not valid or isinstance(timestamp_ns, bool) or
                not isinstance(timestamp_ns, int) or timestamp_ns < 0):
            self.rejected += 1
            return False
        if self.last_ns is not None and timestamp_ns < self.last_ns:
            self.failed = True
            self.reason = 'backward_timestamp'
            self.rejected += 1
            return False
        if self.last_ns is not None and timestamp_ns == self.last_ns:
            self.rejected += 1
            return False
        self.last_ns = timestamp_ns
        if self.first_ns is None:
            self.first_ns = timestamp_ns
        if timestamp_ns - self.first_ns < self.delay_ns:
            return False
        if self.open_ns is None:
            self.open_ns = timestamp_ns
        self.published += 1
        return True

    def status(self):
        return {'delay_s': self.delay_ns / 1e9, 'first_stamp_s': None if self.first_ns is None else self.first_ns / 1e9,
                'first_forwarded_stamp_s': None if self.open_ns is None else self.open_ns / 1e9,
                'last_valid_stamp_s': None if self.last_ns is None else self.last_ns / 1e9,
                'received': self.received, 'rejected': self.rejected, 'published': self.published,
                'failed': self.failed, 'reason': self.reason}


def validate_gate_report(status, observed_stamps, *, expected_delay=None):
    """Validate observable opening and fail-closed status without inferring EKF use."""
    if not isinstance(status, dict):
        return 'No gate status received'
    if status.get('failed'):
        return 'Gate failed closed: ' + str(status.get('reason'))
    first, opened, delay = status.get('first_stamp_s'), status.get('first_forwarded_stamp_s'), status.get('delay_s')
    if any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v)
           for v in (first, opened, delay)):
        return 'Gate has not reported a valid opening'
    if expected_delay is not None and abs(delay - expected_delay) > 1e-9:
        return 'Gate delay differs from configured experiment'
    if delay < 0 or opened + 1e-8 < first + delay:
        return 'Gate opened before the configured delay'
    if not observed_stamps:
        return 'No gated IMU messages observed'
    if any(not math.isfinite(t) or t + 1e-8 < opened for t in observed_stamps):
        return 'Observed gated message precedes reported gate opening'
    return None
