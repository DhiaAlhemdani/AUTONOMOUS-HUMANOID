"""Wall-time simulation diagnostics and optional viewer refresh throttling."""
from contextlib import contextmanager
import math
import time


class ViewerRate:
    def __init__(self, fps):
        fps = float(fps)
        if not math.isfinite(fps) or fps < 0:
            raise ValueError('viewer_max_fps must be finite and nonnegative')
        self.interval = 1.0 / fps if fps else 0.0
        self.last_sync = None

    def due(self, now):
        if self.last_sync is None or now - self.last_sync >= self.interval:
            self.last_sync = now
            return True
        return False


class PerformanceMeter:
    """Low-frequency summary, not a performance guarantee or a SLAM metric."""
    def __init__(self, enabled, initial_sim_time, *, window=10.0, clock=time.perf_counter):
        self.enabled, self.clock, self.window = enabled, clock, window
        self.start_wall = clock()
        self.start_sim = initial_sim_time
        self.reset()

    def reset(self):
        self.ticks = 0
        self.stage_seconds = {}
        self.max_tick = 0.0

    @contextmanager
    def measure(self, label):
        if not self.enabled:
            yield
            return
        start = self.clock()
        try:
            yield
        finally:
            self.stage_seconds[label] = self.stage_seconds.get(label, 0.) + self.clock() - start

    def finish_tick(self, tick_started, sim_time):
        if not self.enabled:
            return None
        now = self.clock()
        self.ticks += 1
        self.max_tick = max(self.max_tick, now - tick_started)
        elapsed = now - self.start_wall
        if elapsed < self.window or elapsed <= 0:
            return None
        report = {'wall_seconds': round(elapsed, 3),
                  'sim_seconds': round(sim_time - self.start_sim, 3),
                  'real_time_factor': round((sim_time - self.start_sim) / elapsed, 3),
                  'ticks': self.ticks,
                  'max_tick_ms': round(self.max_tick * 1000, 3),
                  'stage_ms_per_tick': {k: round(1000 * v / self.ticks, 3)
                                        for k, v in sorted(self.stage_seconds.items())}}
        self.start_wall, self.start_sim = now, sim_time
        self.reset()
        return report


class PhysicsProfiler:
    """Opt-in nested wall timings and CUDA stream intervals, per reporting window.

    CUDA events surround the submitted step. They measure elapsed stream time,
    not active kernel time: GPU idle gaps while Python submits work are included.
    The existing per-step capacity read completes before event time is read.
    """
    def __init__(self, *, wp=None, device=None, metadata=None, clock=time.perf_counter):
        self.clock = clock
        self.wp = wp
        self.metadata = dict(metadata or {})
        self.start_event = self.end_event = None
        if wp is not None:
            self.start_event = wp.Event(device, enable_timing=True)
            self.end_event = wp.Event(device, enable_timing=True)
        self.reset()

    def reset(self):
        self.wall_seconds = {}
        self.counts = {}
        self.cuda_stream_seconds = 0.

    @contextmanager
    def measure(self, label):
        start = self.clock()
        try:
            yield
        finally:
            self.wall_seconds[label] = self.wall_seconds.get(label, 0.) + self.clock() - start
            self.counts[label] = self.counts.get(label, 0) + 1

    def begin_cuda_step(self):
        self.wp.record_event(self.start_event)

    def end_cuda_step(self):
        self.wp.record_event(self.end_event)

    def collect_cuda_step(self):
        # CapacityProbe.reached() uses Warp's synchronous .numpy() before this
        # call, so no additional event synchronization is needed.
        ms = self.wp.get_event_elapsed_time(self.start_event, self.end_event, synchronize=False)
        if not math.isfinite(ms) or ms < 0:
            raise RuntimeError('Invalid CUDA event timing')
        self.cuda_stream_seconds += ms / 1000.
        self.counts['cuda_step_events'] = self.counts.get('cuda_step_events', 0) + 1

    def report_and_reset(self, ticks):
        if ticks < 1:
            raise ValueError('profiling report requires at least one tick')
        report = {
            'wall_ms_per_tick': {k: round(1000. * v / ticks, 3)
                                 for k, v in sorted(self.wall_seconds.items())},
            'counts': dict(sorted(self.counts.items())),
        }
        if self.metadata:
            report['configuration'] = dict(self.metadata)
        if self.wp is not None:
            report['cuda_step_stream_ms_per_tick'] = round(1000. * self.cuda_stream_seconds / ticks, 3)
        self.reset()
        return report
