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
