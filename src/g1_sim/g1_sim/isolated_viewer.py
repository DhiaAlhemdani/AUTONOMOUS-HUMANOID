"""Experimental isolated passive viewer with a latest-state mailbox."""

import math
import multiprocessing
import threading
import time
import traceback

import mujoco
import numpy as np


_STATE = int(mujoco.mjtState.mjSTATE_INTEGRATION)


def _viewer_process(model, shared, lock, stop, fps):
    try:
        import mujoco.viewer

        data = mujoco.MjData(model)
        size = mujoco.mj_stateSize(model, _STATE)
        mailbox = np.frombuffer(shared, dtype=np.float64)
        state = np.empty(size, dtype=np.float64)
        last_sequence = -1
        interval = 1.0 / fps

        if mujoco.__version__ != "3.3.7":
            raise RuntimeError("Viewer thread handling requires MuJoCo 3.3.7")
        before_threads = set(threading.enumerate())
        viewer = mujoco.viewer.launch_passive(model, data)
        viewer_threads = [
            thread for thread in threading.enumerate()
            if thread not in before_threads
            and getattr(thread, "_target", None) is mujoco.viewer._launch_internal
        ]
        report_start = time.monotonic()
        frames = repeated = 0
        sync_total_ms = sync_max_ms = 0.0
        max_age_ms = 0.0
        next_frame = report_start

        try:
            if len(viewer_threads) != 1:
                raise RuntimeError("Could not uniquely identify viewer render thread")
            while not stop.is_set() and viewer.is_running():
                delay = next_frame - time.monotonic()
                if delay > 0 and stop.wait(delay):
                    break
                if stop.is_set() or not viewer.is_running():
                    break

                frame_start = time.monotonic()
                copied = lock.acquire(False)
                if copied:
                    try:
                        np.copyto(state, mailbox[:size])
                        published_at = float(mailbox[size])
                        sequence = int(mailbox[size + 1])
                    finally:
                        lock.release()

                    if sequence == last_sequence:
                        repeated += 1
                    last_sequence = sequence
                    max_age_ms = max(
                        max_age_ms, max(0.0, (frame_start - published_at) * 1000)
                    )

                    # This data/model belong only to the viewer process.
                    with viewer.lock():
                        mujoco.mj_setState(model, data, state, _STATE)

                before = time.monotonic()
                viewer.sync(state_only=True)
                sync_ms = (time.monotonic() - before) * 1000
                sync_total_ms += sync_ms
                sync_max_ms = max(sync_max_ms, sync_ms)
                frames += 1

                now = time.monotonic()
                if now - report_start >= 10.0:
                    elapsed = now - report_start
                    print(
                        "G1_ISOLATED_VIEWER "
                        f"fps={frames / elapsed:.2f} frames={frames} "
                        f"repeated={repeated} "
                        f"sync_mean_ms={sync_total_ms / frames:.3f} "
                        f"sync_max_ms={sync_max_ms:.3f} "
                        f"max_snapshot_age_ms={max_age_ms:.1f}",
                        flush=True,
                    )
                    report_start = now
                    frames = repeated = 0
                    sync_total_ms = sync_max_ms = max_age_ms = 0.0

                # Never queue catch-up frames.
                next_frame = max(frame_start + interval, time.monotonic())
        finally:
            viewer.close()
            for thread in viewer_threads:
                thread.join(timeout=5.0)
                if thread.is_alive():
                    raise RuntimeError("Viewer render thread did not stop")
    except BaseException:
        traceback.print_exc()
        raise


class IsolatedViewer:
    def __init__(self, model, data, fps):
        fps = float(fps)
        if not math.isfinite(fps) or not 0 < fps <= 240:
            raise ValueError("Isolated viewer requires viewer_max_fps in (0, 240]")

        self._model = model
        self._data = data
        self._size = mujoco.mj_stateSize(model, _STATE)
        self._scratch = np.empty(self._size, dtype=np.float64)
        self._sequence = 0
        self._closed = False

        context = multiprocessing.get_context("spawn")
        self._shared = context.RawArray("d", self._size + 2)
        self._mailbox = np.frombuffer(self._shared, dtype=np.float64)
        self._lock = context.Lock()
        self._stop = context.Event()

        # Publish a valid initial state before starting the child.
        mujoco.mj_getState(model, data, self._scratch, _STATE)
        self._mailbox[:self._size] = self._scratch
        self._mailbox[self._size] = time.monotonic()
        self._mailbox[self._size + 1] = 0

        # MuJoCo's MjModel pickle creates an independent model in the child.
        self._process = context.Process(
            target=_viewer_process,
            args=(model, self._shared, self._lock, self._stop, fps),
            name="g1-isolated-viewer",
        )
        self._process.start()

    def submit(self):
        # Copy only a coherent integration state; never wait for the viewer.
        mujoco.mj_getState(self._model, self._data, self._scratch, _STATE)
        if not self._lock.acquire(False):
            return False
        try:
            np.copyto(self._mailbox[:self._size], self._scratch)
            self._sequence += 1
            self._mailbox[self._size] = time.monotonic()
            self._mailbox[self._size + 1] = self._sequence
        finally:
            self._lock.release()
        return True

    def is_running(self):
        if self._process.is_alive():
            return True
        code = self._process.exitcode
        if code not in (None, 0):
            raise RuntimeError(f"Isolated viewer failed with exit code {code}")
        return False

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        self._process.join(timeout=10.0)
        forced = False
        if self._process.is_alive():
            forced = True
            self._process.terminate()
            self._process.join(timeout=3.0)
        if self._process.is_alive():
            self._process.kill()
            self._process.join(timeout=3.0)
        if self._process.is_alive():
            raise RuntimeError("Isolated viewer process failed to stop")
        if forced:
            raise RuntimeError("Isolated viewer required forced termination")
