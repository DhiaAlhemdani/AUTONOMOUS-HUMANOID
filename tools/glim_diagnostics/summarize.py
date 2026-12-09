#!/usr/bin/env python3
"""Summarize pinned GLIM v1.2.0 trace logs; no ROS or third-party packages."""
import argparse
import json
import re
import sys


class Summary:
    def __init__(self):
        self.trace_preprocessed = 0
        self.input_points_last = None
        self.preprocessed_points_last = None
        self.preprocessed_points_min = None
        self.preprocessed_points_max = None
        self.submap_frames = 0
        self.keyframe_events = 0
        self.keyframes_last = None
        self.keyframes_max = None
        self.submap_creation_attempts = 0
        self.submap_merged_events = 0
        self.global_insert_events = 0
        self.global_last_points = None
        self.map_publish_attempts = 0
        self.gpu_module_loaded = False
        self.cuda_probe_ok = False
        self.warn_or_error = []

    def consume(self, line):
        # Restrict source patterns so other nodes' messages do not count.
        if 'G1_GLIM_CUDA_PROBE' in line and 'kernel=ok' in line:
            self.cuda_probe_ok = True
        if 'load libodometry_estimation_gpu.so' in line:
            self.gpu_module_loaded = True
        if '[glim_rosnode' not in line:
            return
        m = re.search(r'\[glim\].*?preprocessed: (\d+) -> (\d+) points', line)
        if m:
            raw, count = map(int, m.groups())
            self.trace_preprocessed += 1
            self.input_points_last, self.preprocessed_points_last = raw, count
            self.preprocessed_points_min = count if self.preprocessed_points_min is None else min(self.preprocessed_points_min, count)
            self.preprocessed_points_max = count if self.preprocessed_points_max is None else max(self.preprocessed_points_max, count)
        if '[submap]' in line:
            if 'insert_frame frame_id=' in line:
                self.submap_frames += 1
            if 'insert frame as keyframe' in line:
                self.keyframe_events += 1
            m = re.search(r'\|keyframes\|=(\d+)', line)
            if m:
                count = int(m.group(1))
                self.keyframes_last = count
                self.keyframes_max = count if self.keyframes_max is None else max(self.keyframes_max, count)
            if 'create_submap' in line:
                self.submap_creation_attempts += 1
            if '|merged_submap|=' in line:
                self.submap_merged_events += 1
        if '[global]' in line:
            m = re.search(r'insert_submap id=\d+ \|frame\|=(\d+)', line)
            if m:
                self.global_insert_events += 1
                self.global_last_points = int(m.group(1))
        if '[rviz]' in line and 'Publishing global map is computationally demanding' in line:
            self.map_publish_attempts += 1
        if re.search(r'\[(warn(?:ing)?|error|critical)\]', line, re.IGNORECASE):
            # Fixed-size tail: diagnostics must not accumulate unbounded logs.
            self.warn_or_error.append(line.rstrip()[-1000:])
            del self.warn_or_error[:-12]

    def result(self):
        result = dict(vars(self))
        result['trace_observed'] = bool(self.trace_preprocessed or self.submap_frames or self.keyframes_last is not None)
        result['interpretation'] = (
            'Trace not observed: rerun briefly with GLIM debug enabled; absence is not proof of a stalled pipeline.'
            if not result['trace_observed'] else
            'No submap input frames observed; check odometry lag, processing and capture duration.'
            if not self.submap_frames else
            'Submap inputs observed, but no submap creation was logged in the captured interval.'
            if not self.submap_creation_attempts else
            'Submap creation started, but no global insertion was logged in the captured interval.'
            if not self.global_insert_events else
            'Global insertion observed; verify map subscriber, publication attempts, QoS and RViz.'
        )
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', nargs='?', default='-', help='Docker logs file; - reads stdin')
    args = parser.parse_args()
    summary = Summary()
    if args.log == '-':
        for line in sys.stdin:
            summary.consume(line)
    else:
        with open(args.log, encoding='utf-8', errors='replace') as file:
            for line in file:
                summary.consume(line)
    print(json.dumps(summary.result(), indent=2))


if __name__ == '__main__':
    main()
