"""Summarize robot_localization debug callback/enqueue markers after replay exits."""
import argparse
import json
import os
import re
import sys

MODES = ('baseline', 'no_imu', 'no_attitude', 'delayed')
CALLBACK = re.compile(r'^------ RosFilter<T>::(imuCallback|odometryCallback) \(([^)]+)\) ------')
ENQUEUED = re.compile(r'^(Enqueued new measurement for|Did \*not\* enqueue measurement for) ([^\s]+)')
STAMP = re.compile(r'^Last message time for (\S+) is now ([-+0-9.eE]+)')


def summarize_lines(lines):
    callbacks, enqueues, times = {}, {}, {}
    for line in lines:
        match = CALLBACK.match(line)
        if match:
            key = match.group(1) + ':' + match.group(2)
            callbacks[key] = callbacks.get(key, 0) + 1
        match = ENQUEUED.match(line)
        if match:
            key = match.group(2)
            values = enqueues.setdefault(key, {'enqueued': 0, 'not_enqueued': 0})
            values['enqueued' if match.group(1).startswith('Enqueued') else 'not_enqueued'] += 1
        match = STAMP.match(line)
        if match:
            try:
                stamp = float(match.group(2))
            except ValueError:
                continue
            values = times.setdefault(match.group(1), {'count': 0, 'first_s': stamp, 'last_s': stamp})
            values['count'] += 1
            values['last_s'] = stamp
    return {'callback_markers': callbacks, 'enqueue_markers': enqueues, 'last_message_time_markers': times}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    try:
        if os.path.exists(args.output):
            raise FileExistsError(args.output)
        result = {}
        for mode in MODES:
            path = os.path.join(args.directory, mode + '.log')
            with open(path, encoding='utf-8', errors='replace') as stream:
                result[mode] = summarize_lines(stream)
            if not result[mode]['callback_markers']:
                raise ValueError(f'No recognized callback markers in {path}; inspect raw log and ROS version')
        summary = {'filters': result, 'interpretation': 'Counts are parsed robot_localization debug markers, not a DDS acknowledgement or proof every queued measurement was fused. Debug output can affect scheduling. Compare with the replay witness report and inspect raw logs for reasons.'}
        with open(args.output, 'x') as stream:
            json.dump(summary, stream, indent=2, allow_nan=False)
            stream.write('\n')
        print('Debug summary:', args.output)
    except (OSError, ValueError) as exc:
        print(f'Debug summary failed: {exc}', file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == '__main__':
    main()
