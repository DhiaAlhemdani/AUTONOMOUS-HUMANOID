"""Replay one saved scan stream through independent offline KISS pipelines."""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

from .kiss_recording import export_binary, open_recording
from .trajectory_analysis import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', help='Cleanly closed KISS recording')
    parser.add_argument('--output', required=True, help='New output directory')
    parser.add_argument('--runner', default='/usr/local/bin/g1_kiss_replay')
    args = parser.parse_args()
    if sys.byteorder != 'little':
        parser.error('Replay runner requires a little-endian host')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    print(f'Opening recording {args.recording}', flush=True)
    db, meta = open_recording(args.recording)
    configs = [('baseline', 0.1, 2.0), ('voxel_005', 0.05, 2.0),
               ('voxel_020', 0.2, 2.0), ('threshold_100', 0.1, 1.0)]
    try:
        with tempfile.TemporaryDirectory(prefix='g1-kiss-replay-') as tmp:
            scans_file = Path(tmp) / 'scans.bin'
            print('Verifying and exporting recorded scans and truth...', flush=True)
            truth, stamps = export_binary(db, meta, scans_file)
            print(f'Verified {len(stamps)} scans and {len(truth)} evaluation truth poses; starting sequential replay.', flush=True)
            report = {'recording': str(Path(args.recording).resolve()), 'recording_metadata': meta,
                      'note': 'Same recorded scan sequence per configuration; single-thread KISS; no ROS/TF. Truth is evaluation-only. DDS loss before recording is not detectable.',
                      'configs': {}}
            for name, voxel, threshold in configs:
                poses_path = output / (name + '.csv')
                print(f'Starting {name}: voxel={voxel} m, initial threshold={threshold} m, {len(stamps)} scans', flush=True)
                subprocess.run([args.runner, str(scans_file), str(poses_path), str(voxel), str(threshold)], check=True)
                estimates, actual = [], []
                with poses_path.open(newline='') as f:
                    for row in csv.DictReader(f):
                        stamp = int(row['stamp_ns'])
                        p = tuple(float(row[k]) for k in ('x', 'y', 'z'))
                        q = tuple(float(row[k]) for k in ('qw', 'qx', 'qy', 'qz'))
                        if not all(math.isfinite(x) for x in (*p, *q)):
                            raise ValueError('Replay returned non-finite pose')
                        actual.append(stamp)
                        estimates.append((stamp * 1e-9, p, q))
                if actual != stamps:
                    raise ValueError(f'{name}: replay did not process exactly the recorded scans')
                result = analyze(truth, estimates)
                report['configs'][name] = {'voxel_size_m': voxel, 'initial_threshold_m': threshold,
                    'max_range_m': 10.0, 'min_range_m': 0.1, 'max_points_per_voxel': 20,
                    'min_motion_threshold_m': 0.1, 'max_iterations': 500, 'convergence_criterion': 0.0001,
                    'max_threads': 1, 'deskew': False, 'processed_scans': len(actual), 'evaluation': result}
                print(f'{name}: {len(actual)} scans, translation RMSE {result["translation_error_m"]["rmse"]:.3f} m, final rotation error {result["rotation_error_deg"]["final"]:.2f} deg', flush=True)
            with (output / 'report.json').open('x') as f:
                json.dump(report, f, indent=2, allow_nan=False)
                f.write('\n')
    finally:
        db.close()


if __name__ == '__main__':
    main()
