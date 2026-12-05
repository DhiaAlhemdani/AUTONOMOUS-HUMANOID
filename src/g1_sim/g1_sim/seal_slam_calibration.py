"""Seal the mapping-run calibration only after the mapping process has stopped."""
import argparse
from .slam_evaluation import seal_calibration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('draft', help='Mapping run calibration-draft.json')
    args = parser.parse_args()
    try:
        print(seal_calibration(args.draft))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f'Cannot seal calibration: {exc}\n')
