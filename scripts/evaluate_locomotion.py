#!/usr/bin/env python3
"""Run a deterministic, untethered simulation-only locomotion qualification."""
import argparse
import json
import os
from pathlib import Path
import sys

import mujoco
import numpy as np

from g1_sim.simulation import G1Simulation

# Includes moving turn: this policy has weak in-place yaw response.
PHASES = [('stand', 3., (0., 0., 0.)), ('forward', 5., (.4, 0., 0.)),
          ('turn', 5., (.3, 0., .2)), ('stop', 5., (0., 0., 0.))]


def pose(sim):
    q = sim.data.qpos[sim._base_qpos_index:sim._base_qpos_index + 7]
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, q[3:7])
    rotation = matrix.reshape(3, 3)
    return np.array([q[0], q[1], q[2], np.arctan2(rotation[1, 0], rotation[0, 0]), rotation[2, 2]])


def evaluate(sim):
    if sim.locomotion is None or sim.motion_mode != 'physics':
        raise ValueError('Evaluation requires untethered locomotion physics')
    samples_per_second = round(1. / (sim.locomotion.period_steps * sim.model.opt.timestep))
    results = []
    failure = None
    for name, seconds, command in PHASES:
        sim.set_velocity_command(*command)
        trace = [pose(sim)]
        for _ in range(round(seconds * samples_per_second)):
            sim.step(sim.locomotion.period_steps)
            trace.append(pose(sim))
            if not np.isfinite(trace[-1]).all() or trace[-1][2] < .35 or trace[-1][4] < .5:
                failure = f'Fall or non-finite pose in {name}'
                break
        trace = np.asarray(trace)
        yaw = np.unwrap(trace[:, 3])
        results.append({
            'phase': name, 'command_vx_vy_yaw': list(command),
            'sim_duration_s': (len(trace) - 1) / samples_per_second,
            'start_xy_m': trace[0, :2].tolist(), 'end_xy_m': trace[-1, :2].tolist(),
            'forward_world_x_m': float(trace[-1, 0] - trace[0, 0]),
            'heading_change_rad': float(yaw[-1] - yaw[0]),
            'minimum_base_height_m': float(trace[:, 2].min()),
            'minimum_upright_cosine': float(trace[:, 4].min()),
            'last_second_displacement_m': float(np.linalg.norm(trace[-1, :2] - trace[max(0, len(trace) - 1 - samples_per_second), :2])),
            'last_second_path_length_m': float(np.linalg.norm(np.diff(trace[-(samples_per_second + 1):, :2], axis=0), axis=1).sum()),
            'last_second_heading_change_rad': float(yaw[-1] - yaw[max(0, len(yaw) - 1 - samples_per_second)]),
        })
        if failure:
            break
    complete = len(results) == len(PHASES) and failure is None
    by_name = {phase['phase']: phase for phase in results}
    checks = {
        'completed_without_fall': complete,
        'upright_and_above_0_55m': complete and all(p['minimum_base_height_m'] > .55 and p['minimum_upright_cosine'] > .7 for p in results),
        'stand_path_under_0_10m_last_second': complete and by_name['stand']['last_second_path_length_m'] < .10,
        'forward_at_least_0_6m_world_x': complete and by_name['forward']['forward_world_x_m'] > .6,
        'moving_turn_at_least_0_3rad': complete and by_name['turn']['heading_change_rad'] > .3,
        'stop_path_under_0_10m_last_second': complete and by_name['stop']['last_second_path_length_m'] < .10,
        'stop_heading_change_under_0_05rad_last_second': complete and abs(by_name['stop']['last_second_heading_change_rad']) < .05,
    }
    return {'schema': 'g1_locomotion_evaluation_v1', 'physics_backend': sim.physics_backend,
            'device': sim.warp_physics.device_name if sim.warp_physics is not None else 'cpu',
            'cuda_graph': sim.warp_physics is not None and sim.warp_physics.cuda_graph is not None,
            'policy': 'unitree_velocity_v0', 'trajectory_source': 'simulation ground truth, evaluation only',
            'failure': failure, 'checks': checks, 'passed': all(checks.values()), 'phases': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=os.environ.get('G1_MODEL_PATH', '/opt/humanoid/models/unitree_g1/scene.xml'))
    parser.add_argument('--backend', choices=['warp_cuda', 'cpu'], default=os.environ.get('G1_PHYSICS_BACKEND', 'warp_cuda'))
    parser.add_argument('--cuda-graph', action='store_true', help='Experimental CUDA graph step replay')
    parser.add_argument('--output', help='Optional new JSON file; existing files are never overwritten')
    args = parser.parse_args()
    path = Path(args.output) if args.output else None
    if path is not None and os.path.lexists(path):
        parser.error(f'Output already exists: {path}. Choose a new path; no simulation was run.')
    if args.cuda_graph and args.backend != 'warp_cuda':
        parser.error('--cuda-graph requires --backend warp_cuda')
    sim = G1Simulation(args.model, physics_backend=args.backend, locomotion=True, cuda_graph=args.cuda_graph)
    report = evaluate(sim)
    text = json.dumps(report, indent=2, allow_nan=False)
    # Always expose the completed evaluation, including if saving fails.
    print(text, flush=True)
    if path is not None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            # The preflight check cannot prevent a race; exclusive creation can.
            with path.open('x', encoding='utf-8') as f:
                f.write(text + '\n')
        except OSError as exc:
            print(f'Could not save report to {path}: {exc}. The report was printed above.', file=sys.stderr)
            return 2
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
