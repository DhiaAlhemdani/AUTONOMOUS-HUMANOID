#!/usr/bin/env python3
"""Offline, frozen-posture raycast comparison for the optional GLIM fixture.

This is a geometry proxy, NOT GLIM replay or a walking/sensor-dynamics test.
Pose truth is used only in this offline diagnostic and never published to SLAM.
Requires MuJoCo, NumPy and SciPy on the machine running the script.
"""
import argparse
import json
import math

import mujoco
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from g1_sim.lidar import MultiLidar
from g1_sim.scene import FEATURE_RICH_BOXES
from g1_sim.simulation import G1Simulation


def load_route(path, start, end, interval):
    """Choose captured truth samples nearest to equally spaced sim timestamps."""
    if not (math.isfinite(start) and math.isfinite(end) and math.isfinite(interval)
            and start >= 0 and end >= start and interval > 0 and (end - start) / interval <= 300):
        raise ValueError('invalid interval or more than 301 requested samples')
    rows = []
    with open(path, encoding='utf-8') as source:
        for line in source:
            record = json.loads(line)
            if record.get('kind') != 'sample' or record.get('stream') != 'local_odom_imu':
                continue
            stamp = record['truth_stamp_ns'] / 1e9
            p = np.asarray(record['truth_position_m'], dtype=float)
            q = np.asarray(record['truth_quaternion_xyzw'], dtype=float)
            if (p.shape != (3,) or q.shape != (4,) or not np.isfinite(p).all()
                    or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12):
                raise ValueError('invalid recorded truth pose')
            rows.append((stamp, p, q))
    if not rows or any(a[0] >= b[0] for a, b in zip(rows, rows[1:])):
        raise ValueError('truth samples are missing or timestamps are not increasing')
    times = np.array([r[0] for r in rows])
    chosen = []
    for target in np.arange(start, end + interval * 1e-6, interval):
        idx = int(np.argmin(abs(times - target)))
        if abs(times[idx] - target) > 0.11:
            raise ValueError(f'no truth sample within 0.11 s of {target:.3f}')
        if not chosen or idx != chosen[-1]:
            chosen.append(idx)
    return [rows[i] for i in chosen]


def create_sim(model_path, rich):
    sim = G1Simulation(model_path, with_sensors=True, with_lidar=True,
                       slam_landmarks=True, feature_rich_fixture=rich)
    model, data = sim.model, sim.data
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'pelvis')
    imu = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'imu_in_torso')
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'floating_base_joint')
    base_R = data.xmat[base].reshape(3, 3)
    base_to_imu_R = base_R.T @ data.site_xmat[imu].reshape(3, 3)
    base_to_imu_p = base_R.T @ (data.site_xpos[imu] - data.xpos[base])
    return sim, MultiLidar(sim), int(model.jnt_qposadr[joint]), base_to_imu_R, base_to_imu_p


def place_imu(sim, qpos_index, base_to_imu_R, base_to_imu_p, pos, quat):
    world_imu_R = Rotation.from_quat(quat).as_matrix()
    world_base_R = world_imu_R @ base_to_imu_R.T
    world_base_p = pos - world_base_R @ base_to_imu_p
    q = Rotation.from_matrix(world_base_R).as_quat()  # xyzw -> MuJoCo wxyz
    sim.data.qpos[qpos_index:qpos_index + 7] = [*world_base_p, q[3], q[0], q[1], q[2]]
    sim.data.qvel[:] = 0
    mujoco.mj_forward(sim.model, sim.data)


def normal_proxy(points, neighbors=20, radius=0.5):
    """Trace-normalized planarity-weighted PCA normal matrix, not GLIM Hessian."""
    if len(points) < neighbors:
        return None
    distances, idx = cKDTree(points).query(points, k=neighbors)
    neighborhoods = points[idx]
    diff = neighborhoods - neighborhoods.mean(axis=1, keepdims=True)
    covariance = np.einsum('nki,nkj->nij', diff, diff) / neighbors
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    weights = (eigenvalues[:, 1] - eigenvalues[:, 0]) / np.maximum(eigenvalues[:, 2], 1e-12)
    valid = (distances[:, -1] < radius) & (eigenvalues[:, 2] > 1e-9) & np.isfinite(weights)
    normals, weights = eigenvectors[valid, :, 0], weights[valid]
    if len(weights) == 0 or weights.sum() <= 0:
        return None
    matrix = np.einsum('n,ni,nj->ij', weights, normals, normals) / weights.sum()
    values, vectors = np.linalg.eigh(matrix)
    return {'eligible_points': int(valid.sum()), 'normalized_eigenvalues': values.tolist(),
            'weakest_direction_world': vectors[:, 0].tolist(), 'y_normal_fraction': float(matrix[1, 1])}


def feature_hits(lidar):
    """Count actual first-return rays landing on the experimental geoms."""
    model, data = lidar.model, lidar.data
    ids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, box[0]) for box in FEATURE_RICH_BOXES}
    ids.discard(-1)
    counts = {}
    for side, site in lidar.ids.items():
        origin = data.site_xpos[site]
        rotation = data.site_xmat[site].reshape(3, 3)
        directions = np.ascontiguousarray(lidar.directions @ rotation.T).reshape(-1)
        geom = np.full(len(lidar.directions), -1, dtype=np.int32)
        distance = np.empty(len(geom), dtype=np.float64)
        mujoco.mj_multiRay(model, data, origin, directions, lidar.geom_group, 1, -1,
                           geom, distance, len(geom), lidar.MAX_RANGE)
        counts[side] = int(np.count_nonzero(np.isin(geom, list(ids)) & np.isfinite(distance)
                                            & (distance >= lidar.MIN_RANGE) & (distance <= lidar.MAX_RANGE)))
    return counts


def clearance_xy(position):
    """Distance from IMU XY point to nearest fixture AABB; NOT body clearance."""
    p = np.asarray(position[:2])
    return min(float(np.linalg.norm(np.maximum(np.abs(p - np.asarray(center[:2]))
                                               - np.asarray(half[:2]), 0)))
               for _, center, half, _ in FEATURE_RICH_BOXES)


def evaluate(sim_bundle, position, quat):
    sim, lidar, index, rot, offset = sim_bundle
    place_imu(sim, index, rot, offset, position, quat)
    scan = lidar.sample()['combined']
    base_R = sim.data.xmat[lidar.base_id].reshape(3, 3)
    world = scan @ base_R.T + sim.data.xpos[lidar.base_id]
    return {'points': len(world), 'normal_proxy': normal_proxy(world), 'fixture_first_returns': feature_hits(lidar)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, help='pinned Menagerie unitree_g1/scene.xml')
    parser.add_argument('--route', required=True, help='pose sample JSONL from compare_poses.py')
    parser.add_argument('--start', type=float, default=25.)
    parser.add_argument('--end', type=float, default=39.)
    parser.add_argument('--interval', type=float, default=1.)
    args = parser.parse_args()
    route = load_route(args.route, args.start, args.end, args.interval)
    baseline, rich = create_sim(args.model, False), create_sim(args.model, True)
    print(json.dumps({'kind': 'start', 'note': 'Frozen stand posture; truth poses and first-return raycasts only. Not GLIM replay or a safety certification.',
                      'samples': len(route), 'start_s': args.start, 'end_s': args.end, 'interval_s': args.interval}), flush=True)
    for stamp, position, quat in route:
        row = {'kind': 'sample', 'truth_stamp_s': stamp, 'truth_position_m': position.tolist(),
               'imu_xy_clearance_to_fixture_m': clearance_xy(position),
               'baseline': evaluate(baseline, position, quat), 'feature_rich': evaluate(rich, position, quat)}
        print(json.dumps(row, allow_nan=False), flush=True)
    print(json.dumps({'kind': 'final', 'samples': len(route),
                      'minimum_sampled_imu_xy_clearance_m': min(clearance_xy(p) for _, p, _ in route),
                      'note': 'No per-joint walking state, IMU dynamics, estimator or collision envelope was replayed.'}), flush=True)


if __name__ == '__main__':
    main()
