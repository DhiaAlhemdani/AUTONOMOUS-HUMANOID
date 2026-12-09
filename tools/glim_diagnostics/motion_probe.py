#!/usr/bin/env python3
"""Offline CPU physics/scan-overlap proxy, NOT a GLIM SLAM or accuracy test.

Ground truth here is used solely for independent diagnostic measurements. It
is never published to, or used as an input by, GLIM.
"""
import argparse
import json

import mujoco
import numpy as np

from g1_sim.fusion_geometry import tracking_lidar_cloud
from g1_sim.lidar import MultiLidar
from g1_sim.sensors import G1Sensors
from g1_sim.simulation import G1Simulation


def run(model_path, speed, duration=20.0):
    sim = G1Simulation(model_path, with_sensors=True, with_lidar=True,
                       slam_landmarks=True, locomotion=True)
    sensors, lidar = G1Sensors(sim), MultiLidar(sim)
    initial = sim.data.qpos[sim._base_qpos_index:sim._base_qpos_index + 3].copy()
    max_distance = 0.0
    overlap_reference = None
    displacement_reference = None
    overlap_keyframes = []
    displacement_keyframes = []
    # GLIM's T_tracking_imu (the two frame orientations are identity).
    tracking_to_imu = np.array([-0.03959, -0.00224, 0.14792])
    sample_stride = 25  # 10 physics steps each; every 0.5 simulated seconds
    for i in range(int(round(duration / 0.02))):
        if i == 250:  # settle for five simulated seconds
            sim.set_velocity_command(speed, 0.0, 0.0)
        sim.step(10)
        base = sim.data.qpos[sim._base_qpos_index:sim._base_qpos_index + 3]
        max_distance = max(max_distance, float(np.linalg.norm(base - initial)))
        if i % sample_stride != sample_stride - 1:
            continue
        samples = sensors.samples()
        cloud = tracking_lidar_cloud(samples['torso'], lidar.sample())
        cloud = cloud[np.linalg.norm(cloud, axis=1) > 0.5]
        points = cloud - tracking_to_imu
        rotation = sim.data.site_xmat[sensors.imu_id].reshape(3, 3).copy()
        position = sim.data.site_xpos[sensors.imu_id].copy()
        # Approximate GLIM's 0.5 m last-level occupied-voxel overlap. Unlike
        # GLIM, this uses truth, no random preprocessing, and 0.5 s sampling.
        if overlap_reference is None:
            overlap = 0.0
        else:
            ref_rotation, ref_position, occupied = overlap_reference
            transformed = ((points @ rotation.T + position) - ref_position) @ ref_rotation
            coords = np.floor(transformed / 0.5).astype(int)
            overlap = float(np.mean([tuple(c) in occupied for c in coords]))
        if overlap_reference is None or (len(points) > 500 and overlap < 0.6):
            occupied = set(map(tuple, np.floor(points / 0.5).astype(int)))
            overlap_reference = rotation, position, occupied
            overlap_keyframes.append(round(float(sim.data.time), 3))
        if displacement_reference is None:
            accept_displacement = True
        else:
            old_rotation, old_position = displacement_reference
            delta_rotation = old_rotation.T @ rotation
            cosine = np.clip((np.trace(delta_rotation) - 1.0) / 2.0, -1.0, 1.0)
            accept_displacement = (len(points) > 500 and
                (np.linalg.norm(position - old_position) > 0.15 or np.arccos(cosine) > 0.25))
        if accept_displacement:
            displacement_reference = rotation, position
            displacement_keyframes.append(round(float(sim.data.time), 3))
    return {'command_m_s': speed, 'sim_seconds': round(float(sim.data.time), 3),
            'max_base_displacement_m': round(max_distance, 3),
            'final_base_xyz_m': np.round(base, 3).tolist(),
            'approx_overlap_keyframe_times_s': overlap_keyframes,
            'truth_displacement_keyframe_times_s': displacement_keyframes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', help='Pinned Menagerie unitree_g1/scene.xml')
    args = parser.parse_args()
    print(json.dumps([run(args.model, speed) for speed in (0.25, 0.4)], indent=2))


if __name__ == '__main__':
    main()
