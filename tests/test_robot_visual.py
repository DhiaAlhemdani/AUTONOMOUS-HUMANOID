"""Verify the marker meshes use the pinned MuJoCo model's actual poses."""

import os

os.environ.setdefault('G1_MARS_SCENE', '0')  # non-Mars test modes; see tests/__init__.py
from pathlib import Path
from urllib.parse import unquote, urlparse
import unittest

import mujoco
import numpy as np

from g1_sim.robot_visual import RobotVisuals, rotation_matrix
from g1_sim.simulation import G1Simulation

MODEL_PATH = os.environ.get('G1_MODEL_PATH', '/opt/humanoid/models/unitree_g1/scene.xml')


class RobotVisualTest(unittest.TestCase):
    def test_meshes_and_pose_follow_simulation(self):
        sim = G1Simulation(MODEL_PATH, with_sensors=True, motion_mode='kinematic_sweep')
        visuals = RobotVisuals(sim, MODEL_PATH)
        first = visuals.snapshot()
        self.assertGreaterEqual(len(first), 30)
        self.assertEqual(len(first), len({item[0] for item in first}))
        for _, uri, rgba, scale, _, _ in first:
            self.assertTrue(Path(unquote(urlparse(uri).path)).is_file(), uri)
            self.assertGreater(rgba[3], 0)
            self.assertTrue(np.all(scale > 0))
        pelvis = next(item for item in first if item[1].endswith('/pelvis.STL'))
        body = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, 'pelvis')
        np.testing.assert_allclose(pelvis[4], sim.data.xpos[body], atol=1e-9)
        np.testing.assert_allclose(rotation_matrix(pelvis[5]), sim.data.xmat[body].reshape(3, 3), atol=1e-9)
        head = next(item for item in first if item[1].endswith('/head_link.STL'))
        torso = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, 'torso_link')
        expected = sim.data.xpos[torso] + sim.data.xmat[torso].reshape(3, 3) @ [0.0039635, 0, -0.044]
        np.testing.assert_allclose(head[4], expected, atol=1e-8)
        sim.step(10000)
        later = visuals.snapshot()
        for original, moved in zip(first, later):
            np.testing.assert_allclose(moved[4] - original[4], [1.2, 0, 0], atol=1e-8)

    def test_articulated_joint_pose_follows_mujoco(self):
        sim = G1Simulation(MODEL_PATH, with_sensors=True)
        visuals = RobotVisuals(sim, MODEL_PATH)
        before = next(item for item in visuals.snapshot() if item[1].endswith('/left_elbow_link.STL'))
        joint = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, 'left_elbow_joint')
        sim.data.qpos[sim.model.jnt_qposadr[joint]] += 0.5
        mujoco.mj_forward(sim.model, sim.data)
        after = next(item for item in visuals.snapshot() if item[1].endswith('/left_elbow_link.STL'))
        body = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, 'left_elbow_link')
        np.testing.assert_allclose(after[4], sim.data.xpos[body], atol=1e-9)
        np.testing.assert_allclose(rotation_matrix(after[5]), sim.data.xmat[body].reshape(3, 3), atol=1e-9)
        self.assertGreater(np.linalg.norm(rotation_matrix(before[5]) - rotation_matrix(after[5])), 0.1)

    def test_tracking_relative_meshes_do_not_follow_world_pose(self):
        from g1_sim.fusion_geometry import relative_pose, rotation
        sim = G1Simulation(MODEL_PATH, with_sensors=True, with_lidar=True, locomotion=True)
        visuals = RobotVisuals(sim, MODEL_PATH)
        torso_id = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, 'torso_link')
        def relative_meshes():
            torso = (sim.data.xpos[torso_id].copy(), sim.data.xquat[torso_id].copy())
            return {geom: relative_pose(torso, (position, quaternion))
                    for geom, _, _, _, position, quaternion in visuals.snapshot()}
        before = relative_meshes()
        base = sim._base_qpos_index
        sim.data.qpos[base:base + 3] += [4., -2., .7]
        sim.data.qpos[base + 3:base + 7] = [np.cos(.4), 0, 0, np.sin(.4)]
        mujoco.mj_forward(sim.model, sim.data)
        after = relative_meshes()
        self.assertEqual(set(before), set(after))
        for geom in before:
            np.testing.assert_allclose(after[geom][0], before[geom][0], atol=1e-8)
            np.testing.assert_allclose(rotation(after[geom][1]), rotation(before[geom][1]), atol=1e-8)

    def test_scene_reference_matches_mujoco_geoms(self):
        from g1_sim.scene import MAPPING_BOXES
        sim = G1Simulation(MODEL_PATH, with_sensors=True)
        for name, center, half, _ in MAPPING_BOXES:
            geom = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            self.assertGreaterEqual(geom, 0)
            np.testing.assert_allclose(sim.data.geom_xpos[geom], center)
            np.testing.assert_allclose(sim.model.geom_size[geom], half)
