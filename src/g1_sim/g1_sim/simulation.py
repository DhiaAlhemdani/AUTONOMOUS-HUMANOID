"""MuJoCo model operations independent of ROS, for headless simulation and tests."""

import math

import mujoco
import numpy as np


class G1Simulation:
    """Run the pinned Menagerie G1 model with position targets, not a balance policy."""

    def __init__(self, model_path):
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        key = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, 'stand')
        if key < 0:
            raise ValueError('The model must have a stand keyframe')
        mujoco.mj_resetDataKeyframe(self.model, self.data, key)
        mujoco.mj_forward(self.model, self.data)

        self.names = []
        self.qpos_indices = []
        self.dof_indices = []
        self.actuator_indices = {}
        for actuator in range(self.model.nu):
            if self.model.actuator_trntype[actuator] != mujoco.mjtTrn.mjTRN_JOINT:
                raise ValueError('Expected joint actuators only')
            joint = int(self.model.actuator_trnid[actuator, 0])
            if self.model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError('Expected single-axis hinge joints only')
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint)
            if not name or name in self.actuator_indices:
                raise ValueError('Actuated joints must have unique names')
            self.names.append(name)
            self.qpos_indices.append(int(self.model.jnt_qposadr[joint]))
            self.dof_indices.append(int(self.model.jnt_dofadr[joint]))
            self.actuator_indices[name] = actuator
        if len(self.names) != 29:
            raise ValueError(f'Expected 29 actuated joints, got {len(self.names)}')

    def set_positions(self, names, positions):
        """Atomically update a nonempty subset of position targets in radians.

        Reject invalid messages instead of partially applying or silently clipping them.
        Model control ranges are applied; this is not a safety controller.
        """
        if not names or len(names) != len(positions):
            raise ValueError('names and positions must have the same nonzero length')
        if len(set(names)) != len(names):
            raise ValueError('duplicate joint name')
        pending = []
        for name, position in zip(names, positions):
            if name not in self.actuator_indices:
                raise ValueError(f'unknown actuated joint: {name}')
            value = float(position)
            if not math.isfinite(value):
                raise ValueError(f'non-finite position for {name}')
            actuator = self.actuator_indices[name]
            if self.model.actuator_ctrllimited[actuator]:
                low, high = self.model.actuator_ctrlrange[actuator]
                if not low <= value <= high:
                    raise ValueError(f'position for {name} outside [{low}, {high}]')
            pending.append((actuator, value))
        for actuator, value in pending:
            self.data.ctrl[actuator] = value

    def step(self, steps=1):
        for _ in range(steps):
            mujoco.mj_step(self.model, self.data)

    def state(self):
        return (
            np.asarray(self.data.qpos[self.qpos_indices]).copy(),
            np.asarray(self.data.qvel[self.dof_indices]).copy(),
        )
