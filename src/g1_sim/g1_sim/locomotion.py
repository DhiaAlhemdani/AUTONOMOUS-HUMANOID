"""Simulation-only Unitree velocity policy adapter. Never use on hardware.

Policy contract from unitree_rl_lab deploy.yaml: 50 Hz, term-major 5-frame
history, policy joint ordering, scaled observations, and position actions. The
pinned Menagerie robot/actuators differ from the training environment; this is
an experimental sim-to-sim adaptation, not a validated controller.
"""
from collections import deque
import hashlib
from pathlib import Path

import mujoco
import numpy as np

POLICY_SHA256 = '610c27e463a8f666aa50a06346678c00b4df3859f10b54bcc1f817c28251406f'
POLICY_PATH = Path(__file__).parent / 'assets/unitree_velocity_v0/policy.onnx'

# Hardware order in Unitree's G1 deployment config; the policy uses ORDER.
JOINTS = tuple(f'{side}_{joint}_joint' for side in ('left', 'right')
               for joint in ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll')) + (
    'waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint',
) + tuple(f'{side}_{joint}_joint' for side in ('left', 'right')
          for joint in ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow',
                        'wrist_roll', 'wrist_pitch', 'wrist_yaw'))
ORDER = np.array([0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23,
                  5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28])
DEFAULT = np.array([-.1, -.1, 0, 0, 0, 0, 0, 0, 0, .3, .3, .3, .3, -.2, -.2,
                    .25, -.25, 0, 0, 0, 0, .97, .97, .15, -.15, 0, 0, 0, 0])
KP = np.array([100, 100, 100, 150, 40, 40] * 2 + [200, 200, 200] + [40] * 14)
KD = np.array([2, 2, 2, 4, 2, 2] * 2 + [5, 5, 5] + [10] * 14)

# Simulation-only override: yaw beyond +/-0.2 exceeds the published deployment contract.
COMMAND_MIN = np.array([-.5, -.3, -1.])
COMMAND_MAX = np.array([1., .3, 1.])
POLICY_PERIOD = .02


class CommandWatchdog:
    """Wall-clock timeout for accepted ROS velocity commands, not a safety system."""
    def __init__(self, timeout):
        self.timeout = float(timeout)
        if not np.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError('velocity_command_timeout must be positive and finite')
        self.last_accepted = None

    def accepted(self, now):
        self.last_accepted = now

    def expired(self, now):
        if self.last_accepted is None or now - self.last_accepted <= self.timeout:
            return False
        self.last_accepted = None
        return True


class VelocityPolicy:
    def __init__(self, model, data, names, qpos_indices, dof_indices, policy_path=POLICY_PATH):
        import onnxruntime as ort
        path = Path(policy_path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != POLICY_SHA256:
            raise ValueError('Locomotion policy SHA-256 mismatch')
        if len(names) != 29 or set(names) != set(JOINTS):
            raise ValueError('Locomotion policy requires the matching 29 G1 joint names')
        ratio = POLICY_PERIOD / model.opt.timestep
        self.period_steps = round(ratio)
        if self.period_steps < 1 or abs(ratio - self.period_steps) > 1e-8:
            raise ValueError('MuJoCo timestep must divide the 20 ms policy period')
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=opts, providers=['CPUExecutionProvider'])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1 or inputs[0].shape != [1, 480] or outputs[0].shape != [1, 29]:
            raise ValueError('Locomotion policy has an unexpected ONNX interface')
        self.input_name = inputs[0].name
        self.model, self.data = model, data
        hardware_act = np.array([names.index(name) for name in JOINTS])
        self.act = hardware_act[ORDER]
        self.qadr = np.array(qpos_indices)[self.act]
        self.dadr = np.array(dof_indices)[self.act]
        # Position actuator bias implements kp*(target - q) - kd*qdot.
        for idx, actuator in enumerate(hardware_act):
            if (model.actuator_gaintype[actuator] != mujoco.mjtGain.mjGAIN_FIXED or
                    model.actuator_biastype[actuator] != mujoco.mjtBias.mjBIAS_AFFINE or
                    model.actuator_dyntype[actuator] != mujoco.mjtDyn.mjDYN_NONE):
                raise ValueError('Locomotion requires standard position actuators')
            model.actuator_gainprm[actuator, 0] = KP[idx]
            model.actuator_biasprm[actuator, 1] = -KP[idx]
            model.actuator_biasprm[actuator, 2] = -KD[idx]
        data.qpos[self.qadr] = DEFAULT
        data.ctrl[self.act] = DEFAULT
        mujoco.mj_forward(model, data)
        self.base_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'floating_base_joint')
        self.base_qadr = int(model.jnt_qposadr[self.base_joint])
        self.base_dadr = int(model.jnt_dofadr[self.base_joint])
        self.previous_action = np.zeros(29)
        self.history = None
        self.command = np.zeros(3)
        self.steps_since_update = 0

    def set_command(self, command):
        value = np.asarray(command, dtype=float)
        if value.shape != (3,) or not np.isfinite(value).all() or np.any(value < COMMAND_MIN) or np.any(value > COMMAND_MAX):
            raise ValueError('Velocity command must be finite and within vx [-0.5, 1], vy [-0.3, 0.3], yaw [-1, 1] (simulation override; beyond +/-0.2 is unvalidated)')
        self.command = value.copy()

    def update(self):
        data = self.data
        if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
            raise RuntimeError('Non-finite robot state; locomotion stopped')
        matrix = np.empty(9)
        mujoco.mju_quat2Mat(matrix, data.qpos[self.base_qadr + 3:self.base_qadr + 7])
        gravity = matrix.reshape(3, 3).T @ np.array([0., 0., -1.])
        terms = (data.qvel[self.base_dadr + 3:self.base_dadr + 6] * .2, gravity,
                 self.command, data.qpos[self.qadr] - DEFAULT, data.qvel[self.dadr] * .05,
                 self.previous_action)
        if self.history is None:
            self.history = [deque((np.copy(term) for _ in range(5)), maxlen=5) for term in terms]
        for history, term in zip(self.history, terms):
            history.append(np.copy(term))
        obs = np.concatenate([np.concatenate(list(history)) for history in self.history]).astype(np.float32)[None, :]
        action = self.session.run(None, {self.input_name: obs})[0]
        if action.shape != (1, 29) or not np.isfinite(action).all() or np.max(np.abs(action)) > 20:
            raise RuntimeError('Locomotion policy returned an invalid action')
        self.previous_action = action[0].copy()
        data.ctrl[self.act] = DEFAULT + .25 * self.previous_action
