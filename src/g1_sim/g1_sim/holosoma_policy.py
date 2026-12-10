"""Experimental Holosoma FastSAC adapter; simulation only."""

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

POLICY = Path("/opt/humanoid/policies/fastsac_g1_29dof.onnx")
EXPECTED_BLOB = "d75ef9a17801984c1c3576d469a58bea944286c5"

DEFAULT = np.array([
    -0.312, 0, 0, 0.669, -0.363, 0,
    -0.312, 0, 0, 0.669, -0.363, 0,
    0, 0, 0,
    0.2, 0.2, 0, 0.6, 0, 0, 0,
    0.2, -0.2, 0, 0.6, 0, 0, 0,
], dtype=np.float64)


class HolosomaVelocityPolicy:
    def __init__(self, model, data, names, qpos_indices, dof_indices):
        raw = POLICY.read_bytes()
        blob = hashlib.sha1(
            b"blob " + str(len(raw)).encode() + b"\0" + raw
        ).hexdigest()
        if blob != EXPECTED_BLOB:
            raise RuntimeError("Holosoma policy Git blob hash mismatch")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(POLICY),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if (
            len(inputs) != 1
            or inputs[0].name != "actor_obs"
            or inputs[0].shape != [1, 100]
            or len(outputs) != 1
            or outputs[0].shape != [1, 29]
        ):
            raise RuntimeError("Unexpected Holosoma ONNX interface")

        meta = self.session.get_modelmeta().custom_metadata_map
        policy_names = json.loads(meta["dof_names"])
        kp = np.asarray(json.loads(meta["kp"]), dtype=float)
        kd = np.asarray(json.loads(meta["kd"]), dtype=float)

        if (
            len(policy_names) != 29
            or len(set(policy_names)) != 29
            or len(names) != 29
            or set(policy_names) != set(names)
        ):
            raise RuntimeError("Policy and simulator joints do not match")
        if (
            kp.shape != (29,)
            or kd.shape != (29,)
            or not np.isfinite(kp).all()
            or not np.isfinite(kd).all()
        ):
            raise RuntimeError("Invalid Holosoma gains")

        self.model = model
        self.data = data
        self.act = np.array(
            [names.index(name) for name in policy_names], dtype=int
        )
        self.qadr = np.asarray(qpos_indices, dtype=int)[self.act]
        self.dadr = np.asarray(dof_indices, dtype=int)[self.act]

        for i, actuator in enumerate(self.act):
            if (
                model.actuator_gaintype[actuator]
                != mujoco.mjtGain.mjGAIN_FIXED
                or model.actuator_biastype[actuator]
                != mujoco.mjtBias.mjBIAS_AFFINE
                or model.actuator_dyntype[actuator]
                != mujoco.mjtDyn.mjDYN_NONE
            ):
                raise RuntimeError("Expected standard position actuators")

            model.actuator_gainprm[actuator, 0] = kp[i]
            model.actuator_biasprm[actuator, 1] = -kp[i]
            model.actuator_biasprm[actuator, 2] = -kd[i]

        ratio = 0.02 / model.opt.timestep
        self.period_steps = round(ratio)
        if self.period_steps < 1 or abs(ratio - self.period_steps) > 1e-8:
            raise RuntimeError("Timestep must divide the policy period")
        self.steps_since_update = 0

        base = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint"
        )
        if base < 0 or model.jnt_type[base] != mujoco.mjtJoint.mjJNT_FREE:
            raise RuntimeError("Expected floating base joint")
        self.base_qadr = int(model.jnt_qposadr[base])
        self.base_dadr = int(model.jnt_dofadr[base])

        data.qpos[self.qadr] = DEFAULT
        data.ctrl[self.act] = DEFAULT
        mujoco.mj_forward(model, data)

        self.previous_action = np.zeros(29)
        self.command = np.zeros(3)
        self.phase = np.array([0.0, np.pi])
        self.standing = False
        self.last_peak_action = 0.0
        self.max_peak_action = 0.0
        self.clipped_targets = 0

    def set_command(self, command):
        value = np.asarray(command, dtype=float)
        if (
            value.shape != (3,)
            or not np.isfinite(value).all()
            or not 0.0 <= value[0] <= 1.0
            or value[1] != 0.0
            or abs(value[2]) > 1.0
        ):
            raise ValueError(
                "Experimental Holosoma limits: vx [0, 1.0], "
                "vy = 0, yaw [-1.0, 1.0]"
            )
        self.command = value.copy()

    def update(self):
        d = self.data
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise RuntimeError("Non-finite robot state; locomotion stopped")

        self.phase = np.fmod(
            self.phase + 2 * np.pi / 50 + np.pi, 2 * np.pi
        ) - np.pi

        if (
            np.linalg.norm(self.command[:2]) < 0.01
            and abs(self.command[2]) < 0.01
        ):
            self.phase[:] = np.pi
            self.standing = True
        elif self.standing:
            self.phase = np.array([0.0, np.pi])
            self.standing = False

        matrix = np.empty(9)
        mujoco.mju_quat2Mat(
            matrix, d.qpos[self.base_qadr + 3:self.base_qadr + 7]
        )
        gravity = matrix.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])

        obs = np.concatenate([
            self.previous_action,
            d.qvel[self.base_dadr + 3:self.base_dadr + 6] * 0.25,
            self.command[2:3],
            self.command[:2],
            np.cos(self.phase),
            d.qpos[self.qadr] - DEFAULT,
            d.qvel[self.dadr] * 0.05,
            gravity,
            np.sin(self.phase),
        ]).astype(np.float32)[None, :]

        if obs.shape != (1, 100) or not np.isfinite(obs).all():
            raise RuntimeError("Invalid Holosoma observation")

        action = np.asarray(self.session.run(None, {"actor_obs": obs})[0])
        if action.shape != (1, 29) or not np.isfinite(action).all():
            raise RuntimeError("Invalid Holosoma action")

        self.last_peak_action = float(np.max(np.abs(action)))
        self.max_peak_action = max(
            self.max_peak_action, self.last_peak_action
        )
        if self.last_peak_action > 20.0:
            raise RuntimeError("Holosoma action exceeded diagnostic guard")

        self.previous_action = np.clip(action[0], -100.0, 100.0)
        target = DEFAULT + 0.25 * self.previous_action

        limited = self.model.actuator_ctrllimited[self.act].astype(bool)
        ranges = self.model.actuator_ctrlrange[self.act]
        clipped = target.copy()
        clipped[limited] = np.clip(
            target[limited], ranges[limited, 0], ranges[limited, 1]
        )
        self.clipped_targets += int(
            np.count_nonzero(np.abs(clipped - target) > 1e-9)
        )
        d.ctrl[self.act] = clipped
