"""MuJoCo model operations independent of ROS, for headless simulation and tests."""

import math
import os
from .mars_scene import install_mars_scene
from contextlib import nullcontext

import mujoco
import numpy as np

from .scene import FEATURE_RICH_BOXES, MAPPING_BOXES, SLAM_WALL_TILES

# mjlab G1 collision set (asset_zoo/robots/unitree_g1/xmls/g1.xml +
# FULL_COLLISION in g1_constants.py): simplified capsules/spheres instead
# of Menagerie's whole-body collision meshes. The foot difference is the
# big one: seven 1 cm-radius capsules per foot here vs four 5 mm spheres
# in Menagerie g1.xml. Gated by G1_PMT_COLLISION_PORT=1; PMT runners and
# the node (when G1_PMT_POLICY is set) default it on -- the PMT policy was
# trained in this plant and the flat rollout only survives with it plus
# the free-joint qvel convention fix (phase doc D4, 2026-12-09).
_MJLAB_COLLISION_SPHERES = (
    ("pelvis_collision", "pelvis", 0.07, (0.0, 0.0, -0.08)),
    ("head_collision", "torso_link", 0.06, (0.0, 0.0, 0.43)),
)
_MJLAB_COLLISION_CAPSULES = (
    ("left_hip_collision", "left_hip_roll_link", 0.06,
     (0.02, 0.0, 0.0, 0.02, 0.0, -0.08)),
    ("left_thigh_collision", "left_hip_yaw_link", 0.055,
     (0.0, 0.0, -0.03, -0.06, 0.0, -0.17)),
    ("left_shin_collision", "left_knee_link", 0.045,
     (0.01, 0.0, 0.0, 0.01, 0.0, -0.15)),
    ("left_linkage_brace_collision", "left_knee_link", 0.03,
     (0.01, 0.0, -0.2, 0.01, 0.0, -0.28)),
    ("left_foot1_collision", "left_ankle_roll_link", 0.01,
     (0.1, -0.026, -0.025, 0.05, -0.027, -0.025)),
    ("left_foot2_collision", "left_ankle_roll_link", 0.01,
     (-0.044, -0.018, -0.025, 0.123, -0.018, -0.025)),
    ("left_foot3_collision", "left_ankle_roll_link", 0.01,
     (-0.052, -0.01, -0.025, 0.13, -0.01, -0.025)),
    ("left_foot4_collision", "left_ankle_roll_link", 0.01,
     (-0.054, 0.0, -0.025, 0.132, 0.0, -0.025)),
    ("left_foot5_collision", "left_ankle_roll_link", 0.01,
     (-0.052, 0.01, -0.025, 0.13, 0.01, -0.025)),
    ("left_foot6_collision", "left_ankle_roll_link", 0.01,
     (-0.044, 0.018, -0.025, 0.123, 0.018, -0.025)),
    ("left_foot7_collision", "left_ankle_roll_link", 0.01,
     (0.1, 0.026, -0.025, 0.05, 0.026, -0.025)),
    ("right_hip_collision", "right_hip_roll_link", 0.06,
     (0.02, 0.0, 0.0, 0.02, 0.0, -0.08)),
    ("right_thigh_collision", "right_hip_yaw_link", 0.055,
     (0.0, 0.0, -0.03, -0.06, 0.0, -0.17)),
    ("right_shin_collision", "right_knee_link", 0.045,
     (0.01, 0.0, 0.0, 0.01, 0.0, -0.15)),
    ("right_linkage_brace_collision", "right_knee_link", 0.03,
     (0.01, 0.0, -0.2, 0.01, 0.0, -0.28)),
    ("right_foot1_collision", "right_ankle_roll_link", 0.01,
     (0.1, -0.026, -0.025, 0.05, -0.026, -0.025)),
    ("right_foot2_collision", "right_ankle_roll_link", 0.01,
     (-0.044, -0.018, -0.025, 0.123, -0.018, -0.025)),
    ("right_foot3_collision", "right_ankle_roll_link", 0.01,
     (-0.052, -0.01, -0.025, 0.13, -0.01, -0.025)),
    ("right_foot4_collision", "right_ankle_roll_link", 0.01,
     (-0.054, 0.0, -0.025, 0.132, 0.0, -0.025)),
    ("right_foot5_collision", "right_ankle_roll_link", 0.01,
     (-0.052, 0.01, -0.025, 0.13, 0.01, -0.025)),
    ("right_foot6_collision", "right_ankle_roll_link", 0.01,
     (-0.044, 0.018, -0.025, 0.123, 0.018, -0.025)),
    ("right_foot7_collision", "right_ankle_roll_link", 0.01,
     (0.1, 0.026, -0.025, 0.05, 0.026, -0.025)),
    ("torso_collision", "torso_link", 0.09,
     (0.01, 0.0, 0.08, 0.01, 0.0, 0.2)),
    ("left_shoulder_yaw_collision", "left_shoulder_yaw_link", 0.035,
     (0.0, 0.0, -0.08, 0.0, 0.0, 0.05)),
    ("left_elbow_yaw_collision", "left_elbow_link", 0.035,
     (-0.01, 0.0, -0.01, 0.08, 0.0, -0.01)),
    ("left_wrist_collision", "left_wrist_pitch_link", 0.035,
     (-0.01, 0.0, 0.0, 0.06, 0.0, 0.0)),
    ("left_hand_collision", "left_wrist_yaw_link", 0.035,
     (0.07, 0.0, 0.0, 0.15, -0.02, 0.0)),
    ("right_shoulder_yaw_collision", "right_shoulder_yaw_link", 0.035,
     (0.0, 0.0, -0.08, 0.0, 0.0, 0.05)),
    ("right_elbow_yaw_collision", "right_elbow_link", 0.035,
     (-0.01, 0.0, -0.01, 0.08, 0.0, -0.01)),
    ("right_wrist_collision", "right_wrist_pitch_link", 0.035,
     (-0.01, 0.0, 0.0, 0.06, 0.0, 0.0)),
    ("right_hand_collision", "right_wrist_yaw_link", 0.035,
     (0.07, 0.0, 0.0, 0.15, 0.02, 0.0)),
)


def _install_mjlab_collision_port(spec):
    """Replace Menagerie collision meshes/spheres with mjlab capsules.

    Visual geoms (group 2) stay untouched; only group-3 geoms on robot
    bodies are disabled (kept in the model, contype/conaffinity=0). New
    geoms mirror mjlab FULL_COLLISION: contype=conaffinity=1, feet
    condim=3/priority=1/friction sliding 0.6, other body capsules
    condim=1 (self-collision only, no friction cone).
    """
    disabled = 0
    for body in spec.bodies:
        if body.name == "world":
            continue
        for geom in body.geoms:
            if int(geom.group) == 3:
                geom.contype = 0
                geom.conaffinity = 0
                disabled += 1
    for name, body_name, radius, pos in _MJLAB_COLLISION_SPHERES:
        body = spec.body(body_name)
        if body is None:
            raise ValueError(f"collision port: missing body {body_name!r}")
        body.add_geom(
            name=name, type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[radius, 0.0, 0.0],
            pos=list(pos), group=3, contype=1, conaffinity=1, condim=1,
            priority=0, density=0.0)
    for name, body_name, radius, fromto in _MJLAB_COLLISION_CAPSULES:
        body = spec.body(body_name)
        if body is None:
            raise ValueError(f"collision port: missing body {body_name!r}")
        is_foot = "foot" in name and name.endswith("_collision")
        body.add_geom(
            name=name, type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[radius, 0.0, 0.0],
            fromto=list(fromto), group=3, contype=1, conaffinity=1,
            condim=3 if is_foot else 1, priority=1 if is_foot else 0,
            friction=[0.6, 0.005, 0.0001] if is_foot else [1.0, 0.005, 0.0001],
            density=0.0)
    # mjlab g1.xml ankle tendons: eight fixed limited tendons coupling
    # ankle roll/pitch joint limits (absent in Menagerie g1.xml). Length
    # = coef_roll*q_roll + coef_pitch*q_pitch must stay <= upper ranged.
    for side in ("left", "right"):
        for roll_coef, pitch_coef, upper in (
            (-0.2618, 0.2618, 0.13708),
            (0.2618, 0.2618, 0.13708),
            (-0.14967, -0.2618, 0.22846),
            (0.14967, -0.2618, 0.22846),
        ):
            tendon = spec.add_tendon(range=[-100.0, upper])
            try:
                tendon.limited = mujoco.mjtLimited.mjLIMITED_TRUE
            except Exception:
                tendon.limited = 1
            tendon.wrap_joint(f"{side}_ankle_roll_joint", roll_coef)
            tendon.wrap_joint(f"{side}_ankle_pitch_joint", pitch_coef)
    # mjlab g1.xml contact excludes (adjacent-capsule overlaps at the
    # pelvis/hip and elbow/wrist joints would otherwise self-collide).
    for b1, b2 in (
        ("pelvis", "left_hip_roll_link"),
        ("pelvis", "right_hip_roll_link"),
        ("left_elbow_link", "left_wrist_pitch_link"),
        ("right_elbow_link", "right_wrist_pitch_link"),
    ):
        if spec.body(b1) is not None and spec.body(b2) is not None:
            spec.add_exclude(bodyname1=b1, bodyname2=b2)
    print(f"[g1_sim] mjlab collision port: disabled {disabled} group-3 "
          f"geoms, added {len(_MJLAB_COLLISION_SPHERES) + len(_MJLAB_COLLISION_CAPSULES)} "
          "mjlab collision geoms + 8 ankle tendons", flush=True)


class G1Simulation:
    """Simulation modes: normal physics or a nonphysical mapping-only kinematic sweep."""

    SWEEP_DURATION = 20.0  # simulated seconds
    SWEEP_DISTANCE = 1.2  # metres in world +X

    def __init__(self, model_path, *, with_sensors=False, motion_mode='physics', with_lidar=False,
                 fixture_profile='straight', slam_landmarks=False, slam_start='origin', physics_backend='cpu',
                 locomotion=False, cuda_graph=False, feature_rich_fixture=False):
        if physics_backend not in ('cpu', 'warp_cuda'):
            raise ValueError('Unknown physics backend')
        if cuda_graph and physics_backend != 'warp_cuda':
            raise ValueError('CUDA graph mode requires the warp_cuda physics backend')
        if physics_backend == 'warp_cuda' and motion_mode != 'physics':
            raise ValueError('GPU physics currently supports physics mode only')
        self.physics_backend = physics_backend
        if locomotion and motion_mode != 'physics':
            raise ValueError('Locomotion requires untethered physics mode')
        if motion_mode not in ('physics', 'kinematic_sweep', 'tethered_test'):
            raise ValueError(f'Unknown simulation motion_mode: {motion_mode}')
        if fixture_profile not in ('straight', 'varied', 'loop'):
            raise ValueError(f'Unknown fixture profile: {fixture_profile}')
        if fixture_profile != 'straight' and motion_mode != 'tethered_test':
            raise ValueError('Non-straight fixture profile requires tethered_test')
        self.fixture_profile = fixture_profile
        if slam_start not in ('origin', 'offset'):
            raise ValueError('Unknown SLAM start')
        if slam_start != 'origin' and (motion_mode != 'tethered_test' or not slam_landmarks):
            raise ValueError('Offset start requires the SLAM tethered scene')
        if slam_landmarks and not with_sensors:
            raise ValueError('SLAM landmarks require the sensor scene')
        if motion_mode == 'tethered_test' and not with_sensors:
            raise ValueError('tethered_test requires the sensor scene')
        if with_lidar and not with_sensors:
            raise ValueError('Multi-LiDAR requires the mapping sensor scene')
        if not isinstance(feature_rich_fixture, bool):
            raise ValueError('Feature-rich fixture flag must be boolean')
        if feature_rich_fixture and (not with_sensors or not with_lidar):
            raise ValueError('Feature-rich fixture requires the sensor and multi-LiDAR scene')
        self.feature_rich_fixture = feature_rich_fixture
        self.motion_mode = motion_mode
        self._mars_pad_top = None
        mars_enabled = os.environ.get('G1_MARS_SCENE', '1')
        if mars_enabled not in ('0', '1'):
            raise ValueError('G1_MARS_SCENE must be 0 or 1')
        if mars_enabled == '1' and (
                not with_sensors or motion_mode != 'physics'
                or slam_start != 'origin' or feature_rich_fixture):
            raise ValueError('Mars probe requires sensors, physics mode, origin start, and fixture disabled')
        if with_sensors:
            # Modify the in-memory model only; the pinned upstream files are untouched.
            spec = mujoco.MjSpec.from_file(str(model_path))
            torso = spec.body('torso_link')
            if torso is None:
                raise ValueError('The G1 model must contain torso_link')
            # MuJoCo camera looks along -Z with +Y up. This faces robot +X.
            torso.add_camera(name='g1_rgbd_camera', pos=[0.1, 0.0, 0.4],
                             quat=[0.5, 0.5, -0.5, -0.5], fovy=60.0)
            if with_lidar:
                # Symmetric illustrative torso mounts, not claims about G1 hardware.
                torso.add_site(name='g1_lidar_left', pos=[0.08, 0.22, 0.28], size=[0.01, 0.01, 0.01])
                torso.add_site(name='g1_lidar_right', pos=[0.08, -0.22, 0.28], size=[0.01, 0.01, 0.01])
            if motion_mode == 'tethered_test':
                # A moving external fixture, not a balance or locomotion controller.
                spec.worldbody.add_body(name='g1_test_fixture', mocap=True, pos=[0, 0, 0.793])
                spec.add_equality(name='g1_fixture_weld', type=mujoco.mjtEq.mjEQ_WELD,
                                  objtype=mujoco.mjtObj.mjOBJ_BODY, name1='g1_test_fixture',
                                  name2='pelvis', solref=[0.02, 1.0])
            # Simple landmarks for an initial mapping scene, not a navigation benchmark.
            for name, pos, size, rgba in MAPPING_BOXES:
                spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX,
                                        pos=pos, size=size, rgba=rgba)
            if feature_rich_fixture:
                for name, pos, size, rgba in FEATURE_RICH_BOXES:
                    # Group 0 is ray-visible; normal collision remains enabled.
                    spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX,
                                            pos=pos, size=size, rgba=rgba, group=0)
            if slam_landmarks:
                for name, pos, size, rgba in SLAM_WALL_TILES:
                    spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX,
                                            pos=pos, size=size, rgba=rgba, contype=0, conaffinity=0)
            if mars_enabled == '1':
                self._mars_pad_top = install_mars_scene(spec)
            from .mars_foot_contact import configure_mars_foot_contacts
            configure_mars_foot_contacts(spec)
            if os.environ.get('G1_PMT_COLLISION_PORT', '0') == '1':
                _install_mjlab_collision_port(spec)
            self.model = spec.compile()
        else:
            self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        key = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, 'stand')
        if key < 0:
            raise ValueError('The model must have a stand keyframe')
        mujoco.mj_resetDataKeyframe(self.model, self.data, key)
        if self._mars_pad_top is not None:
            base = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, 'floating_base_joint')
            if base < 0 or self.model.jnt_type[base] != mujoco.mjtJoint.mjJNT_FREE:
                raise ValueError('Mars probe requires a free floating_base_joint')
            self.data.qpos[self.model.jnt_qposadr[base] + 2] += self._mars_pad_top
        if slam_start == 'offset':
            base = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, 'floating_base_joint')
            fixture = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'g1_test_fixture')
            if base < 0 or fixture < 0 or self.model.jnt_type[base] != mujoco.mjtJoint.mjJNT_FREE:
                raise ValueError('Offset start requires a free base and fixture')
            delta = np.array([0.35, -0.25, 0.0])
            self.data.qpos[self.model.jnt_qposadr[base]:self.model.jnt_qposadr[base] + 3] += delta
            self.data.mocap_pos[self.model.body_mocapid[fixture]] += delta
        mujoco.mj_forward(self.model, self.data)
        self._sweep_start_qpos = self.data.qpos.copy()
        base_joint = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, 'floating_base_joint')
        if base_joint < 0 or self.model.jnt_type[base_joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError('The model must contain the free floating_base_joint')
        self._base_qpos_index = int(self.model.jnt_qposadr[base_joint])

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
        if self.motion_mode == 'tethered_test':
            body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'g1_test_fixture')
            self.fixture_id = int(self.model.body_mocapid[body])
            self.fixture_start = self.data.mocap_pos[self.fixture_id].copy()
            for actuator, qpos in zip(range(self.model.nu), self.qpos_indices):
                self.data.ctrl[actuator] = self.data.qpos[qpos]

        self.locomotion = None
        if locomotion:
            from .locomotion import VelocityPolicy
            self.locomotion = VelocityPolicy(self.model, self.data, self.names,
                                             self.qpos_indices, self.dof_indices)

        # PMT (Perceptive BFM) whole-body tracker — phase doc D2. Enabled by
        # env only: G1_PMT_POLICY (ONNX) + G1_PMT_CLIP (motion npz), optional
        # G1_PMT_ONNX_SHA256 pin. Mutually exclusive with locomotion.
        self.pmt = None
        pmt_onnx = os.environ.get('G1_PMT_POLICY', '')
        pmt_clip = os.environ.get('G1_PMT_CLIP', '')
        if pmt_onnx or pmt_clip:
            if locomotion:
                raise ValueError(
                    'The PMT tracker and the locomotion policy are mutually '
                    'exclusive (phase doc D2); pass locomotion=False to run PMT')
            if not pmt_onnx or not pmt_clip:
                raise ValueError(
                    'PMT requires both G1_PMT_POLICY (ONNX path) and '
                    'G1_PMT_CLIP (motion npz path)')
            if motion_mode != 'physics':
                raise ValueError('PMT requires untethered physics mode')
            from .pmt_policy import PmtTrackingPolicy
            self.pmt = PmtTrackingPolicy(
                self.model, self.data, pmt_clip, pmt_onnx,
                expected_sha256=os.environ.get('G1_PMT_ONNX_SHA256') or None)

        self.physics_profiler = None
        self.warp_physics = None
        if self.physics_backend == 'warp_cuda':
            from .warp_physics import WarpPhysics
            self.warp_physics = WarpPhysics(self.model, self.data, cuda_graph=cuda_graph)

    def enable_physics_profiling(self):
        """Enable intrusive diagnostic timings; disabled by default."""
        from .performance import PhysicsProfiler
        backend = self.warp_physics
        if backend is None:
            raise ValueError('Physics profiling currently requires warp_cuda')
        opt = backend.gpu_model.opt
        self.physics_profiler = PhysicsProfiler(
            wp=backend.wp, device=backend.device,
            metadata={'cuda_graph_replay': backend.cuda_graph is not None,
                      'solver_graph_conditional': bool(opt.graph_conditional),
                      'solver_max_iterations': int(opt.iterations),
                      'solver_max_linesearch_iterations': int(opt.ls_iterations)})
        backend.profiler = self.physics_profiler

    def set_positions(self, names, positions):
        """Atomically update a nonempty subset of position targets in radians.

        Reject invalid messages instead of partially applying or silently clipping them.
        Model control ranges are applied; this is not a safety controller.
        """
        if self.locomotion is not None or self.pmt is not None:
            raise ValueError(
                'Joint commands are disabled while a policy '
                '(locomotion or PMT) is active')
        if self.motion_mode == 'kinematic_sweep':
            raise ValueError('Joint commands are disabled during the kinematic mapping sweep')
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

    def set_velocity_command(self, vx, vy, yaw_rate):
        if self.locomotion is None:
            raise ValueError('Locomotion policy is not active')
        self.locomotion.set_command((vx, vy, yaw_rate))

    def step(self, steps=1):
        controller = self.locomotion if self.locomotion is not None else self.pmt
        if controller is None:
            self._step_physics(steps)
            return
        if not isinstance(steps, int) or steps < 1:
            raise ValueError('steps must be a positive integer')
        while steps:
            if controller.steps_since_update == 0:
                with self.physics_profiler.measure('policy_update') if self.physics_profiler else nullcontext():
                    controller.update()
            count = min(steps, controller.period_steps - controller.steps_since_update)
            self._step_physics(count)
            controller.steps_since_update = (controller.steps_since_update + count) % controller.period_steps
            steps -= count

    def _step_physics(self, steps):
        if self.warp_physics is not None:
            self.warp_physics.step(steps)
            return
        if self.motion_mode in ('physics', 'tethered_test'):
            for _ in range(steps):
                if self.motion_mode == 'tethered_test':
                    # Smooth 0.6 m fixture translation after a 5 s settling period.
                    progress = min(max((self.data.time - 5.0) / 20.0, 0.0), 1.0)
                    smooth = progress * progress * (3.0 - 2.0 * progress)
                    if self.fixture_profile == 'loop':
                        # Physical out-and-back loop; fixture drives the pelvis, not walking.
                        u = min(max((self.data.time - 5.0) / 40.0, 0.0), 1.0)
                        u = u * u * (3.0 - 2.0 * u)
                        x = 0.65 * math.sin(math.pi * u) ** 2
                        y = 0.16 * math.sin(2 * math.pi * u)
                        yaw = 0.15 * math.sin(2 * math.pi * u)
                        self.data.mocap_pos[self.fixture_id] = self.fixture_start + [x, y, 0]
                        self.data.mocap_quat[self.fixture_id] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
                    elif self.fixture_profile == 'varied':
                        # Bounded lateral, vertical and yaw motion; all return to zero.
                        envelope = math.sin(math.pi * smooth)
                        lateral = 0.18 * envelope * math.sin(2 * math.pi * smooth)
                        vertical = 0.025 * envelope * math.sin(2 * math.pi * smooth)
                        yaw = 0.25 * envelope * math.sin(2 * math.pi * smooth)
                        self.data.mocap_pos[self.fixture_id] = self.fixture_start + [0.6 * smooth, lateral, vertical]
                        self.data.mocap_quat[self.fixture_id] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
                    else:
                        self.data.mocap_pos[self.fixture_id] = self.fixture_start + [0.6 * smooth, 0, 0]
                mujoco.mj_step(self.model, self.data)
            return
        # Mapping test only: interpolate a pose, freeze joints, and update kinematics.
        # This does not integrate physics or model foot contact, walking or IMU dynamics.
        self.data.time += steps * self.model.opt.timestep
        progress = min(max(self.data.time / self.SWEEP_DURATION, 0.0), 1.0)
        smooth = progress * progress * (3.0 - 2.0 * progress)
        self.data.qpos[:] = self._sweep_start_qpos
        self.data.qpos[self._base_qpos_index] += self.SWEEP_DISTANCE * smooth
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def state(self):
        return (
            np.asarray(self.data.qpos[self.qpos_indices]).copy(),
            np.asarray(self.data.qvel[self.dof_indices]).copy(),
        )
