"""ROS-free unit tests for the PMT (Perceptive BFM) adapter (phase D2).

Run:  python3 -m pytest tests/test_pmt_policy.py

No MuJoCo scene, no ONNX file, no network needed — these cover the pure
parts (constants, math, clip validation, obs assembly). The full in-loop
rollout runs on the laptop against the real model (phase doc D2 runbook).
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "g1_sim"))

from g1_sim.pmt_policy import (  # noqa: E402
    ACT_DIM,
    ANCHOR_BODY,
    BFS_BODIES,
    BFS_JOINTS,
    OBS_DIM,
    TRACKED_BODIES,
    _anchor_root_pose,
    _six_d,
    action_scale_vec,
    actuator_constants,
    build_obs,
    default_joint_pos_vec,
    load_clip,
    mat_from_quat,
    quat_inv,
    quat_mul,
    sha256_of,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

def test_bfs_lists():
    assert len(BFS_JOINTS) == ACT_DIM == 29
    assert len(BFS_BODIES) == 30
    assert len(set(BFS_JOINTS)) == 29
    assert len(set(BFS_BODIES)) == 30
    assert all(j.endswith("_joint") for j in BFS_JOINTS)
    assert all(b == "pelvis" or b.endswith("_link") for b in BFS_BODIES)


def test_tracked_bodies_vocabulary():
    assert ANCHOR_BODY == "torso_link"
    assert len(TRACKED_BODIES) == 14
    assert len(set(TRACKED_BODIES)) == 14
    for body in TRACKED_BODIES:
        assert body in BFS_BODIES, body
    assert ANCHOR_BODY in BFS_BODIES


def test_default_joint_pos_values():
    d = default_joint_pos_vec()
    assert d.shape == (ACT_DIM,)
    for i, j in enumerate(BFS_JOINTS):
        if j.endswith("_hip_pitch_joint"):
            assert d[i] == pytest.approx(-0.312)
        elif j.endswith("_knee_joint"):
            assert d[i] == pytest.approx(0.669)
        elif j.endswith("_ankle_pitch_joint"):
            assert d[i] == pytest.approx(-0.363)
        elif j.endswith("_elbow_joint"):
            assert d[i] == pytest.approx(0.6)
        elif j == "left_shoulder_roll_joint":
            assert d[i] == pytest.approx(0.2)
        elif j == "right_shoulder_roll_joint":
            assert d[i] == pytest.approx(-0.2)
        elif j in ("left_shoulder_pitch_joint", "right_shoulder_pitch_joint"):
            assert d[i] == pytest.approx(0.2)
        else:
            assert d[i] == 0.0, j


def test_actuator_groups_cover_all_joints():
    efforts = set()
    for j in BFS_JOINTS:
        kp, kd, effort, armature = actuator_constants(j)
        assert kp > 0 and kd > 0 and armature > 0
        assert effort in (5.0, 25.0, 50.0, 88.0, 139.0), (j, effort)
        efforts.add(effort)
    # Every mjlab motor group must be represented.
    assert efforts == {5.0, 25.0, 50.0, 88.0, 139.0}


def test_actuator_group_spot_checks():
    # Group membership mirrors mjlab g1_constants.py target_names_expr.
    assert actuator_constants("left_knee_joint")[2] == 139.0
    assert actuator_constants("right_elbow_joint")[2] == 25.0
    assert actuator_constants("left_wrist_yaw_joint")[2] == 5.0
    assert actuator_constants("waist_yaw_joint")[2] == 88.0
    assert actuator_constants("waist_pitch_joint")[2] == 50.0
    assert actuator_constants("left_ankle_roll_joint")[2] == 50.0
    # Waist/ankle = two 5020 motors: 2x stiffness, damping, armature.
    kp5020 = actuator_constants("left_elbow_joint")[0]
    assert actuator_constants("waist_pitch_joint")[0] == pytest.approx(2 * kp5020)


def test_action_scale_matches_mjlab_formula():
    scale = action_scale_vec()
    assert scale.shape == (ACT_DIM,)
    assert (scale > 0).all()
    for i, j in enumerate(BFS_JOINTS):
        kp, _, effort, _ = actuator_constants(j)
        assert scale[i] == pytest.approx(0.25 * effort / kp)


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------

def test_mat_from_quat_identity_and_yaw():
    assert np.allclose(mat_from_quat([1, 0, 0, 0]), np.eye(3))
    # 90 deg about +z: x -> y
    r = mat_from_quat([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
    assert np.allclose(r @ np.array([1.0, 0, 0]), [0, 1, 0], atol=1e-12)


def test_quat_inverse_and_mul():
    q = np.array([0.9238795, 0.0, 0.3826834, 0.0])  # 45 deg yaw
    ident = quat_mul(q, quat_inv(q))
    assert np.allclose(ident, [1, 0, 0, 0], atol=1e-9)
    # Composition order: qz(90) * qz(90) = qz(180)
    q90 = [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]
    q180 = quat_mul(q90, q90)
    assert np.allclose(q180, [0, 0, 0, 1], atol=1e-9)


def test_six_d_of_identity():
    six = _six_d(np.eye(3))
    assert six.shape == (6,)
    assert np.allclose(six, [1, 0, 0, 1, 0, 0])
    batch = _six_d(np.tile(np.eye(3), (14, 1, 1)))
    assert batch.shape == (14, 6)


def test_six_d_matches_column_flatten():
    r = mat_from_quat([0.9238795, 0.0, 0.3826834, 0.0])
    six = _six_d(r)
    expected = np.array([[r[0, 0], r[0, 1]],
                         [r[1, 0], r[1, 1]],
                         [r[2, 0], r[2, 1]]]).reshape(6)
    assert np.allclose(six, expected)


# ---------------------------------------------------------------------------
# Observation assembly
# ---------------------------------------------------------------------------

def _obs_kwargs():
    ident = np.zeros(4)
    ident[0] = 1.0
    return dict(
        ref_joint_pos=np.arange(29, dtype=float),
        ref_joint_vel=np.arange(29, dtype=float) + 100,
        ref_anchor_pos=np.array([1.0, 2.0, 3.0]),
        ref_anchor_quat=ident.copy(),
        robot_anchor_pos=np.zeros(3),
        robot_anchor_quat=ident.copy(),
        robot_body_pos=np.zeros((14, 3)),
        robot_body_quat=np.tile(ident, (14, 1)),
        base_lin_vel_b=np.array([7.0, 8.0, 9.0]),
        base_ang_vel_b=np.array([10.0, 11.0, 12.0]),
        robot_joint_pos_rel=np.arange(29, dtype=float) + 200,
        robot_joint_vel=np.arange(29, dtype=float) + 300,
        prev_action=np.arange(29, dtype=float) + 400,
    )


def test_build_obs_layout():
    obs = build_obs(**_obs_kwargs())
    assert obs.shape == (OBS_DIM,)
    assert np.allclose(obs[0:29], np.arange(29))
    assert np.allclose(obs[29:58], np.arange(29) + 100)
    assert np.allclose(obs[58:61], [1, 2, 3])
    assert np.allclose(obs[61:67], [1, 0, 0, 1, 0, 0])
    assert np.allclose(obs[67:109], 0.0)          # robot bodies at anchor
    # 14 robot body orientations, identity -> [1,0,0,1,0,0] each
    six = obs[109:193].reshape(14, 6)
    assert np.allclose(six, np.array([1, 0, 0, 1, 0, 0]))
    assert np.allclose(obs[193:196], [7, 8, 9])
    assert np.allclose(obs[196:199], [10, 11, 12])
    assert np.allclose(obs[199:228], np.arange(29) + 200)
    assert np.allclose(obs[228:257], np.arange(29) + 300)
    assert np.allclose(obs[257:286], np.arange(29) + 400)


def test_build_obs_anchor_relative_translation():
    kw = _obs_kwargs()
    # Robot anchor translated by [1, 0, 0]: motion anchor at [1,2,3]
    # -> relative position [0, 2, 3] (identity rotations).
    kw["robot_anchor_pos"] = np.array([1.0, 0.0, 0.0])
    obs = build_obs(**kw)
    assert np.allclose(obs[58:61], [0, 2, 3])
    # Robot bodies shift with the anchor too.
    assert np.allclose(obs[67:70], [-1, 0, 0])


def test_build_obs_nonfinite_rejected():
    kw = _obs_kwargs()
    kw["robot_joint_vel"][3] = np.nan
    with pytest.raises(RuntimeError, match="non-finite"):
        build_obs(**kw)


# ---------------------------------------------------------------------------
# Clip validation
# ---------------------------------------------------------------------------

def _write_clip(path, *, fps=50.0, steps=5, quat_unit=True):
    rng = np.random.default_rng(0)
    bq = rng.standard_normal((steps, 30, 4))
    if quat_unit:
        bq /= np.linalg.norm(bq, axis=-1, keepdims=True)
    np.savez(path,
             fps=np.array([fps], dtype=np.float32),
             joint_pos=np.zeros((steps, 29), dtype=np.float32),
             joint_vel=np.zeros((steps, 29), dtype=np.float32),
             body_pos_w=np.zeros((steps, 30, 3), dtype=np.float32),
             body_quat_w=bq.astype(np.float32))
    return str(path)


def test_load_clip_ok(tmp_path):
    clip = load_clip(_write_clip(tmp_path / "clip.npz"))
    assert clip["steps"] == 5
    assert clip["fps"] == 50.0
    assert clip["joint_pos"].shape == (5, 29)
    assert clip["body_quat_w"].shape == (5, 30, 4)


def test_load_clip_rejects_wrong_fps(tmp_path):
    with pytest.raises(ValueError, match="fps"):
        load_clip(_write_clip(tmp_path / "clip.npz", fps=30.0))


def test_load_clip_rejects_missing_key(tmp_path):
    path = tmp_path / "clip.npz"
    _write_clip(path)
    data = dict(np.load(path))
    del data["body_pos_w"]
    np.savez(path, **data)
    with pytest.raises(ValueError, match="missing key"):
        load_clip(str(path))


def test_load_clip_rejects_bad_shape(tmp_path):
    path = tmp_path / "clip.npz"
    _write_clip(path)
    data = dict(np.load(path))
    data["joint_pos"] = data["joint_pos"][:, :28]
    np.savez(path, **data)
    with pytest.raises(ValueError, match="joint arrays"):
        load_clip(str(path))


def test_load_clip_rejects_nonunit_quat(tmp_path):
    with pytest.raises(ValueError, match="unit norm"):
        load_clip(_write_clip(tmp_path / "clip.npz", quat_unit=False))


def test_load_clip_missing_file():
    with pytest.raises(FileNotFoundError):
        load_clip("/nonexistent/clip.npz")


def test_sha256_of(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"abc")
    assert sha256_of(str(p)) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")


def test_vision_geom_split_preserves_visual_groups():
    # RobotVisuals (RViz markers) selects mesh geoms at group 2; the
    # vision init's terrain-raycast group split must not clobber them
    # (startup crash "No visual mesh geoms in G1 model", 2027-01-02).
    src = (
        Path(__file__).resolve().parents[1]
        / "src/g1_sim/g1_sim/pmt_policy.py"
    ).read_text()
    assert "if int(model.geom_group[g]) >= 2:" in src
    assert "continue" in src


def test_anchor_root_pose_preserves_spawn():
    # Frame 0 must land exactly on the sim spawn pose (stand keyframe;
    # install_mars_scene returns None -- there is no pad raise), not on
    # absolute flat-ground clip coordinates.
    spawn = np.array([10.0, 20.0, 1.2])
    clip0 = np.array([1.0, 2.0, 0.8])
    ident = np.array([1.0, 0.0, 0.0, 0.0])
    pos, quat = _anchor_root_pose(clip0, ident, clip0, spawn, 0.0)
    np.testing.assert_allclose(pos, spawn)
    np.testing.assert_allclose(np.abs(quat), np.abs(ident))
    # Translation-only anchoring keeps relative clip motion.
    pos, _ = _anchor_root_pose(
        clip0 + [0.5, 0.5, 0.05], ident, clip0, spawn, 0.0)
    np.testing.assert_allclose(pos, spawn + [0.5, 0.5, 0.05])
    # Yaw anchoring rotates relative xy and the root orientation.
    pos, quat = _anchor_root_pose(
        clip0 + [1.0, 0.0, 0.0], ident, clip0, spawn, np.pi / 2)
    np.testing.assert_allclose(pos, spawn + [0.0, 1.0, 0.0], atol=1e-9)
    Rz = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(mat_from_quat(quat), Rz, atol=1e-9)


def test_anchor_root_pose_feet_dz():
    # Feet-clearance dz: z = clip_z + dz (xy/yaw unchanged); frame-0 root
    # z is clip_root0_z + dz, NOT the stand pelvis height.
    spawn = np.array([0.0, 0.0, 0.793])
    clip0 = np.array([4.2, -1.5, 0.76])
    ident = np.array([1.0, 0.0, 0.0, 0.0])
    pos, _ = _anchor_root_pose(clip0, ident, clip0, spawn, 0.0, dz=0.05)
    np.testing.assert_allclose(pos, [0.0, 0.0, 0.81])
    pos, _ = _anchor_root_pose(
        clip0 + [0.0, 0.0, 0.03], ident, clip0, spawn, 0.0, dz=0.05)
    np.testing.assert_allclose(pos, [0.0, 0.0, 0.84])


def test_anchored_ref_zero_phantom_error():
    # Regression (2027-01-02 laptop rerun still fell instantly after the
    # qpos-only anchor): the OBSERVATION reference must go through the
    # same rigid transform. A windowed clip starts metres from origin;
    # feeding its absolute anchor pos to build_obs reads as metres of
    # phantom tracking error -> saturated first action.
    clip_root0 = np.array([4.2, -1.5, 0.76])
    anchor_pos = np.array([4.32, -1.48, 1.04])
    yaw = 0.2
    anchor_quat = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
    spawn = np.array([0.0, 0.0, 0.793])
    yaw_off, dz = -yaw, 0.04
    ref_pos, ref_quat = _anchor_root_pose(
        anchor_pos, anchor_quat, clip_root0, spawn, yaw_off, dz=dz)
    kw = _obs_kwargs()
    kw.update(
        ref_anchor_pos=ref_pos, ref_anchor_quat=ref_quat,
        robot_anchor_pos=ref_pos.copy(), robot_anchor_quat=ref_quat.copy(),
        robot_body_pos=np.tile(ref_pos, (14, 1)),
        robot_body_quat=np.tile(ref_quat, (14, 1)))
    obs = build_obs(**kw)
    # Perfect tracking at frame 0: zero relative anchor error, identity ori.
    np.testing.assert_allclose(obs[58:61], 0.0, atol=1e-9)
    np.testing.assert_allclose(obs[61:67], [1, 0, 0, 1, 0, 0], atol=1e-9)
    # Contrast: the pre-fix absolute reference gave a >4 m phantom error.
    kw["ref_anchor_pos"] = anchor_pos
    kw["ref_anchor_quat"] = anchor_quat
    obs_bad = build_obs(**kw)
    assert np.linalg.norm(obs_bad[58:61]) > 1.0


def test_all_policy_ref_sites_anchored():
    # Source contract: every build_obs/_future_ref/tracking reference
    # anchor goes through _anchored_ref (teacher, vision, flat update,
    # future lookahead, tracking errors); no absolute clip anchor feeds
    # an observation any more.
    src = (
        Path(__file__).resolve().parents[1]
        / "src/g1_sim/g1_sim/pmt_policy.py"
    ).read_text()
    assert src.count("self._anchored_ref(") >= 5
    assert 'ref_anchor_pos=self.clip["body_pos_w"]' not in src


def test_vision_action_target_absolute_mjlab():
    # grafted_a was finetuned in mjlab's G1 tracking env: scale =
    # G1_ACTION_SCALE per joint, use_default_offset=True (verified in
    # mjlab src tasks/tracking/config/g1/env_cfgs.py). The residual
    # q_ref+a mapping (teacher contract) applied here threw the robot
    # on flat ground in 0.3 s (laptop diag 2027-01-02).
    from g1_sim.pmt_policy import vision_action_target
    default = np.full(29, 0.2)
    scale = np.full(29, 0.5)
    scale[25] = 0.075  # wrist pitch
    action = np.zeros(29)
    action[25] = 3.88  # the observed laptop action0 absmax (wrist pitch)
    tgt = vision_action_target(default, scale, action)
    np.testing.assert_allclose(tgt[25], 0.2 + 0.075 * 3.88)  # 0.49, not 3.88+
    np.testing.assert_allclose(tgt[0], 0.2)
    # Source contract: vision update uses the absolute mapping, teacher
    # keeps the residual one.
    src = (
        Path(__file__).resolve().parents[1]
        / "src/g1_sim/g1_sim/pmt_policy.py"
    ).read_text()
    vis = src.split("def _update_vision")[1].split("def _future_ref")[0]
    assert "vision_action_target(self._default, self._scale, action)" in vis
    assert "teacher_action_target" not in vis
    # mjlab reset increments the command frame before the first obs
    # (robot at frame s, command at s+1); the vision path must mirror
    # that phase instead of feeding frame 0.
    assert 'self._frame = 1 % self.clip["steps"]' in src


def test_freejoint_qvel_convention_mujoco():
    # MuJoCo free-joint qvel = [linear vel in WORLD frame, angular vel in
    # BODY frame] (empirically verified on mujoco 3.3.7 + 4.2.0 minimal
    # models; locomotion.py reads angular from +3:+6 likewise). The
    # adapter previously assumed [ang, lin] both body-local (decision-5
    # comment): spawn writes/reads cancelled in parity, but physics
    # integrated swapped vectors -- g1 root motion ran opposite the
    # reference from step 1 (trajectory compare, laptop 2026-12-09).
    src = (
        Path(__file__).resolve().parents[1]
        / "src/g1_sim/g1_sim/pmt_policy.py"
    ).read_text()
    assert '"base_ang_vel_b": data.qvel[base + 3:base + 6]' in src
    assert "root_R.T @ data.qvel[base:base + 3]" in src
    assert "qvel[bd:bd + 3] = _lv" in src
    assert "qvel[bd + 3:bd + 6] = R.T @ _av" in src


def test_geom_group_split_keeps_lidar_mask_working():
    # Construction-time group split must leave terrain in group 0:
    # MultiLidar raycasts with mask {0, 2} (lidar.py), so terrain=1
    # made every simulated LiDAR scan empty (adapter skipped all
    # scans; GLIM never produced aligned_points in viz runs).
    # vision_scan and the spawn terrain raycast select group 0 only;
    # robot-body geoms with group < 2 go to group 1. Sandbox raycast
    # check (menagerie stand): lidar hits 0/50 with terrain=1+mask{0,2},
    # 50/50 with terrain=0; vision 50/50 with mask{0} after the swap.
    src = (
        Path(__file__).resolve().parents[1]
        / "src/g1_sim/g1_sim/pmt_policy.py"
    ).read_text()
    assert "model.geom_group[g] = 1 if bname in robot_bodies else 0" in src
    assert src.count("geomgroup[0] = 1") == 2  # vision_scan + spawn terrain ray
    assert "geomgroup[1]" not in src
    tea = src.split("def _update_teacher")[1].split("def _update_vision")[0]
    assert "teacher_action_target(self.clip" in tea
