"""Unit tests for the teacher (TransformerActorCritic) adapter path.

Run:  python3 -m pytest tests/test_pmt_teacher.py

Covers the clip-side teacher windows (command window / anchor-delta window /
SONIC future window), the Isaac-faithful history ring, the projected-gravity
helper, the 7-key clip extension, and the six-input ONNX feed assembly —
everything that can be verified without a real checkpoint or MuJoCo scene.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "g1_sim"))

from g1_sim.pmt_policy import (  # noqa: E402
    ACT_DIM,
    BFS_BODIES,
    OBS_DIM,
    TEACHER_CMD_LEN,
    TEACHER_HIST,
    TEACHER_INPUT_DIMS,
    _FLAT_SLICES,
    _POLICY_TERMS,
    _TeacherHistory,
    _projected_gravity,
    _teacher_windows,
    _zero_teacher_record,
    build_teacher_feed,
    load_clip,
    teacher_action_target,
    mat_from_quat,
)

ANCHOR_I = BFS_BODIES.index("torso_link")  # 9; anchor = torso_link (PMT cfg)


def _write_clip7(path, *, fps=50.0, steps=60):
    """Synthetic clip: anchor translates +x at 0.5 m/s, yaw rate 0.1 rad/s."""
    t = np.arange(steps, dtype=np.float64)
    pos = np.zeros((steps, 30, 3))
    pos[:, ANCHOR_I, 0] = 0.01 * t          # 0.5 m/s at 50 fps
    pos[:, ANCHOR_I, 2] = 1.0
    pos[:, :, 2] += 1.0
    quat = np.zeros((steps, 30, 4))
    quat[..., 0] = 1.0                       # identity everywhere
    lin = np.zeros((steps, 30, 3))
    lin[:, ANCHOR_I, 0] = 0.5
    ang = np.zeros((steps, 30, 3))
    ang[:, ANCHOR_I, 2] = 0.1
    jp = np.tile(np.arange(29, dtype=np.float64), (steps, 1)) + t[:, None] * 0.001
    jv = np.full((steps, 29), 0.01)
    np.savez(
        path,
        fps=np.array([fps], dtype=np.float32),
        joint_pos=jp.astype(np.float32),
        joint_vel=jv.astype(np.float32),
        body_pos_w=pos.astype(np.float32),
        body_quat_w=quat.astype(np.float32),
        body_lin_vel_w=lin.astype(np.float32),
        body_ang_vel_w=ang.astype(np.float32),
    )
    return str(path)


# ---------------------------------------------------------------------------
# load_clip: 7-key extension
# ---------------------------------------------------------------------------

def test_load_clip_seven_keys(tmp_path):
    clip = load_clip(_write_clip7(tmp_path / "c.npz"))
    assert clip["body_lin_vel_w"].shape == (60, 30, 3)
    assert clip["body_ang_vel_w"].shape == (60, 30, 3)
    assert np.isfinite(clip["body_lin_vel_w"]).all()


def test_load_clip_five_keys_keeps_flat_contract(tmp_path):
    rng = np.random.default_rng(0)
    bq = rng.standard_normal((5, 30, 4))
    bq /= np.linalg.norm(bq, axis=-1, keepdims=True)
    np.savez(
        tmp_path / "flat.npz",
        fps=np.array([50.0], dtype=np.float32),
        joint_pos=np.zeros((5, 29), dtype=np.float32),
        joint_vel=np.zeros((5, 29), dtype=np.float32),
        body_pos_w=np.zeros((5, 30, 3), dtype=np.float32),
        body_quat_w=bq.astype(np.float32),
    )
    clip = load_clip(str(tmp_path / "flat.npz"))
    assert clip["body_lin_vel_w"] is None
    assert clip["body_ang_vel_w"] is None


def test_load_clip_rejects_bad_velocity_shape(tmp_path):
    path = _write_clip7(tmp_path / "c.npz")
    data = dict(np.load(path))
    data["body_lin_vel_w"] = np.zeros((60, 29, 3))  # wrong body count
    np.savez(tmp_path / "bad.npz", **data)
    with pytest.raises(ValueError, match="body_lin_vel_w"):
        load_clip(str(tmp_path / "bad.npz"))


# ---------------------------------------------------------------------------
# projected gravity (Isaac asset.data.projected_gravity_b)
# ---------------------------------------------------------------------------

def test_projected_gravity_identity():
    g = _projected_gravity(np.array([1.0, 0.0, 0.0, 0.0]))
    np.testing.assert_allclose(g, [0.0, 0.0, -1.0], atol=1e-12)


def test_projected_gravity_pitch():
    # +90 deg pitch about y: base z-axis points +x world -> gravity in base
    # frame is -x... R(pitch+90)^T @ [0,0,-1].
    half = np.pi / 4
    q = np.array([np.cos(half), 0.0, np.sin(half), 0.0])
    g = _projected_gravity(q)
    np.testing.assert_allclose(g, [1.0, 0.0, 0.0], atol=1e-9)


def test_projected_gravity_yaw_invariant():
    half = np.pi / 4
    q = np.array([np.cos(half), 0.0, 0.0, np.sin(half)])
    g = _projected_gravity(q)
    np.testing.assert_allclose(g, [0.0, 0.0, -1.0], atol=1e-9)


# ---------------------------------------------------------------------------
# Teacher windows (mirror MultiMotionCommandV2)
# ---------------------------------------------------------------------------

def test_teacher_windows_shapes(tmp_path):
    clip = load_clip(_write_clip7(tmp_path / "c.npz"))
    cmd, delta, sonic = _teacher_windows(clip, 20, ANCHOR_I)
    assert cmd.shape == (TEACHER_CMD_LEN, 38)
    assert delta.shape == (TEACHER_CMD_LEN, 3)
    assert sonic.shape == (580,)


def test_teacher_windows_values(tmp_path):
    clip = load_clip(_write_clip7(tmp_path / "c.npz"))
    frame = 20
    cmd, delta, sonic = _teacher_windows(clip, frame, ANCHOR_I)
    # identity anchor quat: velocities stay world-frame, gravity = -z
    n = TEACHER_CMD_LEN
    np.testing.assert_allclose(cmd[:, 0:3], np.tile([0.5, 0.0, 0.0], (n, 1)), atol=1e-6)
    np.testing.assert_allclose(cmd[:, 3:6], np.tile([0.0, 0.0, 0.1], (n, 1)), atol=1e-6)
    np.testing.assert_allclose(cmd[:, 6:9], np.tile([0.0, 0.0, -1.0], (n, 1)), atol=1e-6)
    # q_ref rows follow the clamped window indices
    idx = np.clip(frame + np.arange(-10, 11), 0, clip["steps"] - 1)
    np.testing.assert_allclose(cmd[:, 9:38], clip["joint_pos"][idx], atol=1e-6)
    # delta = p_k - p_center (identity rotation), 0.01 m per frame in x
    expected = 0.01 * (idx - frame)
    np.testing.assert_allclose(delta[:, 0], expected, atol=1e-6)
    np.testing.assert_allclose(delta[:, 1:], 0.0, atol=1e-9)
    # SONIC future window: t+0, t+5, ..., t+45 clamped to steps-1
    sidx = np.clip(frame + np.arange(10) * 5, 0, clip["steps"] - 1)
    want = np.concatenate(
        [clip["joint_pos"][sidx], clip["joint_vel"][sidx]], axis=-1
    ).reshape(-1)
    np.testing.assert_allclose(sonic, want, atol=1e-6)


def test_teacher_windows_clamp_at_clip_start(tmp_path):
    clip = load_clip(_write_clip7(tmp_path / "c.npz"))
    cmd, delta, _ = _teacher_windows(clip, 3, ANCHOR_I)
    # frames before 0 clamp to 0 -> delta flattens at the start
    assert delta[0, 0] == pytest.approx(0.01 * (0 - 3))
    np.testing.assert_allclose(cmd[:, 0:3], np.tile([0.5, 0.0, 0.0], (TEACHER_CMD_LEN, 1)), atol=1e-6)


def test_teacher_windows_clamp_at_clip_end(tmp_path):
    clip = load_clip(_write_clip7(tmp_path / "c.npz"))
    _, delta, sonic = _teacher_windows(clip, 58, ANCHOR_I)
    # window tail clamps to frame 59
    assert delta[-1, 0] == pytest.approx(0.01 * (59 - 58))
    # SONIC tail clamps too (58+45=103 -> 59)
    assert sonic.reshape(10, 58)[-1, 0] == pytest.approx(
        clip["joint_pos"][59, 0])


# ---------------------------------------------------------------------------
# History ring (Isaac CircularBuffer semantics)
# ---------------------------------------------------------------------------

def _rec(v):
    return {"flat": np.full(OBS_DIM, v), "g": np.full(3, v),
            "cmd": np.full((21, 38), v), "delta": np.full((21, 3), v),
            "sonic": np.full(580, v)}


def test_history_ring_first_push_backfills_like_isaac():
    # Isaac CircularBuffer: reset zeroes + arms backfill; the first append
    # replicates that observation across the whole window (never zeros).
    hist = _TeacherHistory()
    assert all(np.all(r["flat"] == 0) for r in hist.frames())  # pre-push only
    hist.push(_rec(1.0))
    frames = hist.frames()
    assert len(frames) == TEACHER_HIST
    assert all(np.all(r["flat"] == 1.0) for r in frames)       # backfilled


def test_history_ring_slides_oldest_first_after_backfill():
    hist = _TeacherHistory()
    hist.push(_rec(1.0))                    # backfill: [1 x10]
    hist.push(_rec(2.0))                    # [1 x9, 2]
    frames = hist.frames()
    assert np.all(frames[0]["flat"] == 1.0)
    assert np.all(frames[-1]["flat"] == 2.0)
    for i in range(3, 13):                  # push until 1 slides out
        hist.push(_rec(float(i)))
    frames = hist.frames()
    assert len(frames) == TEACHER_HIST
    assert np.all(frames[0]["flat"] == 3.0)  # oldest kept is3
    assert np.all(frames[-1]["flat"] == 12.0)


def test_history_ring_single_push_feed_is_fully_backfilled():
    # After the first push Isaac's window is [x0 x10]: every history slot
    # (oldest command frame through newest actions) must carry that record.
    hist = _TeacherHistory()
    hist.push(_rec(7.0))
    feed = build_teacher_feed(hist.frames())
    policy = feed["policy"][0].astype(np.float64)
    assert policy[0] == 7.0            # oldest command frame = x0 (backfill)
    assert policy[580] == 7.0          # robot_motion = SONIC window
    assert policy[-1] == 7.0           # newest actions frame
    ph = feed["proprio_history"][0]
    assert np.all(ph == 7.0)           # whole proprio history backfilled too


# ---------------------------------------------------------------------------
# Feed assembly
# ---------------------------------------------------------------------------

def _synthetic_records(n=TEACHER_HIST):
    recs = []
    for i in range(n):
        flat = np.arange(OBS_DIM, dtype=np.float64) + 1000.0 * i
        recs.append({
            "flat": flat,
            "g": np.array([i, 0.0, -1.0]),
            "cmd": np.full((21, 38), i, dtype=np.float64),
            "delta": np.full((21, 3), i, dtype=np.float64),
            "sonic": np.arange(580, dtype=np.float64) + 10000.0 * i,
        })
    return recs


def test_policy_term_dims_sum_to_3440():
    total = 0
    for name, hist in _POLICY_TERMS:
        if name == "robot_motion":
            total += 580
        else:
            total += hist * (
                _FLAT_SLICES[name].stop - _FLAT_SLICES[name].start)
    assert total == TEACHER_INPUT_DIMS["policy"][1] == 3440


def test_build_teacher_feed_dims_and_dtype():
    feed = build_teacher_feed(_synthetic_records())
    assert set(feed) == set(TEACHER_INPUT_DIMS)
    for name, shape in TEACHER_INPUT_DIMS.items():
        assert feed[name].shape == shape, name
        assert feed[name].dtype == np.float32, name
        assert np.isfinite(feed[name]).all(), name


def test_build_teacher_feed_policy_layout():
    recs = _synthetic_records()
    feed = build_teacher_feed(recs)
    policy = feed["policy"][0].astype(np.float64)
    flats = np.stack([r["flat"] for r in recs])
    # command term: 10 frames x 58, time-major (oldest first)
    np.testing.assert_allclose(policy[0:58], flats[0, 0:58])
    np.testing.assert_allclose(policy[58:116], flats[1, 0:58])
    np.testing.assert_allclose(policy[522:580], flats[9, 0:58])
    # robot_motion term: current SONIC window only (hist=1)
    np.testing.assert_allclose(policy[580:1160], recs[-1]["sonic"])
    # anchor_pos term starts at 1160
    np.testing.assert_allclose(policy[1160:1190], flats[:, 58:61].reshape(-1))
    # actions term is last: 10 x 29 of flat[257:286]
    np.testing.assert_allclose(policy[3150:3440],
                               flats[:, 257:286].reshape(-1))


def test_build_teacher_feed_proprio_and_history():
    recs = _synthetic_records()
    feed = build_teacher_feed(recs)
    cur = recs[-1]
    proprio = feed["proprio"][0].astype(np.float64)
    want = np.concatenate([cur["g"], cur["flat"][196:199],
                           cur["flat"][199:228], cur["flat"][228:257],
                           cur["flat"][257:286]])
    np.testing.assert_allclose(proprio, want)
    hist = feed["proprio_history"][0].astype(np.float64)
    assert hist.shape == (10, 93)
    # oldest record first
    r0 = recs[0]
    np.testing.assert_allclose(
        hist[0],
        np.concatenate([r0["g"], r0["flat"][196:199], r0["flat"][199:228],
                        r0["flat"][228:257], r0["flat"][257:286]]))


def test_build_teacher_feed_windows_and_anchor_pose():
    recs = _synthetic_records()
    feed = build_teacher_feed(recs)
    np.testing.assert_allclose(
        feed["command_window"][0].astype(np.float64), recs[-1]["cmd"])
    np.testing.assert_allclose(
        feed["motion_anchor_delta_window"][0].astype(np.float64),
        recs[-1]["delta"])
    cur = recs[-1]["flat"]
    np.testing.assert_allclose(
        feed["anchor_body_pose"][0].astype(np.float64),
        np.concatenate([cur[67:109], cur[109:193]]))


def test_build_teacher_feed_rejects_short_history():
    with pytest.raises(RuntimeError, match="history"):
        build_teacher_feed(_synthetic_records(5))


def test_teacher_action_target_is_residual():
    ref = np.arange(ACT_DIM, dtype=float) * 0.01
    act = np.full(ACT_DIM, 0.5)
    t = teacher_action_target(ref, act)
    np.testing.assert_allclose(t, ref + act)      # q_ref + a, scale 1.0
    assert t.shape == (ACT_DIM,)


def test_teacher_action_target_rejects_bad_shapes():
    with pytest.raises(ValueError, match="shape"):
        teacher_action_target(np.zeros(3), np.zeros(ACT_DIM))
    with pytest.raises(RuntimeError, match="non-finite"):
        teacher_action_target(np.zeros(ACT_DIM),
                              np.full(ACT_DIM, np.nan))
