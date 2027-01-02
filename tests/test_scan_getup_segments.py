"""Tests for tools/whole_body_control/scan_getup_segments.py (numpy only).

Synthetic 50 fps clips in PMT schema (pelvis = body 0):
  * walk-only clip (pelvis z const 0.79) -> no segments
  * stand -> floor-sit (prone quat) -> stand -> get-up candidate detected,
    extraction yields schema-valid clip starting low / ending standing,
    recentered (pelvis xy0 == origin) and yaw-normalized (pelvis faces +x).
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
MOD_PATH = REPO / "tools" / "whole_body_control" / "scan_getup_segments.py"
spec = importlib.util.spec_from_file_location("scan_getup_segments", MOD_PATH)
sg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sg)

FPS = 50.0
NB, NJ = 30, 29
PRONE_Q = np.array([0.7071068, 0.0, 0.7071068, 0.0], dtype=np.float32)  # ant_z=-1
SIT_Q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


def make_clip(z_prof, q_prof):
    """z_prof/q_prof: callables t_sec -> (pelvis z, pelvis quat wxyz)."""
    T = int(z_prof.duration * FPS)
    t = np.arange(T) / FPS
    data = {
        "fps": np.array([FPS], dtype=np.float32),
        "joint_pos": np.zeros((T, NJ), dtype=np.float32),
        "joint_vel": np.zeros((T, NJ), dtype=np.float32),
        "body_pos_w": zeros_pos(T),
        "body_quat_w": _quats(T, q_prof, t),
        "body_lin_vel_w": np.zeros((T, NB, 3), dtype=np.float32),
        "body_ang_vel_w": np.zeros((T, NB, 3), dtype=np.float32),
    }
    data["body_pos_w"][:, sg.PELVIS, 2] = [z_prof(tt) for tt in t]
    # slow forward drift so recentering/yaw logic has something to undo
    data["body_pos_w"][:, sg.PELVIS, 0] = 0.1 * t
    data["body_pos_w"][:, sg.PELVIS, 1] = 0.05 * t
    data["body_lin_vel_w"][:, sg.PELVIS, 0] = 0.1
    data["body_lin_vel_w"][:, sg.PELVIS, 1] = 0.05
    return {k: v.astype(np.float32) for k, v in data.items()}


def zeros_pos(T):
    return np.zeros((T, NB, 3), dtype=np.float32)


def _quats(T, q_prof, t):
    q = np.tile(SIT_Q, (T, NB, 1)).astype(np.float32)
    for i, tt in enumerate(t):
        q[i, sg.PELVIS] = q_prof(tt)
    return q


def smoothstep(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


class Prof:
    def __init__(self, dur, fn):
        self.duration = dur
        self.fn = fn

    def __call__(self, t):
        return self.fn(t)


def walk_clip():
    return make_clip(Prof(6.0, lambda t: 0.79), lambda t: SIT_Q)


def getup_clip():
    def z(t):
        if t < 2.0:
            return 0.79
        if t < 3.0:
            return 0.79 - (0.79 - 0.15) * smoothstep((t - 2.0) / 1.0)
        if t < 5.0:
            return 0.15
        if t < 7.0:
            return 0.15 + (0.79 - 0.15) * smoothstep((t - 5.0) / 2.0)
        return 0.79

    def q(t):
        # prone while on the floor (3..5 s), sit-upright otherwise; blend by z
        return PRONE_Q if 2.8 < t < 5.2 else SIT_Q

    return make_clip(Prof(10.0, z), q)


def test_walk_clip_has_no_segments():
    segs = sg.find_segments(walk_clip())
    assert segs == []


def test_getup_segment_detected():
    segs = sg.find_segments(getup_clip())
    ups = [s for s in segs if s["kind"] == "up"]
    assert len(ups) == 1
    s = ups[0]
    # descent ends ~3.0 s (pad 0.25 back), stand reached ~7.0 s (+1.0 tail)
    assert 2.4 <= s["i0"] / FPS <= 3.2
    assert 7.2 <= s["i1"] / FPS <= 7.6
    assert s["down_class"] == "prone"


def test_extract_schema_and_recentering():
    data = getup_clip()
    seg = [s for s in sg.find_segments(data) if s["kind"] == "up"][0]
    out = sg.extract_segment(data, seg["i0"], seg["i1"])
    assert set(out.keys()) == set(sg.CORE_KEYS)
    for k in sg.CORE_KEYS:
        assert out[k].dtype == np.float32, k
    T = seg["i1"] - seg["i0"]
    assert out["joint_pos"].shape == (T, NJ)
    assert out["body_pos_w"].shape == (T, NB, 3)
    z = out["body_pos_w"][:, sg.PELVIS, 2]
    # pad includes the descent tail: clip starts mid-descent, reaches floor pose quickly
    assert z[0] < 0.65 and z[: int(FPS)].min() < 0.2 and z[-1] > 0.65
    xy0 = out["body_pos_w"][0, sg.PELVIS, :2]
    assert np.allclose(xy0, 0.0, atol=1e-5)
    # yaw-normalized: pelvis forward axis at frame 0 == +x (R[0,0]~1, R[1,0]~0)
    q = out["body_quat_w"][0, sg.PELVIS].astype(float)
    w, x, y, zz = q
    assert abs((1.0 - 2.0 * (y * y + zz * zz)) - 1.0) < 1e-4
    assert abs(2.0 * (x * y + w * zz)) < 1e-4
    # quats stay unit-norm after rotation
    n = np.linalg.norm(out["body_quat_w"], axis=-1)
    assert np.allclose(n, 1.0, atol=1e-4)


def test_classify_down():
    assert sg.classify_down(PRONE_Q) == "prone"
    supine_q = np.array([0.7071068, 0.0, -0.7071068, 0.0], dtype=np.float32)
    assert sg.classify_down(supine_q) == "supine"
    assert sg.classify_down(SIT_Q) == "sit/kneel"


def test_cli_scan(tmp_path):
    clip = getup_clip()
    p = tmp_path / "synth.npz"
    np.savez(p, **clip)
    assert sg.main(["scan", str(p)]) == 0


def test_class_slug():
    assert sg.class_slug("sit/kneel") == "sit-kneel"
    assert sg.class_slug("prone") == "prone"


def test_cli_auto_sitkneel_filename_has_no_slash(tmp_path):
    # Regression (laptop run): down-class "sit/kneel" in the output
    # filename used to become a path separator and crash extraction.
    def z(t):
        if t < 2.0:
            return 0.79
        if t < 3.0:
            return 0.79 - (0.79 - 0.15) * smoothstep((t - 2.0) / 1.0)
        if t < 5.0:
            return 0.15
        if t < 7.0:
            return 0.15 + (0.79 - 0.15) * smoothstep((t - 5.0) / 2.0)
        return 0.79

    clip = make_clip(Prof(10.0, z), lambda t: SIT_Q)  # upright quat while low
    segs = sg.find_segments(clip)
    assert [s["down_class"] for s in segs if s["kind"] == "up"] == ["sit/kneel"]
    src = tmp_path / "sit.npz"
    np.savez(src, **clip)
    outdir = tmp_path / "out"
    assert sg.main(["auto", str(src), "--out", str(outdir)]) == 0
    names = [q.name for q in outdir.glob("*.npz")]
    assert len(names) == 1 and "sit-kneel" in names[0]
