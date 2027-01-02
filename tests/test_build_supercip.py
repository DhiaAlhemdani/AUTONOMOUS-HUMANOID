"""Supercip builder tests (synthetic clips, numpy only)."""
import importlib.util
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "whole_body_control"))
spec = importlib.util.spec_from_file_location(
    "build_supercip",
    ROOT / "tools" / "whole_body_control" / "build_supercip.py",
)
bs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bs)


def make_clip(path, T, seed):
    rng = np.random.default_rng(seed)
    np.savez(
        path,
        joint_pos=rng.normal(size=(T, 29)).astype(np.float32),
        joint_vel=rng.normal(size=(T, 29)).astype(np.float32),
        body_pos_w=rng.normal(size=(T, 30, 3)).astype(np.float32),
        body_quat_w=rng.normal(size=(T, 30, 4)).astype(np.float32),
        body_lin_vel_w=rng.normal(size=(T, 30, 3)).astype(np.float32),
        body_ang_vel_w=rng.normal(size=(T, 30, 3)).astype(np.float32),
        fps=np.array([50.0], dtype=np.float32),
    )
    return path


def test_supercip_offsets_padding_and_content(tmp_path):
    c1 = make_clip(tmp_path / "c1.npz", 10, 0)
    c2 = make_clip(tmp_path / "c2.npz", 7, 1)
    out = tmp_path / "supercip.npz"
    offsets = bs.build_supercip([str(c1), str(c2)], 12, str(out))
    assert offsets == [0, 12]
    d = np.load(out)
    assert d["joint_pos"].shape == (24, 29)
    d1, d2 = np.load(c1), np.load(c2)
    # real frames intact
    assert np.array_equal(d["joint_pos"][:10], d1["joint_pos"])
    assert np.array_equal(d["joint_pos"][12:19], d2["joint_pos"])
    # held padding repeats last frame (all keys)
    assert np.array_equal(d["joint_pos"][10:12], np.repeat(d1["joint_pos"][-1:], 2, axis=0))
    assert np.array_equal(d["body_pos_w"][19:24], np.repeat(d2["body_pos_w"][-1:], 5, axis=0))
    # sidecar offsets file
    assert (tmp_path / "supercip.npz.offsets.txt").read_text() == "0,12"


def test_supercip_rejects_overlong_clip(tmp_path):
    c1 = make_clip(tmp_path / "c1.npz", 10, 0)
    with pytest.raises(ValueError, match="seg_frames"):
        bs.build_supercip([str(c1)], 5, str(tmp_path / "s.npz"))
