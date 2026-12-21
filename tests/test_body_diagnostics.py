"""Pure-numpy tests for the D3 whole-body diagnostics metric kernels.

Run:  python3 -m pytest tests/test_body_diagnostics.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "whole_body_diagnostics"
sys.path.insert(0, str(TOOLS))

import metrics as M  # noqa: E402


def _yaw_quat(yaw: float) -> np.ndarray:
    """wxyz quaternion for a pure z-rotation."""
    return np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)])


def test_quat_yaw_basic():
    assert M.quat_yaw(_yaw_quat(0.0)) == pytest.approx(0.0)
    assert M.quat_yaw(_yaw_quat(np.pi / 2)) == pytest.approx(np.pi / 2)
    # atan2 range is (-pi, pi]: 350 deg comes back as -10 deg (same angle).
    q = _yaw_quat(np.deg2rad(350.0))
    assert np.rad2deg(M.quat_yaw(q)) == pytest.approx(-10.0)


def test_heading_error_wraps():
    # 350 deg vs 10 deg must be 20 deg, not 340 deg.
    ref = np.broadcast_to(_yaw_quat(np.deg2rad(350.0)), (4, 1, 4)).copy()
    rob = np.broadcast_to(_yaw_quat(np.deg2rad(10.0)), (4, 1, 4)).copy()
    stats = M.heading_error_stats(ref, rob)
    assert stats["mean"] == pytest.approx(np.deg2rad(20.0), abs=1e-9)
    assert stats["max_step_mean"] == pytest.approx(np.deg2rad(20.0), abs=1e-9)


def test_error_stats():
    series = np.array([1.0, 2.0, 3.0, 0.5])
    stats = M.error_stats(series)
    assert stats["mean"] == pytest.approx(1.625)
    assert stats["max_step_mean"] == pytest.approx(3.0)
    assert stats["final_step_mean"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        M.error_stats(np.array([]))


def test_per_env_stats_matches_manual_mean():
    err = np.array([[1.0, 3.0], [2.0, 4.0], [0.0, 0.0]])  # (3, 2)
    stats = M.per_env_stats(err)
    step_means = err.mean(axis=1)  # [2.0, 3.0, 0.0]
    assert stats["mean"] == pytest.approx(step_means.mean())
    assert stats["max_step_mean"] == pytest.approx(3.0)


def test_stance_mask_and_slide():
    # (T=6, N=1, F=1): ref foot planted (speed 0), robot sliding at 1 m/s.
    ref_speed = np.zeros((6, 1, 1))
    rob_speed = np.ones((6, 1, 1))
    ref_stance = M.stance_mask(ref_speed)
    assert ref_stance.all()
    slide = M.foot_slide_stats(ref_speed, rob_speed, ref_stance)
    assert slide["mean_mps"] == pytest.approx(1.0)
    assert slide["stance_fraction"] == pytest.approx(1.0)

    # Ref swinging (speed 2) -> no stance window -> NaN mean over feet.
    swing = M.stance_mask(np.full((6, 1, 1), 2.0))
    slide2 = M.foot_slide_stats(np.full((6, 1, 1), 2.0), rob_speed, swing)
    assert np.isnan(slide2["mean_mps"])
    assert slide2["stance_fraction"] == pytest.approx(0.0)


def test_contact_timing_recovers_lag():
    # Square-wave stance duty cycle, robot delayed by 5 steps.
    t = np.arange(200)
    ref_cycle = ((t % 40) < 20).astype(bool)  # 5 Hz-ish stance/swing
    ref = np.broadcast_to(ref_cycle[:, None, None], (200, 2, 2)).copy()
    lag = 5
    rob = np.roll(ref, lag, axis=0)  # robot stance occurs LATER
    rob[:lag] = ref[:lag]  # clean edge: no wrap-around artifact
    stats = M.contact_timing_stats(ref, rob)
    assert stats["best_lag_steps"] == lag
    assert stats["lag_corr"] > 0.9
    assert 0.0 < stats["stance_mismatch_rate"] < 0.5

    # Identical signals -> lag 0, zero mismatch.
    same = M.contact_timing_stats(ref, ref.copy())
    assert same["best_lag_steps"] == 0
    assert same["stance_mismatch_rate"] == pytest.approx(0.0)


def test_build_report_enforces_honesty_params():
    good_params = {k: "x" for k in M.REQUIRED_PARAMETERS}
    good_params["caveats"] = ["single run - re-measure before reusing"]
    good_params["gains"] = {
        "left_hip_pitch_joint": {"kp_gainprm0": 10.0, "kd_dampingprm0": 1.0}
    }
    report = M.build_report(good_params, {"joint": 1})
    assert report["schema_version"] == 1
    assert report["tool"].endswith("mjlab_tracking_report")
    assert report["metrics"] == {"joint": 1}

    bad = dict(good_params)
    del bad["gains"]
    with pytest.raises(ValueError, match="gains"):
        M.build_report(bad, {})

    no_caveat = dict(good_params)
    no_caveat["caveats"] = []
    with pytest.raises(ValueError, match="caveat"):
        M.build_report(no_caveat, {})

    bad_gains = dict(good_params)
    bad_gains["gains"] = {"unavailable": {"error": "nope"}}
    with pytest.raises(ValueError, match="gains"):
        M.build_report(bad_gains, {})


def test_foot_speed_xy():
    vel = np.zeros((3, 1, 2, 3))
    vel[..., 0] = 3.0  # x = 3
    vel[..., 1] = 4.0  # y = 4 -> speed 5
    speed = M.foot_speed_xy(vel)
    assert speed.shape == (3, 1, 2)
    assert np.allclose(speed, 5.0)
