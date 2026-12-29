"""Pure-numpy metric kernels for the D3 whole-body measurement report.

Every metric compares the COMMAND REFERENCE against the robot state --
never against ground truth (binding honesty rule from the phase plan,
``docs/whole_body_control/whole-body-control-phase.md`` D3 section).

Metric families (aligned with the paper's reported families where our
data allows, WITHOUT any cross-number comparison):

- joint tracking error        (mean / max-step-mean / final, rad)
- root (anchor) position      (XY drift + Z, m)
- root heading                (wrapped yaw error, rad)
- root linear velocity        (m/s)
- body skeleton shape         (mjlab relative-frame convention, m)
- foot slide                  (robot foot speed during reference stance)
- contact timing deviation    (stance mismatch rate + best lag, steps)

Foot contact is a KINEMATIC STANCE PROXY (horizontal speed below
``STANCE_SPEED_MPS``), not measured contact forces - stated in every
report's caveats.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

STANCE_SPEED_MPS = 0.25
LAG_SEARCH_STEPS = 10

REQUIRED_PARAMETERS = (
    "engine",
    "task",
    "checkpoint",
    "motion_clip",
    "control_rate_hz",
    "sim_dt_s",
    "decimation",
    "num_envs",
    "steps",
    "duration_s",
    "sampling",
    "gains",
    "caveats",
)


def quat_yaw(q: np.ndarray) -> np.ndarray:
    """Yaw (rad) from wxyz quaternions (last axis size 4), ZYX convention."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap_angle(a: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle(s) to (-pi, pi]."""
    return np.arctan2(np.sin(a), np.cos(a))


def error_stats(per_step: np.ndarray) -> dict[str, float]:
    """Per-step, env-averaged error series ``(T,)`` -> summary stats."""
    per_step = np.asarray(per_step, dtype=np.float64)
    if per_step.ndim != 1 or per_step.size == 0:
        raise ValueError(f"expected non-empty (T,) series, got {per_step.shape}")
    return {
        "mean": float(per_step.mean()),
        "max_step_mean": float(per_step.max()),
        "final_step_mean": float(per_step[-1]),
    }


def per_env_stats(err: np.ndarray) -> dict[str, float]:
    """Per-env errors ``(T, N)`` -> stats of the env-averaged series."""
    err = np.asarray(err, dtype=np.float64)
    if err.ndim != 2:
        raise ValueError(f"expected (T, N) errors, got {err.shape}")
    return error_stats(err.mean(axis=1))


def heading_error_stats(
    ref_quat: np.ndarray, rob_quat: np.ndarray
) -> dict[str, float]:
    """Anchor wxyz quats ``(T, N, 4)`` -> wrapped yaw-error stats (rad)."""
    ref_quat = np.asarray(ref_quat, dtype=np.float64)
    rob_quat = np.asarray(rob_quat, dtype=np.float64)
    if ref_quat.shape != rob_quat.shape or ref_quat.shape[-1] != 4:
        raise ValueError(f"bad quat shapes {ref_quat.shape} vs {rob_quat.shape}")
    dyaw = wrap_angle(quat_yaw(rob_quat) - quat_yaw(ref_quat))
    return error_stats(np.abs(dyaw).mean(axis=1))


def foot_speed_xy(vel: np.ndarray) -> np.ndarray:
    """World foot velocities ``(T, N, F, 3)`` -> horizontal speed ``(T, N, F)``."""
    vel = np.asarray(vel, dtype=np.float64)
    if vel.shape[-1] != 3:
        raise ValueError(f"expected (..., 3) velocities, got {vel.shape}")
    return np.linalg.norm(vel[..., :2], axis=-1)


def stance_mask(speed_xy: np.ndarray, thr: float = STANCE_SPEED_MPS) -> np.ndarray:
    """Kinematic stance proxy: horizontal foot speed below threshold."""
    return np.asarray(speed_xy, dtype=np.float64) < thr


def foot_slide_stats(
    ref_speed_xy: np.ndarray,
    rob_speed_xy: np.ndarray,
    ref_stance: np.ndarray,
) -> dict[str, Any]:
    """Robot foot speed while the REFERENCE says the foot is planted.

    ``*_speed_xy``: ``(T, N, F)``; ``ref_stance``: ``(T, N, F)`` bool.
    Returns per-foot mean slide speed (m/s) and the mean over feet.
    """
    ref_speed_xy = np.asarray(ref_speed_xy, dtype=np.float64)
    rob_speed_xy = np.asarray(rob_speed_xy, dtype=np.float64)
    ref_stance = np.asarray(ref_stance, dtype=bool)
    if not (ref_speed_xy.shape == rob_speed_xy.shape == ref_stance.shape):
        raise ValueError("shape mismatch among slide inputs")
    per_foot: list[float] = []
    for f in range(ref_speed_xy.shape[-1]):
        m = ref_stance[..., f]
        per_foot.append(
            float(rob_speed_xy[..., f][m].mean()) if m.any() else float("nan")
        )
    valid = [v for v in per_foot if not math.isnan(v)]
    return {
        "per_foot_mps": per_foot,
        "mean_mps": float(np.mean(valid)) if valid else float("nan"),
        "stance_fraction": float(ref_stance.mean()),
    }


def contact_timing_stats(
    ref_stance: np.ndarray, rob_stance: np.ndarray
) -> dict[str, Any]:
    """Binary stance masks ``(T, N, F)`` -> mismatch rate + best lag.

    ``best_lag_steps > 0`` means the robot's stance events occur LATER
    than the reference's (robot lags), searched over
    ``[-LAG_SEARCH_STEPS, +LAG_SEARCH_STEPS]`` on the duty-cycle signals.
    """
    ref_stance = np.asarray(ref_stance, dtype=bool)
    rob_stance = np.asarray(rob_stance, dtype=bool)
    if ref_stance.shape != rob_stance.shape:
        raise ValueError("stance shape mismatch")
    mismatch = float((ref_stance != rob_stance).mean())
    ref_sig = ref_stance.mean(axis=(1, 2))
    rob_sig = rob_stance.mean(axis=(1, 2))
    best_lag, best_corr = 0, 0.0
    t = ref_sig.size
    for lag in range(-LAG_SEARCH_STEPS, LAG_SEARCH_STEPS + 1):
        if lag >= 0:
            a, b = ref_sig[: t - lag], rob_sig[lag:]
        else:
            a, b = ref_sig[-lag:], rob_sig[: t + lag]
        if a.size < 8 or float(a.std()) == 0.0 or float(b.std()) == 0.0:
            continue
        corr = float(np.corrcoef(a, b)[0, 1])
        if math.isnan(corr):
            continue
        if corr > best_corr:
            best_corr, best_lag = corr, lag
    return {
        "stance_mismatch_rate": mismatch,
        "best_lag_steps": int(best_lag),
        "lag_corr": float(best_corr),
    }


def build_report(parameters: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    """Assemble the D3 JSON report, enforcing the honesty parameter set."""
    missing = [k for k in REQUIRED_PARAMETERS if k not in parameters]
    if missing:
        raise ValueError(f"report parameters missing required keys: {missing}")
    if not parameters["caveats"]:
        raise ValueError("report parameters must carry at least one caveat")
    gains = parameters.get("gains")
    if not isinstance(gains, dict) or not gains or "unavailable" in gains:
        raise ValueError(
            "report parameters must carry real per-joint gains "
            "(kp/kd from the MJCF) - fix extraction instead of reporting"
        )
    return {
        "tool": "whole_body_diagnostics.mjlab_tracking_report",
        "schema_version": 1,
        "parameters": parameters,
        "metrics": metrics,
    }
