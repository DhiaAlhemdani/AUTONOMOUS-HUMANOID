"""Pure-numpy tests for the PPO fine-tune tool (grads, GAE, Adam).

Run:  python3 -m pytest tests/test_ppo_student.py
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "whole_body_control"
sys.path.insert(0, str(TOOLS))

import ppo_finetune_student as ppo  # noqa: E402


def _tiny(n_in=5, hidden=(7, 6, 5), n_out=3, seed=0):
    rng = np.random.default_rng(seed)
    w = {}
    dims = [n_in, *hidden]
    for i in range(3):
        w[f"W{i + 1}"] = rng.standard_normal((dims[i + 1], dims[i])) * 0.3
        w[f"b{i + 1}"] = rng.standard_normal(dims[i + 1]) * 0.1
    w["W4"] = rng.standard_normal((n_out, hidden[-1])) * 0.3
    w["b4"] = rng.standard_normal(n_out) * 0.1
    return w


def test_forward_cache_matches_vector_formula():
    w = _tiny()
    rng = np.random.default_rng(1)
    x = rng.standard_normal((4, 5))
    h, cache = ppo.forward_cache(w, x)
    hh = x
    for i in (1, 2, 3):
        z = hh @ w[f"W{i}"].T + w[f"b{i}"]
        hh = np.where(z > 0, z, np.expm1(np.clip(z, -50, 0)))
    assert np.allclose(h, hh, atol=1e-12)
    assert len(cache) == 6


def test_trunk_backward_finite_difference():
    w = _tiny()
    rng = np.random.default_rng(2)
    x = rng.standard_normal((6, 5))
    # scalar loss = sum(h_out * c)
    c = rng.standard_normal(5)
    h, cache = ppo.forward_cache(w, x)
    loss = float(np.sum(h * c))
    grads = ppo.trunk_backward(w, cache, np.broadcast_to(c, h.shape).copy())
    # finite difference on W1
    eps = 1e-5
    for (i, j) in [(0, 0), (2, 3), (4, 1)]:
        w_p = {k: v.copy() for k, v in w.items()}
        w_m = {k: v.copy() for k, v in w.items()}
        w_p["W1"][i, j] += eps
        w_m["W1"][i, j] -= eps
        hp, _ = ppo.forward_cache(w_p, x)
        hm, _ = ppo.forward_cache(w_m, x)
        fd = (float(np.sum(hp * c)) - float(np.sum(hm * c))) / (2 * eps)
        assert abs(fd - grads["W1"][i, j]) < 1e-6, (i, j, fd,
                                                    grads["W1"][i, j])
    assert loss > -np.inf


def test_gae_matches_manual_bootstrap():
    rewards = [1.0, 1.0, 1.0]
    values = [0.5, 0.6, 0.7]
    dones = [0.0, 0.0, 0.0]
    gamma, lam = 0.9, 0.8
    last_v = 0.8
    adv, ret = ppo.gae(rewards, values, dones, last_v, gamma, lam)
    # manual backwards
    delta2 = rewards[2] + gamma * last_v - values[2]
    gae2 = delta2
    delta1 = rewards[1] + gamma * values[2] - values[1]
    gae1 = delta1 + gamma * lam * gae2
    delta0 = rewards[0] + gamma * values[1] - values[0]
    gae0 = delta0 + gamma * lam * gae1
    assert np.allclose(adv, [gae0, gae1, gae2], atol=1e-9)
    assert np.allclose(ret, adv + values, atol=1e-9)


def test_gae_zeroes_after_terminal():
    rewards = [1.0, 1.0]
    values = [0.4, 0.4]
    dones = [1.0, 0.0]
    adv, _ = ppo.gae(rewards, values, dones, 0.9, 0.99, 0.95)
    # after done at t=0, t=0's gae must not bootstrap through
    d0 = rewards[0] + 0.0 - values[0]
    assert abs(adv[0] - d0) < 1e-12


def test_adam_moves_against_gradient():
    shapes = {"w": np.zeros(3)}
    opt = ppo.Adam(shapes, lr=0.1)
    params = {"w": np.ones(3)}
    grads = {"w": np.ones(3)}
    for _ in range(10):
        opt.step(params, grads)
    assert np.all(params["w"] < 1.0)   # moved downhill
    assert np.all(np.isfinite(params["w"]))


def test_policy_mean_batch_row_consistency():
    w = _tiny()
    rng = np.random.default_rng(3)
    x = rng.standard_normal((4, 5))
    mu = rng.standard_normal(5).astype(np.float32)
    sd = (np.abs(rng.standard_normal(5)) + 0.5).astype(np.float32)
    batched = ppo.policy_mean_batch(w, mu, sd, x)
    for i in range(4):
        row = ppo.policy_mean_batch(w, mu, sd, x[i: i + 1])[0]
        assert np.allclose(row, batched[i], atol=1e-10)
