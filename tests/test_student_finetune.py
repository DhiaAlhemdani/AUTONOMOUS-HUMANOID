"""Pure-numpy tests for the D2 fine-tune tools (ES + weights export).

Run:  python3 -m pytest tests/test_student_finetune.py

No MuJoCo scene, no ONNX, no network — the ES tool's module-level code
is import-safe (everything heavy lives in main/_worker_init).
"""

import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "whole_body_control"
sys.path.insert(0, str(TOOLS))

import export_weights_onnx as exp  # noqa: E402
import finetune_student_es as es   # noqa: E402


def _tiny_weights(n_in=6, n_out=3):
    rng = np.random.default_rng(0)
    w = {"mu": rng.standard_normal(n_in).astype(np.float32) * 0.1,
         "sd": (np.abs(rng.standard_normal(n_in)) + 0.5).astype(np.float32)}
    shapes = [("W1", (4, n_in)), ("b1", (4,)),
              ("W2", (3, 4)), ("b2", (3,)),
              ("W3", (2, 3)), ("b3", (2,)),
              ("W4", (n_out, 2)), ("b4", (n_out,))]
    for k, s in shapes:
        w[k] = rng.standard_normal(s).astype(np.float32) * 0.3
    return w


def test_mlp_forward_elu_matches_manual():
    w = _tiny_weights()
    x = np.array([0.5, -1.0, 2.0, 0.0, -0.3, 1.7])
    expect = None
    h = (x - w["mu"]) / w["sd"]
    for i in (1, 2, 3):
        h = h @ w[f"W{i}"].T + w[f"b{i}"]
        h = np.where(h > 0, h, np.expm1(np.clip(h, -50.0, 0.0)))
    expect = h @ w["W4"].T + w["b4"]
    got = es.mlp_forward(w, x)
    assert got.shape == expect.shape
    assert np.allclose(got, expect, atol=1e-6)


def test_mlp_forward_last_layer_override():
    w = _tiny_weights()
    x = np.zeros(6)
    base = es.mlp_forward(w, x)
    W4b = w["W4"] + 1.0
    b4b = w["b4"] - 0.5
    over = es.mlp_forward(w, x, last=(W4b, b4b))
    # h is identical, so the delta is exactly (dW4)@h + db4 — just check
    # the override changes the output consistently with the formula.
    h = (x - w["mu"]) / w["sd"]
    for i in (1, 2, 3):
        h = h @ w[f"W{i}"].T + w[f"b{i}"]
        h = np.where(h > 0, h, np.expm1(np.clip(h, -50.0, 0.0)))
    assert np.allclose(over, W4b @ h + b4b, atol=1e-6)
    assert not np.allclose(over, base)


def test_split_last_roundtrip():
    w = _tiny_weights()
    n_out, n_in = w["W4"].shape
    theta = np.concatenate([w["W4"].reshape(-1), w["b4"]])
    W4, b4 = es.split_last(theta, n_out, n_in)
    assert np.allclose(W4, w["W4"]) and np.allclose(b4, w["b4"])


def test_export_numpy_forward_equals_es_forward():
    w = _tiny_weights()
    rng = np.random.default_rng(1)
    x = rng.standard_normal((8, 6)).astype(np.float64)
    a = exp.numpy_forward(w, x)
    b = np.stack([es.mlp_forward(w, row) for row in x])
    assert np.allclose(a, b, atol=1e-6)


def test_es_module_imports_without_g1_sim():
    # module-level must stay dependency-free (heavy imports live in main)
    assert hasattr(es, "main") and hasattr(es, "_worker_init")
    assert es.FALL_PENALTY > 0 and es.SURVIVE > 0
