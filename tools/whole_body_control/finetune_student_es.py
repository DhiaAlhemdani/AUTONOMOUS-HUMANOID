"""D2 fine-tune: evolution strategies on the BC student's LAST LAYER, in the deploy engine.

The BC student copies the teacher but both are warp-trained: in this
container (CPU MuJoCo 3.3.7) the teacher tops out at ~1.9 s and the
student at ~0.8 s (engine verdict, phase doc section 5). This tool runs
the short in-engine fine-tune the sim2sim playbook prescribes: OpenAI-ES
(antithetic, z-scored) over the final linear layer only (~3.8k params,
ES-friendly), seeded from the BC weights, reward = dense motion tracking
in the EXACT deploy configuration (same scene, gains, timestep, adapter
obs pipeline as the bar tests).

Everything runs inside the g1-sim container with numpy + MuJoCo only —
no torch. The frozen hidden layers come from --weights (trainer
--save-weights); the environment mirrors collect_teacher_labels.py.

  docker exec -i -e G1_PMT_GAINS_MODE=port g1-sim /glim-gpu-entrypoint.sh \
    python3 - --onnx /tmp/pmt_student_flat.onnx \
    --weights /tmp/student_weights.npz --clip /tmp/walk_dance_opt.npz \
    --out /tmp/student_finetuned.npz --gens 200 --pop 8 \
    < tools/whole_body_control/finetune_student_es.py

Then export on the laptop:
  python tools/whole_body_control/export_weights_onnx.py \
    --weights student_finetuned.npz --out ~/g1_pmt/pmt_student_flat.onnx

Exit codes: 0 = weights written, 2 = no rollout data.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

# --- reward (dense motion tracking; calibrated from the first ES run) ------
# The v1 objective was INVERTED: sum-squared action-rate (-1.5..-2.5/step)
# dominated the collapsed kernels (+0.04), so dying early scored better
# than surviving (baseline trace: t9=-17.9 vs t29=-45.7). Now: per-joint
# RMS errors (kernels stay meaningful at je~0.6), MEAN action-rate, and a
# survival bonus that keeps every lived step net-positive.
W_JOINT, K_JOINT = 1.5, 3.0        # exp(-K * rms(q - q_ref))
W_ANCHOR, K_ANCHOR = 1.0, 8.0      # exp(-K * ||p - p_ref||_2)
SURVIVE = 0.05                     # per-step alive bonus
FALL_PENALTY = 5.0                 # subtracted on z<0.3 or tilt>60
ACT_RATE = 0.01                    # mean((a_t - a_{t-1})^2) penalty

ACT_DIM = 29                       # mirrors pmt_policy.ACT_DIM (kept local
                                   # so this module imports without g1_sim)


def mlp_forward(w: dict, x, last: tuple | None = None):
    """Numpy forward of the BC student: (x-mu)/sd -> 3x(Linear+ELU) -> Linear.

    `last` = (W4, b4) replaces the final layer (ES perturbation).
    ELU kept exactly as trained: where(h>0, h, expm1(h)).
    """
    import numpy as np
    h = (x - w["mu"]) / w["sd"]
    for i in (1, 2, 3):
        h = h @ w[f"W{i}"].T + w[f"b{i}"]   # torch Linear: y = x @ W.T
        h = np.where(h > 0, h, np.expm1(np.clip(h, -50.0, 0.0)))
    if last is None:
        return h @ w["W4"].T + w["b4"]
    W4, b4 = last
    return W4 @ h + b4


def split_last(theta, out_dim: int, in_dim: int):
    return (theta[: out_dim * in_dim].reshape(out_dim, in_dim),
            theta[out_dim * in_dim:])


# --- worker-side environment (one per process) ----------------------------
_G: dict = {}


def _worker_init(payload) -> None:
    """Build one G1Simulation + adapter inside the worker process."""
    onnx_path, clip_path, scene = payload
    os.environ["G1_MARS_SCENE"] = "0"
    os.environ["G1_PMT_POLICY"] = onnx_path
    os.environ["G1_PMT_CLIP"] = clip_path
    import numpy as np
    from g1_sim.simulation import G1Simulation
    from g1_sim.pmt_policy import ACT_DIM as AD, stack_obs_history
    sim = G1Simulation(scene, motion_mode="physics", locomotion=False)
    if sim.pmt is None:
        raise SystemExit("PMT adapter did not initialise in worker")
    # sim.step() calls controller.update() = pmt.update() every chunk
    # (collect_teacher_labels relies on this). Shadow it: the ES loop
    # applies its own actions and bookkeeping.
    sim.pmt.update = lambda: None
    _G["np"] = np
    _G["sim"] = sim
    _G["pmt"] = sim.pmt
    _G["clip"] = sim.pmt.clip
    _G["stack"] = stack_obs_history
    _G["AD"] = AD
    _G["chunk"] = max(1, int(round(0.02 / float(sim.model.opt.timestep))))
    _G["base"] = sim.pmt._base_qpos
    _G["torso"] = sim.model.body("torso_link").id
    _G["w"] = None
    _G["horizon"] = 250
    _G["debug_left"] = 1 if os.environ.get("ES_DEBUG") == "1" else 0


def _teleport(frame: int) -> None:
    import numpy as np
    pmt = _G["pmt"]
    pmt._frame = frame
    pmt._last_frame = frame
    pmt._prev_action = np.zeros(_G["AD"], dtype=np.float64)
    pmt._apply_clip_pose(frame)   # also clears the history ring (plan C)


def _rollout(theta, seed: int, weights: dict, horizon: int) -> tuple:
    """One episode from a random clip frame. Returns (return, steps)."""
    np = _G["np"]
    sim, pmt, clip = _G["sim"], _G["pmt"], _G["clip"]
    from g1_sim.pmt_policy import build_obs, mat_from_quat

    rng = np.random.default_rng(seed)
    sf = int(os.environ.get("ES_START_FRAME", "0"))
    start = sf % clip["steps"] if sf >= 0 else \
        int(rng.integers(0, clip["steps"]))
    _teleport(start)

    W4 = theta[: ACT_DIM * weights["W4"].shape[1]].reshape(
        ACT_DIM, weights["W4"].shape[1])
    b4 = theta[ACT_DIM * weights["W4"].shape[1]:]
    total = 0.0
    a_prev = np.zeros(ACT_DIM, dtype=np.float64)

    for _t in range(horizon):
        frame = pmt._frame
        robot = pmt._robot_state()
        obs = build_obs(
            ref_joint_pos=clip["joint_pos"][frame],
            ref_joint_vel=clip["joint_vel"][frame],
            ref_anchor_pos=clip["body_pos_w"][frame, pmt._clip_anchor_i],
            ref_anchor_quat=clip["body_quat_w"][frame, pmt._clip_anchor_i],
            prev_action=np.asarray(pmt._prev_action, dtype=float),
            **robot,
        )
        if pmt._hist_k > 1:
            pmt._obs_ring.append(obs)
            del pmt._obs_ring[:-pmt._hist_k]
            feed = _G["stack"](pmt._obs_ring, pmt._hist_k)
        else:
            feed = obs
        if pmt._future:
            feed = np.concatenate([feed, pmt._future_ref(frame)])
        a = mlp_forward(weights, feed, last=(W4, b4))
        if not np.isfinite(a).all():
            return -1e6, _t + 1
        a = np.clip(a, -6.0, 6.0)   # flat actions live in ~+/-5

        total -= ACT_RATE * float(np.mean((a - a_prev) ** 2))
        a_prev = a

        target = pmt._default + pmt._scale * a
        for i, aid in enumerate(pmt._act_index):
            sim.data.ctrl[int(aid)] = target[i]
        pmt._prev_action = a
        pmt._last_frame = frame
        pmt._frame = (frame + 1) % clip["steps"]
        sim.step(_G["chunk"])
        if not np.isfinite(sim.data.qpos).all():
            return -1e6, _t + 1

        # reward vs the frame we just tracked (tracking_errors convention)
        robot2 = pmt._robot_state()
        q_abs = robot2["robot_joint_pos_rel"] + pmt._default
        f = pmt._last_frame
        je = float(np.sqrt(np.mean(
            (q_abs - clip["joint_pos"][f]) ** 2)))   # per-joint RMS
        pe = sim.data.xpos[_G["torso"]] - clip["body_pos_w"][f,
                                                            pmt._clip_anchor_i]
        ae = float(np.linalg.norm(pe))
        qpos = sim.data.qpos
        z = float(qpos[_G["base"] + 2])
        cos_tilt = float(mat_from_quat(qpos[_G["base"] + 3:
                                            _G["base"] + 7])[2, 2])
        r_step = (W_JOINT * math.exp(-K_JOINT * je)
                  + W_ANCHOR * math.exp(-K_ANCHOR * ae) + SURVIVE)
        total += r_step
        if _G.get("debug_left", 0) > 0:
            pen = ACT_RATE * float(np.mean((a - a_prev) ** 2))
            print(f"[dbg] t={_t:3d} je={je:.3f} ae={ae:.3f} "
                  f"r={r_step:.3f} pen={pen:.3f} "
                  f"a_rms={float(np.sqrt(np.mean(a ** 2))):.3f} "
                  f"z={z:.3f} tot={total:.3f}")
        if z < 0.30 or cos_tilt < math.cos(math.radians(60.0)):
            if _G.get("debug_left", 0) > 0:
                _G["debug_left"] -= 1
                print(f"[dbg] FALL at t={_t + 1} return="
                      f"{total - FALL_PENALTY:.3f}")
            return total - FALL_PENALTY, _t + 1
    if _G.get("debug_left", 0) > 0:
        _G["debug_left"] -= 1
        print(f"[dbg] SURVIVED horizon={horizon} return={total:.3f}")
    return total, horizon


def _worker_task(task) -> tuple:
    theta, seed, weights, horizon = task
    return _rollout(theta, seed, weights, horizon)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--onnx", required=True,
                    help="student ONNX (adapter ctor needs it; forward "
                         "uses --weights)")
    ap.add_argument("--weights", required=True,
                    help="BC weights npz (train_blind_student "
                         "--save-weights)")
    ap.add_argument("--clip", required=True)
    ap.add_argument("--scene", default="/opt/humanoid/models/unitree_g1/scene.xml")
    ap.add_argument("--out", default="/tmp/student_finetuned.npz")
    ap.add_argument("--gens", type=int, default=200)
    ap.add_argument("--pop", type=int, default=8,
                    help="antithetic pairs per generation (2*pop rollouts)")
    ap.add_argument("--sigma", type=float, default=0.01,
                    help="0.02 hurt BOTH pair members vs baseline "
                         "(too non-local for a ~0.1-scale layer)")
    ap.add_argument("--start-frame", type=int, default=0,
                    help="episode start frame; 0 = the bar-test "
                         "trajectory (deterministic, frame-noise "
                         "free), -1 = random")
    ap.add_argument("--alpha", type=float, default=0.001,
                    help="ES step size; z-scored antithetic updates "
                         "make 0.03 explode (weights are ~0.1 scale)")
    ap.add_argument("--horizon", type=int, default=250,
                    help="max episode steps (250 = 5 s)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--debug", action="store_true",
                    help="print per-step reward breakdown for each "
                         "worker's first rollout")
    args = ap.parse_args()
    if args.debug:
        os.environ["ES_DEBUG"] = "1"
    os.environ["ES_START_FRAME"] = str(args.start_frame)

    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit(f"numpy required ({exc})")

    d = np.load(args.weights, allow_pickle=True)
    need = ["mu", "sd", "W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4"]
    if any(k not in d for k in need):
        print(f"[f] weights npz missing keys (need {need})")
        return 2
    weights = {k: d[k].astype(np.float64) for k in need}
    n_out, n_in = weights["W4"].shape
    theta0 = np.concatenate([weights["W4"].reshape(-1), weights["b4"]])
    print(f"[f] es: last layer {n_out}x{n_in} = {theta0.size} params, "
          f"gens={args.gens} pop={args.pop} sigma={args.sigma} "
          f"alpha={args.alpha} horizon={args.horizon}")

    import multiprocessing as mp
    payload = (args.onnx, args.clip, args.scene)
    with mp.Pool(args.workers, initializer=_worker_init,
                 initargs=(payload,)) as pool:
        # Unperturbed reference: what theta0 itself scores (gen-0 mean of
        # the perturbed pairs below is NOT the student's true baseline).
        base_res = pool.map(_worker_task, [
            (theta0, args.seed, weights, args.horizon),
            (theta0, args.seed + 1, weights, args.horizon)])
        base_rets = np.array([r for r, _ in base_res])
        base_steps = np.array([s for _, s in base_res])
        print(f"[f] baseline theta0: mean={base_rets.mean():.3f} "
              f"steps={base_steps.mean():.1f}")
        theta = theta0.copy()
        rng = np.random.default_rng(args.seed)
        best_theta, best_mean = theta.copy(), -float("inf")
        trace: list[float] = []
        for gen in range(1, args.gens + 1):
            eps = [rng.standard_normal(theta.size)
                   for _ in range(args.pop)]
            tasks = []
            for i, e in enumerate(eps):
                # Common random numbers: +sigma and -sigma roll out
                # from the SAME start frame, so R+ - R- isolates the
                # perturbation. With different frames the difficulty
                # delta drowned the gradient (300-gen plateau below
                # baseline).
                seed = args.seed + gen * 1000 + i
                tasks.append((theta + args.sigma * e, seed,
                              weights, args.horizon))
                tasks.append((theta - args.sigma * e, seed,
                              weights, args.horizon))
            res = pool.map(_worker_task, tasks)
            rets = np.array([r for r, _ in res], dtype=np.float64)
            rets = np.where(np.isfinite(rets), rets, -1e6)
            steps = np.array([s for _, s in res], dtype=np.int32)
            adv = (rets - rets.mean()) / (rets.std() + 1e-8)
            grad = np.zeros_like(theta)
            for i in range(args.pop):
                grad += 0.5 * (adv[2 * i] - adv[2 * i + 1]) * eps[i]
            theta += (args.alpha / (args.pop * args.sigma)) * grad
            mean = float(rets.mean())
            trace.append(mean)
            if mean > best_mean:
                best_mean, best_theta = mean, theta.copy()
            if gen % args.every == 0 or gen == 1:
                print(f"[f] gen {gen:4d} mean={mean:8.3f} "
                      f"std={rets.std():6.3f} steps_mean={steps.mean():6.1f} "
                      f"best_mean={best_mean:8.3f}")

    np.savez(
        args.out,
        mu=weights["mu"].astype(np.float32),
        sd=weights["sd"].astype(np.float32),
        W1=weights["W1"].astype(np.float32),
        b1=weights["b1"].astype(np.float32),
        W2=weights["W2"].astype(np.float32),
        b2=weights["b2"].astype(np.float32),
        W3=weights["W3"].astype(np.float32),
        b3=weights["b3"].astype(np.float32),
        W4=best_theta[: n_out * n_in].reshape(n_out, n_in).astype(np.float32),
        b4=best_theta[n_out * n_in:].astype(np.float32),
        meta=json.dumps({"base_weights": args.weights, "clip": args.clip,
                         "gens": args.gens, "pop": args.pop,
                         "sigma": args.sigma, "alpha": args.alpha,
                         "horizon": args.horizon, "seed": args.seed,
                         "best_mean": best_mean, "trace": trace}),
    )
    print(f"[f] best_mean={best_mean:.3f} -> {args.out}")
    return 0 if best_mean > -float("inf") else 2


if __name__ == "__main__":
    sys.exit(main())
