"""D2 in-engine fine-tune: numpy PPO on the BC student (all layers).

Why PPO after ES failed: episodic black-box search is noise-limited by
closed-loop chaos (any usable sigma moves actions ~0.3 rad, trajectories
diverge, R+-R- ~ 0 at the BC local peak). PPO's per-step bootstrapped
advantages extract signal inside the ~10-20 step window before chaos
dominates — the standard sim2sim short fine-tune.

- Policy: the FULL BC student MLP (mu/sd frozen) + state-independent
  learnable log_std (29). Deploy = deterministic mean, so the saved npz
  keeps the trainer format and export_weights_onnx.py works as-is.
- Value: 3180->256->1 ELU MLP on GAE returns.
- Workers: one G1Simulation each (same env contract as
  collect_teacher_labels / finetune_student_es: plan-C obs ring+future,
  frame-0 starts, fall gate). Weights sync via fork-inherited shared
  buffer. Self-contained: stdin tools cannot import siblings.

  docker exec -i -e G1_PMT_GAINS_MODE=port g1-sim /glim-gpu-entrypoint.sh \
    python3 - --onnx /tmp/pmt_student_flat.onnx \
    --weights /tmp/student_weights.npz --clip /tmp/walk_dance_opt.npz \
    --out /tmp/student_ppo.npz --iters 300 --steps 64 --workers 8 \
    < tools/whole_body_control/ppo_finetune_student.py

Exit codes: 0 = weights written, 2 = bad inputs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

# --- reward (same calibrated constants as finetune_student_es) ------------
W_JOINT, K_JOINT = 1.5, 3.0
W_ANCHOR, K_ANCHOR = 1.0, 8.0
SURVIVE = 0.05
FALL_PENALTY = 5.0

ACT_DIM = 29
POLICY_ORDER = ["W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4"]
LOG_PI_CONST = 0.5 * ACT_DIM * math.log(2.0 * math.pi)


# --------------------------------------------------------------------------
# MLP trunk with cache (batched; same math as the trained student)
# --------------------------------------------------------------------------
def forward_cache(w: dict, x: np.ndarray) -> tuple:
    """x: (N, D) normalised. Returns (h, [x, z1, h1, z2, h2, z3])."""
    cache = [x]
    h = x
    for i in (1, 2, 3):
        z = h @ w[f"W{i}"].T + w[f"b{i}"]
        cache.append(z)
        h = np.where(z > 0, z, np.expm1(np.clip(z, -50.0, 0.0)))
        if i < 3:
            cache.append(h)
    return h, cache


def trunk_backward(w: dict, cache: list, dh: np.ndarray) -> dict:
    """Batched backprop through the 3-layer trunk -> param grads only."""
    x, z1, h1, z2, h2, z3 = cache

    def elu_grad(z):
        return np.where(z > 0, 1.0, np.exp(np.clip(z, -50.0, 0.0)))

    dz3 = dh * elu_grad(z3)
    dW3 = dz3.T @ h2
    db3 = dz3.sum(axis=0)
    dh2 = dz3 @ w["W3"]
    dz2 = dh2 * elu_grad(z2)
    dW2 = dz2.T @ h1
    db2 = dz2.sum(axis=0)
    dh1 = dz2 @ w["W2"]
    dz1 = dh1 * elu_grad(z1)
    dW1 = dz1.T @ x
    db1 = dz1.sum(axis=0)
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2,
            "W3": dW3, "b3": db3}


def policy_mean_batch(w: dict, mu, sd, x: np.ndarray) -> np.ndarray:
    h, _ = forward_cache(w, (x - mu) / sd)
    return h @ w["W4"].T + w["b4"]


def value_forward(vw: dict, x: np.ndarray, mu, sd) -> np.ndarray:
    xn = (x - mu) / sd
    z1 = xn @ vw["Wv1"].T + vw["bv1"]
    h1 = np.where(z1 > 0, z1, np.expm1(np.clip(z1, -50.0, 0.0)))
    return h1 @ vw["Wv2"].ravel() + float(vw["bv2"].ravel()[0])


# --------------------------------------------------------------------------
# GAE + Adam
# --------------------------------------------------------------------------
def gae(rewards, values, dones, last_value, gamma, lam):
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float64)
    lastgae = 0.0
    for t in reversed(range(T)):
        next_v = last_value if t == T - 1 else values[t + 1]
        nt = 0.0 if dones[t] else 1.0
        delta = rewards[t] + gamma * next_v * nt - values[t]
        lastgae = delta + gamma * lam * nt * lastgae
        adv[t] = lastgae
    return adv, adv + values


class Adam:
    def __init__(self, shapes: dict, lr: float, clip_norm: float = 0.5):
        self.lr = lr
        self.clip = clip_norm
        self.m = {k: np.zeros_like(v) for k, v in shapes.items()}
        self.v = {k: np.zeros_like(v) for k, v in shapes.items()}
        self.t = 0

    def step(self, params: dict, grads: dict):
        total = math.sqrt(sum(float(np.sum(g.astype(np.float64) ** 2))
                              for g in grads.values()))
        scale = min(1.0, self.clip / (total + 1e-8))
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k in params:
            g = grads[k].astype(np.float32) * np.float32(scale)
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            params[k] -= np.float32(self.lr) * mh / (np.sqrt(vh) + eps)


# --------------------------------------------------------------------------
# worker env (self-contained copy of the ES/collector env contract)
# --------------------------------------------------------------------------
_G: dict = {}
_SHARED: dict = {}


def _worker_init(payload) -> None:
    onnx_path, clip_path, scene = payload
    os.environ["G1_MARS_SCENE"] = "0"
    os.environ["G1_PMT_POLICY"] = onnx_path
    os.environ["G1_PMT_CLIP"] = clip_path
    from g1_sim.simulation import G1Simulation
    from g1_sim.pmt_policy import ACT_DIM as AD, stack_obs_history
    sim = G1Simulation(scene, motion_mode="physics", locomotion=False)
    if sim.pmt is None:
        raise SystemExit("PMT adapter did not initialise in worker")
    sim.pmt.update = lambda: None      # our loop owns control (see ES tool)
    _G["sim"] = sim
    _G["pmt"] = sim.pmt
    _G["clip"] = sim.pmt.clip
    _G["stack"] = stack_obs_history
    _G["AD"] = AD
    _G["chunk"] = max(1, int(round(0.02 / float(sim.model.opt.timestep))))
    _G["base"] = sim.pmt._base_qpos
    _G["torso"] = sim.model.body("torso_link").id


def _teleport(frame: int) -> None:
    pmt = _G["pmt"]
    pmt._frame = frame
    pmt._last_frame = frame
    pmt._prev_action = np.zeros(_G["AD"], dtype=np.float64)
    pmt._apply_clip_pose(frame)       # clears the history ring too


def _obs_feed() -> np.ndarray:
    """Current plan-C student input (ring + future), without advancing."""
    pmt, clip = _G["pmt"], _G["clip"]
    from g1_sim.pmt_policy import build_obs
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
        if pmt._obs_ring:
            feed = _G["stack"](pmt._obs_ring, pmt._hist_k)
        else:
            # empty right after a fall-teleport: pad with the current
            # obs (the trainer's segment-start convention), no mutation
            feed = np.concatenate([obs] * pmt._hist_k)
    else:
        feed = obs
    if pmt._future:
        feed = np.concatenate([feed, pmt._future_ref(frame)])
    return feed


def _push_obs() -> np.ndarray:
    """Append current obs to the ring (policy-step convention) then feed."""
    pmt, clip = _G["pmt"], _G["clip"]
    from g1_sim.pmt_policy import build_obs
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
    return feed


def _unpack_shared():
    flat = np.frombuffer(_SHARED["buf"], dtype=np.float32)
    off = 0
    pol = {}
    for k in POLICY_ORDER:
        n = int(np.prod(_SHARED["pol_shapes"][k]))
        pol[k] = flat[off: off + n].reshape(_SHARED["pol_shapes"][k])
        off += n
    val = {}
    for k in ("Wv1", "bv1", "Wv2", "bv2"):
        n = int(np.prod(_SHARED["val_shapes"][k]))
        val[k] = flat[off: off + n].reshape(_SHARED["val_shapes"][k])
        off += n
    log_std = flat[off: off + ACT_DIM]
    return pol, val, log_std


def _collect(task) -> dict:
    n_steps, horizon, start_frame, seed = task
    sim, pmt, clip = _G["sim"], _G["pmt"], _G["clip"]
    from g1_sim.pmt_policy import mat_from_quat
    pol, val, log_std = _unpack_shared()
    mu, sd = _SHARED["mu"], _SHARED["sd"]
    rng = np.random.default_rng(seed)
    sigma = np.exp(log_std.astype(np.float64))

    xs = np.zeros((n_steps, mu.size), dtype=np.float32)
    acts = np.zeros((n_steps, ACT_DIM), dtype=np.float32)
    logps = np.zeros(n_steps, dtype=np.float64)
    vs = np.zeros(n_steps, dtype=np.float64)
    rews = np.zeros(n_steps, dtype=np.float64)
    dones = np.zeros(n_steps, dtype=np.float64)
    je_sum = 0.0

    if start_frame < 0:
        sf = int(rng.integers(0,
                              max(1, clip["steps"] - horizon)))
    else:
        sf = start_frame % clip["steps"]
    if pmt._frame != sf:
        _teleport(sf)

    t = 0
    while t < n_steps:
        frame = pmt._frame
        feed = _push_obs()
        xs[t] = feed.astype(np.float32)

        mean = policy_mean_batch(pol, mu, sd, feed[None])[0]
        eps = rng.standard_normal(ACT_DIM)
        a = mean + sigma * eps
        logps[t] = float(-0.5 * np.sum(eps ** 2) - np.sum(np.log(sigma))
                         - 0.5 * LOG_PI_CONST)
        vs[t] = float(value_forward(val, feed[None], mu, sd)[0])

        # NO action clamp: deployment (adapter) has none, and clipping
        # here made stored a != sampled a -> LP (pre-clip) vs lp
        # (post-clip) mismatched -> ratio structurally != 1 (clipfrac
        # 0.5 at iter 1) -> every surrogate gradient was garbage.
        target = pmt._default + pmt._scale * a
        for i, aid in enumerate(pmt._act_index):
            sim.data.ctrl[int(aid)] = target[i]
        pmt._prev_action = a
        pmt._last_frame = frame
        pmt._frame = (frame + 1) % clip["steps"]
        sim.step(_G["chunk"])

        robot = pmt._robot_state()
        q_abs = robot["robot_joint_pos_rel"] + pmt._default
        f = pmt._last_frame
        je = float(np.sqrt(np.mean((q_abs - clip["joint_pos"][f]) ** 2)))
        je_sum += je
        pe = sim.data.xpos[_G["torso"]] - clip["body_pos_w"][f,
                                                            pmt._clip_anchor_i]
        ae = float(np.linalg.norm(pe))
        qpos = sim.data.qpos
        z = float(qpos[_G["base"] + 2])
        cos_tilt = float(mat_from_quat(qpos[_G["base"] + 3:
                                            _G["base"] + 7])[2, 2])
        r = (W_JOINT * math.exp(-K_JOINT * je)
             + W_ANCHOR * math.exp(-K_ANCHOR * ae) + SURVIVE)
        fell = (not np.isfinite(qpos).all()) or z < 0.30 or \
            cos_tilt < math.cos(math.radians(60.0))
        if fell:
            r -= FALL_PENALTY

        acts[t] = a
        rews[t] = r
        dones[t] = 1.0 if fell else 0.0
        t += 1
        if fell:
            if start_frame < 0:
                sf = int(rng.integers(
                    0, max(1, clip["steps"] - horizon)))
            _teleport(sf)

    last_v = float(value_forward(val, _obs_feed()[None], mu, sd)[0])
    return {"x": xs, "a": acts, "logp": logps, "v": vs, "r": rews,
            "done": dones, "last_v": last_v,
            "je": je_sum / max(1, t)}


# --------------------------------------------------------------------------
# main: PPO loop
# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--weights", required=True, help="BC weights npz")
    ap.add_argument("--clip", required=True)
    ap.add_argument("--scene", default="/opt/humanoid/models/unitree_g1/scene.xml")
    ap.add_argument("--out", default="/tmp/student_ppo.npz")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--steps", type=int, default=64,
                    help="env steps per worker per iteration")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--horizon", type=int, default=250)
    ap.add_argument("--start-frame", type=int, default=-1,
                    help="clip start frame; -1 = random per worker "
                         "per episode (default; diversity is "
                         "required for PPO)")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--v-lr", type=float, default=1e-3)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip-ratio", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--anchor", type=float, default=1e-3,
                    help="L2 pull to BC init on policy params "
                         "(0 = off)")
    ap.add_argument("--entropy", type=float, default=0.0)
    ap.add_argument("--init-log-std", type=float,
                    default=math.log(0.1),  # sigma 0.30 halves survival
                    help="initial log(sigma) per action dim")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    d = np.load(args.weights, allow_pickle=True)
    need = ["mu", "sd"] + POLICY_ORDER
    if any(k not in d for k in need):
        print(f"[p] weights npz missing keys (need {need})")
        return 2
    mu = d["mu"].astype(np.float32)
    sd = d["sd"].astype(np.float32)
    pol = {k: d[k].astype(np.float32).copy() for k in POLICY_ORDER}
    n_in = pol["W1"].shape[1]

    rng = np.random.default_rng(args.seed)
    lim1 = math.sqrt(6.0 / (n_in + 256))
    lim2 = math.sqrt(6.0 / (256 + 1))
    val = {
        "Wv1": rng.uniform(-lim1, lim1, (256, n_in)).astype(np.float32),
        "bv1": np.zeros(256, dtype=np.float32),
        "Wv2": rng.uniform(-lim2, lim2, (1, 256)).astype(np.float32),
        "bv2": np.zeros(1, dtype=np.float32),
    }
    log_std = {"ls": np.full(ACT_DIM, args.init_log_std, dtype=np.float32)}

    pol_shapes = {k: pol[k].shape for k in POLICY_ORDER}
    val_shapes = {k: val[k].shape for k in val}
    total_n = (sum(int(np.prod(s)) for s in pol_shapes.values())
               + sum(int(np.prod(s)) for s in val_shapes.values())
               + ACT_DIM)

    import multiprocessing as mp
    buf = mp.RawArray("f", total_n)
    _SHARED["buf"] = buf
    _SHARED["pol_shapes"] = pol_shapes
    _SHARED["val_shapes"] = val_shapes
    _SHARED["mu"] = mu
    _SHARED["sd"] = sd

    def write_shared():
        flat = np.frombuffer(buf, dtype=np.float32)
        off = 0
        for k in POLICY_ORDER:
            flat[off: off + pol[k].size] = pol[k].ravel()
            off += pol[k].size
        for k in val:
            flat[off: off + val[k].size] = val[k].ravel()
            off += val[k].size
        flat[off: off + ACT_DIM] = log_std["ls"]

    write_shared()
    pol_adam = Adam({k: pol[k] for k in POLICY_ORDER}, args.lr)
    val_adam = Adam(val, args.v_lr)
    ls_adam = Adam({"ls": log_std["ls"]}, args.lr)

    print(f"[p] ppo: policy={sum(int(np.prod(s)) for s in pol_shapes.values())} "
          f"value={sum(int(np.prod(s)) for s in val_shapes.values())} "
          f"iters={args.iters} steps={args.steps}x{args.workers}")

    best_ep = -float("inf")
    best_pol = {k: pol[k].copy() for k in pol}
    anchor0 = {k: pol[k].copy() for k in POLICY_ORDER}
    payload = (args.onnx, args.clip, args.scene)
    with mp.Pool(args.workers, initializer=_worker_init,
                 initargs=(payload,)) as pool:
        for it in range(1, args.iters + 1):
            write_shared()
            tasks = [(args.steps, args.horizon, args.start_frame,
                      args.seed + it * 100 + i) for i in range(args.workers)]
            outs = pool.map(_collect, tasks)
            X = np.concatenate([o["x"] for o in outs])
            Araw = np.concatenate([o["a"] for o in outs]).astype(np.float64)
            LP = np.concatenate([o["logp"] for o in outs])
            V = np.concatenate([o["v"] for o in outs])
            R = np.concatenate([o["r"] for o in outs])
            D = np.concatenate([o["done"] for o in outs])
            LV = np.array([o["last_v"] for o in outs])
            n = len(R)

            adv = np.zeros(n)
            ret = np.zeros(n)
            for w in range(args.workers):
                sl = slice(w * args.steps, (w + 1) * args.steps)
                a_, r_ = gae(R[sl], V[sl], D[sl], float(LV[w]),
                             args.gamma, args.lam)
                adv[sl] = a_
                ret[sl] = r_
            adv0_mean, adv0_std = float(adv.mean()), float(adv.std())
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            # fixed eps from collection: eps = (a - mean)/sigma
            mean_all = policy_mean_batch(pol, mu, sd, X)
            sigma64 = np.exp(log_std["ls"].astype(np.float64))
            eps_fixed = (Araw - mean_all) / sigma64

            mb_count = 0
            pg_sum = v_sum = cf_sum = 0.0
            idx = np.arange(n)
            for _epoch in range(args.epochs):
                rng.shuffle(idx)
                for s in range(0, n, 64):
                    mb = idx[s: s + 64]
                    xb = X[mb].astype(np.float64)
                    ab = Araw[mb]
                    advb = adv[mb]
                    retb = ret[mb]
                    epsb = eps_fixed[mb]

                    # ---- policy (Gaussian, stored actions) -------------
                    h, cache = forward_cache(
                        pol, (xb - mu.astype(np.float64)) / sd)
                    mean = h @ pol["W4"].T + pol["b4"]
                    z = (ab - mean) / sigma64
                    lp = -0.5 * np.sum(z ** 2, axis=1) \
                        - np.sum(np.log(sigma64)) - 0.5 * LOG_PI_CONST
                    ratio = np.exp(lp - LP[mb])
                    clip_lo, clip_hi = 1 - args.clip_ratio, 1 + args.clip_ratio
                    unclipped = ratio * advb
                    clipped = np.clip(ratio, clip_lo, clip_hi) * advb
                    active = ~( ((ratio > clip_hi) & (advb > 0))
                              | ((ratio < clip_lo) & (advb < 0)) )
                    pg_loss = -np.minimum(unclipped, clipped).mean()
                    # 1/N-normalised surrogates: dlp is per-sample
                    dlp = np.where(active, -ratio * advb, 0.0) / len(mb)
                    dmean = dlp[:, None] * z / sigma64
                    # dL/dlog_sigma_d = sum_i dlp_i*(z_id^2-1) - c
                    # (entropy bonus -c*sum_d log_sigma_d per mean)
                    dls = (dlp[:, None] * (z ** 2 - 1.0)).sum(axis=0) \
                        - args.entropy
                    dW4 = dmean.T @ h
                    db4 = dmean.sum(axis=0)
                    dh = dmean @ pol["W4"]
                    grads_pol = trunk_backward(pol, cache, dh)
                    grads_pol["W4"] = dW4
                    grads_pol["b4"] = db4
                    if args.anchor > 0.0:
                        for k in POLICY_ORDER:
                            grads_pol[k] = (grads_pol[k]
                                            + 2.0 * args.anchor
                                            * (pol[k] - anchor0[k]))

                    # ---- value ------------------------------------------
                    xn = (xb - mu.astype(np.float64)) / sd
                    z1 = xn @ val["Wv1"].T + val["bv1"]
                    h1 = np.where(z1 > 0, z1, np.expm1(np.clip(z1, -50, 0)))
                    vpred = h1 @ val["Wv2"].ravel() \
                        + float(val["bv2"].ravel()[0])
                    v_loss = 0.5 * float(np.mean((vpred - retb) ** 2))
                    dv = (vpred - retb) / len(mb)
                    # (1,256): sum_n dv_n * h1_n (outer would
                    # flatten h1 to (N, N*256))
                    dWv2 = (h1.T @ dv).reshape(1, -1)
                    dbv2 = np.array([dv.sum()], dtype=np.float64)
                    dh1 = np.outer(dv, val["Wv2"].ravel())  # (N,256)
                    dz1 = dh1 * np.where(z1 > 0, 1.0,
                                         np.exp(np.clip(z1, -50, 0)))
                    dWv1 = dz1.T @ xn
                    dbv1 = dz1.sum(axis=0)

                    pol_adam.step(pol, grads_pol)
                    val_adam.step(val, {"Wv1": dWv1, "bv1": dbv1,
                                        "Wv2": dWv2, "bv2": dbv2})
                    ls_adam.step(log_std, {"ls": dls.astype(np.float32)})
                    log_std["ls"] = np.clip(log_std["ls"],
                                            math.log(0.05), math.log(2.0))

                    pg_sum += float(pg_loss)
                    v_sum += v_loss
                    cf_sum += float((~active).mean())
                    mb_count += 1

            dmu = math.sqrt(sum(float(np.sum((pol[k] - anchor0[k]) ** 2))
                                for k in POLICY_ORDER)) \
                / math.sqrt(sum(float(np.sum(anchor0[k] ** 2))
                                for k in POLICY_ORDER))
            je_mean = float(np.mean([o["je"] for o in outs]))
            # survival stats
            ep_lens = []
            for o in outs:
                dd = o["done"]
                cuts = np.flatnonzero(dd) + 1
                prev = 0
                for c in cuts:
                    ep_lens.append(int(c - prev))
                    prev = int(c)
                if prev < len(dd):
                    ep_lens.append(int(len(dd) - prev))
            ep_lens = np.asarray(ep_lens) if ep_lens else np.asarray([0])
            if it % args.every == 0 or it == 1:
                print(f"[p] iter {it:4d} pg={pg_sum / max(1, mb_count):.4f} "
                      f"v={v_sum / max(1, mb_count):.4f} "
                      f"clipfrac={cf_sum / max(1, mb_count):.3f} "
                      f"logstd={float(log_std['ls'].mean()):.3f} "
                      f"a0={adv0_mean:.2f}/{adv0_std:.2f} je={je_mean:.3f} "
                      f"dmu={dmu:.4f} "
                      f"ep_len mean={ep_lens.mean():.1f} "
                      f"max={ep_lens.max():.0f} "
                      f"rew/step={float(R.mean()):.3f}")
            if ep_lens.mean() > best_ep:
                best_ep = float(ep_lens.mean())
                best_pol = {k: pol[k].copy() for k in pol}

    np.savez(args.out, mu=mu, sd=sd, **{k: pol[k] for k in POLICY_ORDER},
             log_std=log_std["ls"].copy(),
             meta=json.dumps({"source": args.weights, "clip": args.clip,
                              "iters": args.iters, "steps": args.steps,
                              "workers": args.workers, "lr": args.lr,
                              "best_ep_len": best_ep,
                              "final_logstd_mean":
                                  float(log_std["ls"].mean())}))
    print(f"[p] best_ep_len={best_ep:.1f} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
