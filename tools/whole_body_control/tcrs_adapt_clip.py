"""TCRS-lite: terrain-conformal adaptation of a raw mjlab motion clip.

PMT stage 1 (offline Terrain-Conformal Reference Synthesis), lite
edition for our seeded grid terrains: the raw clip's xy path is kept
(the raw reference remains the command interface), but the reference
is made terrain-valid before supervision:

  * support-aware root lift: pelvis z follows the smoothed,
    stance-weighted terrain height under the SUPPORT FEET (gain < 1
    so legs keep some compliance; pelvis-point height would demand
    unreachable leg extensions when feet straddle a step);
  * foot-geometry-aware swing targets: each ankle keeps its original
    clearance profile above ground, re-grounded on the terrain height
    under its xy (stance ankles land ON the terrain, swing ankles keep
    their lift above local terrain);
  * consistency by construction: leg joints are re-solved with
    damped Jacobian IK and ALL body_pos/quat are re-FK'd, so joint_pos
    and body_pos_w in the output agree (no impossible targets).

The clip is recentered so the pelvis starts at xy=(0,0): pair it with
training/eval at G1_PMT_FORCE_ORIGIN=0,0,0 on the SAME terrain spec
(env vars + G1_PMT_TERRAIN_SEED) used to generate the heightfield —
the reference is only valid on that layout. Arms/head/xy paths are
unchanged (lite scope; PMT's full TCRS also does collision repair and
multi-point IK — revisit if teacher residuals demand it).

Run (laptop mjlab venv, terrain env vars = the training run's):
  G1_PMT_TERRAIN_SEED=20270101 G1_PMT_TERRAIN_ROWS=6 ... \
  python tcrs_adapt_clip.py --motion ~/g1_pmt/walk1s2_walkwin_mjlab.npz \
      --out ~/g1_pmt/walkwin_tcrs_s1.npz
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np


# ---------------------------------------------------------------------------
# Heightfield from terrain spec geoms
# ---------------------------------------------------------------------------


def rasterize_heightfield(geoms, res: float = 0.05) -> tuple[np.ndarray, float, float, float]:
    """geoms: list of (pos(3), half-size(3), quat(4) wxyz). Axis-aligned
    boxes only (terrain generator boxes are); returns (H, xmin, ymin, res)
    with H[iy, ix] = max box-top covering the cell (0 where uncovered)."""
    boxes = []
    for pos, size, quat in geoms:
        if quat is not None and abs(abs(quat[0]) - 1.0) > 1e-3:
            continue  # rotated gear — not an axis-aligned height box
        boxes.append((pos, size))
    if not boxes:
        raise RuntimeError("no axis-aligned terrain boxes found in spec")
    xmin = min(p[0] - s[0] for p, s in boxes)
    xmax = max(p[0] + s[0] for p, s in boxes)
    ymin = min(p[1] - s[1] for p, s in boxes)
    ymax = max(p[1] + s[1] for p, s in boxes)
    nx = int(np.ceil((xmax - xmin) / res))
    ny = int(np.ceil((ymax - ymin) / res))
    H = np.zeros((ny, nx), dtype=np.float64)
    for pos, size in boxes:
        ix0 = max(0, int(np.floor((pos[0] - size[0] - xmin) / res)))
        ix1 = min(nx, int(np.ceil((pos[0] + size[0] - xmin) / res)))
        iy0 = max(0, int(np.floor((pos[1] - size[1] - ymin) / res)))
        iy1 = min(ny, int(np.ceil((pos[1] + size[1] - ymin) / res)))
        top = pos[2] + size[2]
        if ix1 > ix0 and iy1 > iy0:
            H[iy0:iy1, ix0:ix1] = np.maximum(H[iy0:iy1, ix0:ix1], top)
    return H, xmin, ymin, res


def sample_heightfield(H, xmin, ymin, res, x, y) -> np.ndarray:
    """Bilinear sample; outside-domain points clamp to the edge."""
    gx = np.clip((np.asarray(x, dtype=np.float64) - xmin) / res - 0.5, 0, H.shape[1] - 1)
    gy = np.clip((np.asarray(y, dtype=np.float64) - ymin) / res - 0.5, 0, H.shape[0] - 1)
    ix = np.floor(gx).astype(int)
    iy = np.floor(gy).astype(int)
    ix1 = np.minimum(ix + 1, H.shape[1] - 1)
    iy1 = np.minimum(iy + 1, H.shape[0] - 1)
    fx = gx - ix
    fy = gy - iy
    return (
        H[iy, ix] * (1 - fx) * (1 - fy)
        + H[iy, ix1] * fx * (1 - fy)
        + H[iy1, ix] * (1 - fx) * fy
        + H[iy1, ix1] * fx * fy
    )


def _smooth(v: np.ndarray, fps: float, win_s: float) -> np.ndarray:
    """Median-3 then moving average (edge-padded) — support-height smoothing."""
    if len(v) >= 3:
        med = v.copy()
        med[1:-1] = np.median(np.stack([v[:-2], v[1:-1], v[2:]]), axis=0)
        v = med
    win = max(1, int(round(win_s * fps)) | 1)
    if win > 1 and len(v) > win:
        pad = win // 2
        vp = np.pad(v, pad, mode="edge")
        v = np.convolve(vp, np.ones(win) / win, mode="valid")[: len(v)]
    return v


def _quat_diff_angvel(body_quat: np.ndarray, fps: float) -> np.ndarray:
    """World angvel from wxyz quats (same scheme as assemble_g1_mjlab_npz)."""
    q = body_quat / np.maximum(np.linalg.norm(body_quat, axis=-1, keepdims=True), 1e-12)
    w = q[:-1]
    w2 = q[1:]
    dot = np.sum(w * w2, axis=-1)
    w2 = np.where((dot < 0)[..., None], -w2, w2)
    rel = np.empty_like(w)
    rel[..., 0] = w2[..., 0] * w[..., 0] + np.sum(w2[..., 1:] * w[..., 1:], axis=-1)
    rel[..., 1:] = (
        w[..., 0:1] * w2[..., 1:] - w2[..., 0:1] * w[..., 1:]
        + np.cross(w[..., 1:], w2[..., 1:])
    )
    rel = rel / np.maximum(np.linalg.norm(rel, axis=-1, keepdims=True), 1e-12)
    vec = rel[..., 1:]
    theta = 2.0 * np.arccos(np.clip(rel[..., 0], -1.0, 1.0))
    axis = vec / np.maximum(np.linalg.norm(vec, axis=-1, keepdims=True), 1e-12)
    ang = axis * theta[..., None] * fps
    ang[np.linalg.norm(vec, axis=-1) < 1e-8] = 0.0
    out = np.zeros(body_quat.shape[:-1] + (3,), dtype=np.float64)
    out[1:] = ang
    out[0] = out[1] if len(out) > 1 else 0.0
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Adaptation (pure mujoco/numpy — unit-testable without mjlab)
# ---------------------------------------------------------------------------


def _pick_leg_candidate(cands, prev_q):
    """Pick (resid_m, q) minimizing resid + continuity penalty.

    cands: iterable of (resid_m, q_array). Penalty =
    0.25 * max(0, jump_rad - 0.30), jump = max|q - prev_q|. Stops a
    branch-flipped solution (single-frame joint snaps up to 2.58 rad
    observed in the v1 clip) from winning on IK residual alone."""
    best = None
    prev_q = np.asarray(prev_q, dtype=np.float64)
    for r, q in cands:
        q = np.asarray(q, dtype=np.float64)
        jump = float(np.max(np.abs(q - prev_q))) if prev_q.size else 0.0
        score = float(r) + 0.25 * max(0.0, jump - 0.30)
        if best is None or score < best[0]:
            best = (score, float(r), q)
    return best[1], best[2]


def adapt_clip(mujoco, model, clip: dict, hfun, fps: float,
               root_gain: float = 0.85, clearance_scale: float = 1.0,
               ik_iters: int = 40) -> tuple[dict, dict]:
    """clip: npz dict with joint_pos/body_pos_w/body_quat_w (+fps).
    hfun(x, y) -> terrain height. Returns (new_clip, diagnostics)."""
    joint_pos = np.asarray(clip["joint_pos"], dtype=np.float64)
    body_pos = np.asarray(clip["body_pos_w"], dtype=np.float64)
    body_quat = np.asarray(clip["body_quat_w"], dtype=np.float64)
    T = joint_pos.shape[0]
    body_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
        for i in range(model.nbody)
    ]
    # npz row j <-> body id j+1 (xpos[1:]); pelvis must be row 0.
    def _row(name: str) -> int:
        return body_names.index(name) - 1

    pelvis_row = _row("pelvis")
    ankles = {"left": _row("left_ankle_roll_link"), "right": _row("right_ankle_roll_link")}
    joint_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        for j in range(model.njnt)
    ]
    free_qadr = None
    actuated = []  # (name, qpos_adr, dof_adr, npz_col)
    for j, name in enumerate(joint_names):
        jtype = int(model.jnt_type[j])
        if jtype == int(mujoco.mjtJoint.mjJNT_FREE):
            free_qadr = int(model.jnt_qposadr[j])
            continue
        actuated.append(
            (name, int(model.jnt_qposadr[j]), int(model.jnt_dofadr[j]),
             len([a for a in actuated]))
        )
    if free_qadr is None:
        raise RuntimeError("model has no free joint (expected G1 root)")
    if len(actuated) != joint_pos.shape[1]:
        raise RuntimeError(
            f"model actuated joints {len(actuated)} != clip joint cols "
            f"{joint_pos.shape[1]} — joint-order assumption violated"
        )
    legs = {}
    for side, prefixes in (
        ("left", ("left_hip", "left_knee", "left_ankle")),
        ("right", ("right_hip", "right_knee", "right_ankle")),
    ):
        legs[side] = [
            a for a in actuated if a[0].startswith(prefixes)
        ]
        if len(legs[side]) != 6:
            raise RuntimeError(f"{side} leg joints matched {len(legs[side])}, expected 6")

    # Recenter xy on the pelvis start; support-aware root lift from
    # stance-weighted foot terrain heights (clearance_raw ~ 0 = stance).
    offset_xy = body_pos[0, pelvis_row, :2].copy()
    _sup_h = np.zeros(T)
    _sup_w = np.zeros(T)
    for _side in ("left", "right"):
        _arow = ankles[_side]
        _axy = body_pos[:, _arow, :2] - offset_xy
        _clr = body_pos[:, _arow, 2] - float(np.min(body_pos[:, _arow, 2]))
        _w = 1.0 / (1.0 + _clr / 0.02)
        _sup_h += _w * np.asarray(hfun(_axy[:, 0], _axy[:, 1]))
        _sup_w += _w
    raise_series = _smooth(_sup_h / np.maximum(_sup_w, 1e-9), fps, 0.5) * root_gain
    root_pos = body_pos[:, pelvis_row].copy()
    root_pos[:, 0] -= offset_xy[0]
    root_pos[:, 1] -= offset_xy[1]
    root_pos[:, 2] += raise_series
    root_quat = body_quat[:, pelvis_row]

    data = mujoco.MjData(model)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    new_joint = joint_pos.copy()
    residuals = []
    # Per-leg targets (ankle xy path preserved; z re-grounded + clearance).
    leg_targets = {}
    for side in ("left", "right"):
        arow = ankles[side]
        ankle_xy = body_pos[:, arow, :2] - offset_xy
        stance_z = float(np.min(body_pos[:, arow, 2]))
        clearance = (body_pos[:, arow, 2] - stance_z) * clearance_scale
        target_z = np.asarray(hfun(ankle_xy[:, 0], ankle_xy[:, 1])) + stance_z + clearance
        leg_targets[side] = np.column_stack([ankle_xy, target_z])

    def _solve_leg(side: str, tgt: np.ndarray, seed_q: np.ndarray):
        """Damped-Jacobian IK for one leg from seed_q (caller arrays are
        not mutated). Returns (resid_m, ankle_pos_after, q_out)."""
        leg = legs[side]
        q_adrs = np.array([a[1] for a in leg])
        d_adrs = np.array([a[2] for a in leg])
        ankle_bid = body_names.index(
            "left_ankle_roll_link" if side == "left" else "right_ankle_roll_link"
        )
        data.qpos[q_adrs] = seed_q
        mujoco.mj_forward(model, data)
        for _ in range(ik_iters):
            err = tgt - data.xpos[ankle_bid]
            if np.linalg.norm(err) < 1e-4:
                break
            mujoco.mj_jacBody(model, data, jacp, jacr, ankle_bid)
            J = jacp[:, d_adrs]
            dq = J.T @ np.linalg.solve(J @ J.T + (0.02 ** 2) * np.eye(3), err)
            nrm = np.max(np.abs(dq)) if dq.size else 0.0
            if nrm > 0.15:
                dq *= 0.15 / nrm
            data.qpos[q_adrs] += dq
            for name, qadr, _dadr, _c in leg:
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
                lo, hi = model.jnt_range[jid]
                if hi > lo:
                    data.qpos[qadr] = np.clip(data.qpos[qadr], lo, hi)
            mujoco.mj_forward(model, data)
        q_out = data.qpos[q_adrs].copy()
        ankle_after = data.xpos[ankle_bid].copy()
        return float(np.linalg.norm(tgt - ankle_after)), ankle_after, q_out

    def _frame_setup(t: int, root_z: float) -> None:
        data.qpos[:] = 0.0
        data.qpos[free_qadr:free_qadr + 3] = (root_pos[t, 0], root_pos[t, 1], root_z)
        data.qpos[free_qadr + 3:free_qadr + 7] = root_quat[t]
        for _name, qadr, _dadr, col in actuated:
            data.qpos[qadr] = joint_pos[t, col]

    def _best_leg(side: str, tgt: np.ndarray, seed_a: np.ndarray,
                  seed_b: np.ndarray):
        r_a, p_a, q_a = _solve_leg(side, tgt, seed_a)
        if r_a <= 0.003:
            return r_a, p_a, q_a
        r_b, p_b, q_b = _solve_leg(side, tgt, seed_b)
        return (r_a, p_a, q_a) if r_a <= r_b else (r_b, p_b, q_b)

    # Frame-major solve with per-frame root-z reconstruction: when a
    # leg target is unreachable from the current root (feet straddling
    # a step, or the smoothed support lift lagging a terrain change),
    # shift the root toward the ankle targets (mean z error, either
    # direction, bounded) and re-solve. Each leg is solved from TWO
    # seeds (previous frame's solution and this frame's raw clip pose)
    # and the better result kept, so a warm start locked onto a bad
    # branch cannot poison later frames. The reconstructed root-z
    # series is smoothed afterwards and legs re-solved at the smoothed
    # root; reported residuals are from that final pass.
    root_raw_z = body_pos[:, pelvis_row, 2].copy()
    leg_warm = {
        side: np.array([joint_pos[0, a[3]] for a in legs[side]], dtype=np.float64)
        for side in ("left", "right")
    }
    root_lo = root_raw_z - 0.18
    root_hi = root_raw_z + 0.30
    pass1_q = np.zeros_like(joint_pos)
    for t in range(T):
        raw_seed = {
            side: np.array([joint_pos[t, a[3]] for a in legs[side]], dtype=np.float64)
            for side in ("left", "right")
        }
        best = {}
        for _root_try in range(5):
            _frame_setup(t, root_pos[t, 2])
            best = {
                side: _best_leg(side, leg_targets[side][t], leg_warm[side],
                                raw_seed[side])
                for side in ("left", "right")
            }
            if max(v[0] for v in best.values()) <= 0.003:
                break
            dz = float(np.mean([
                leg_targets[side][t, 2] - best[side][1][2]
                for side in ("left", "right")
            ]))
            dz = float(np.clip(dz, -0.08, 0.08))
            new_z = float(np.clip(root_pos[t, 2] + dz, root_lo[t], root_hi[t]))
            if abs(new_z - root_pos[t, 2]) < 1e-4:
                break
            root_pos[t, 2] = new_z
        for side in ("left", "right"):
            leg_warm[side] = best[side][2]
            for a, qv in zip(legs[side], best[side][2]):
                pass1_q[t, a[3]] = qv

    # Smooth the reconstructed root z (per-frame search can jitter) and
    # re-solve legs at the smoothed root (seeds: pass-1 per-frame
    # solution, then previous final frame).
    root_pos[:, 2] = _smooth(root_pos[:, 2], fps, 0.02)
    residuals = []
    frame_worst = np.zeros(T)
    leg_warm = {
        side: np.array([pass1_q[0, a[3]] for a in legs[side]], dtype=np.float64)
        for side in ("left", "right")
    }
    for t in range(T):
        _frame_setup(t, root_pos[t, 2])
        seed_prev_pass = {
            side: np.array([pass1_q[t, a[3]] for a in legs[side]], dtype=np.float64)
            for side in ("left", "right")
        }
        for side in ("left", "right"):
            # Continuity-aware pick: both seeds solved fully, scored on
            # resid + jump-from-prev-final penalty (branch flips lose).
            _cands = [
                _solve_leg(side, leg_targets[side][t], seed_prev_pass[side]),
                _solve_leg(side, leg_targets[side][t], leg_warm[side]),
            ]
            r, q = _pick_leg_candidate(
                [(c[0], c[2]) for c in _cands], leg_warm[side]
            )
            residuals.append(r)
            frame_worst[t] = max(frame_worst[t], r)
            leg_warm[side] = q
            for a, qv in zip(legs[side], q):
                new_joint[t, a[3]] = qv

    # Re-FK everything with adapted joints + lifted root.
    new_body_pos = np.zeros_like(body_pos)
    new_body_quat = np.zeros_like(body_quat)
    for t in range(T):
        data.qpos[:] = 0.0
        data.qpos[free_qadr:free_qadr + 3] = root_pos[t]
        data.qpos[free_qadr + 3:free_qadr + 7] = root_quat[t]
        for _name, qadr, _dadr, col in actuated:
            data.qpos[qadr] = new_joint[t, col]
        mujoco.mj_forward(model, data)
        new_body_pos[t] = data.xpos[1:]
        new_body_quat[t] = data.xquat[1:]

    dt = 1.0 / fps
    out = dict(clip)
    out["joint_pos"] = new_joint.astype(np.float32)
    out["joint_vel"] = np.gradient(new_joint, dt, axis=0).astype(np.float32)
    out["body_pos_w"] = new_body_pos.astype(np.float32)
    out["body_quat_w"] = new_body_quat.astype(np.float32)
    out["body_lin_vel_w"] = np.gradient(new_body_pos, dt, axis=0).astype(np.float32)
    out["body_ang_vel_w"] = _quat_diff_angvel(new_body_quat, fps)

    diag = {}
    for side in ("left", "right"):
        arow = ankles[side]
        for tag, bp in (("before", body_pos), ("after", new_body_pos)):
            xy = bp[:, arow, :2] - (offset_xy if tag == "before" else 0.0)
            clr = bp[:, arow, 2] - np.asarray(hfun(xy[:, 0], xy[:, 1]))
            diag[f"{side}_clear_{tag}_p5"] = float(np.percentile(clr, 5))
            diag[f"{side}_clear_{tag}_p50"] = float(np.percentile(clr, 50))
    _root_raise = root_pos[:, 2] - root_raw_z
    diag["root_raise_min"] = float(_root_raise.min())
    diag["root_raise_max"] = float(_root_raise.max())
    _res = np.asarray(residuals) * 1000.0
    diag["ik_resid_mean_mm"] = float(np.mean(_res))
    diag["ik_resid_p50_mm"] = float(np.percentile(_res, 50))
    diag["ik_resid_p95_mm"] = float(np.percentile(_res, 95))
    diag["ik_resid_max_mm"] = float(np.max(_res))
    diag["ik_frac_gt20mm"] = float(np.mean(_res > 20.0))
    diag["ik_frames_bad_gt20mm"] = float(np.sum(frame_worst > 0.02))
    _jstep = (
        np.abs(np.diff(new_joint, axis=0))
        if T > 1
        else np.zeros((1, new_joint.shape[1]))
    )
    diag["joint_step_max_rad"] = float(_jstep.max())
    diag["joint_step_frames_gt035"] = float(np.sum(_jstep.max(axis=1) > 0.35))
    return out, diag


def _load_model(mujoco, xml_path: str | None):
    if xml_path:
        return mujoco.MjModel.from_xml_path(os.path.expanduser(xml_path))
    from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec

    return get_spec().compile()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--motion", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-xml", default=None,
                    help="Menagerie g1.xml (default: mjlab asset-zoo spec)")
    ap.add_argument("--root-gain", type=float, default=0.85)
    ap.add_argument("--clearance-scale", type=float, default=1.0)
    ap.add_argument("--ik-iters", type=int, default=40)
    ap.add_argument("--hf-res", type=float, default=0.05)
    ap.add_argument("--frames", type=int, default=0, help="limit frames (smoke)")
    args = ap.parse_args()

    import mujoco

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from mjlab_train_vision import make_low_terrain

    cfg = make_low_terrain()
    gen = cfg.terrain_generator
    from mjlab.terrains.terrain_generator import TerrainGenerator

    spec = mujoco.MjSpec()
    TerrainGenerator(gen).compile(spec)
    geoms = []
    for g in spec.body("terrain").geoms:
        if int(g.type) == int(mujoco.mjtGeom.mjGEOM_BOX):
            geoms.append(
                (np.asarray(g.pos, dtype=np.float64),
                 np.asarray(g.size, dtype=np.float64),
                 np.asarray(g.quat, dtype=np.float64))
            )
    H, xmin, ymin, hres = rasterize_heightfield(geoms, res=args.hf_res)
    print(
        f"[tcrs] terrain boxes={len(geoms)} heightfield {H.shape[1]}x{H.shape[0]} "
        f"@ {hres}m, top range [{H.min():.3f}, {H.max():.3f}]"
    )

    def hfun(x, y):
        return sample_heightfield(H, xmin, ymin, hres, x, y)

    clip = dict(np.load(os.path.expanduser(args.motion)))
    fps = float(np.asarray(clip["fps"]).reshape(-1)[0])
    if args.frames:
        for k in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w",
                  "body_lin_vel_w", "body_ang_vel_w"):
            if k in clip:
                clip[k] = clip[k][: args.frames]
    model = _load_model(mujoco, args.model_xml)
    out, diag = adapt_clip(
        mujoco, model, clip, hfun, fps,
        root_gain=args.root_gain,
        clearance_scale=args.clearance_scale,
        ik_iters=args.ik_iters,
    )
    for k, v in diag.items():
        print(f"[tcrs] {k}: {v:.4f}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, **out)
    print(f"[tcrs] wrote {args.out} ({out['joint_pos'].shape[0]} frames @ {fps:g} Hz)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
