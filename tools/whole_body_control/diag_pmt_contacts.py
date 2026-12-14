#!/usr/bin/env python3
"""Physical-layer forensics for PMT teacher runs (contact/torque/sink cause).

Companion to diag_pmt_teacher.py: instead of obs/policy internals, prints the
plant side -- scene contact params, foot heights at reset, foot contacts,
actuator saturation -- to answer WHY the robot sinks/falls (engine transfer).

Usage (stdin-piped, same runbook as the other tools):
  docker exec -i -e G1_PMT_ONNX_SHA256=$SHA -e G1_PMT_GAINS_MODE=port g1-sim \
    /glim-gpu-entrypoint.sh python3 - --onnx /tmp/pmt_teacher.onnx \
    --clip /tmp/walk1.npz --seconds 2 --every 10 < diag_pmt_contacts.py
"""
from __future__ import annotations

import argparse
import os
import sys

import mujoco as mj
import numpy as np

_TOOLS = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_REPO = os.path.dirname(_TOOLS)
for p in (_REPO, os.path.join(_REPO, "src", "g1_sim")):
    if p not in sys.path:
        sys.path.insert(0, p)

from g1_sim.simulation import G1Simulation  # noqa: E402

FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
LEG_KEYS = ("hip", "knee", "ankle")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--every", type=int, default=10,
                    help="print every N policy steps (10 = 0.2 s)")
    args = ap.parse_args()
    for path, var in ((args.onnx, "G1_PMT_POLICY"), (args.clip, "G1_PMT_CLIP")):
        if not os.path.isfile(path):
            raise SystemExit(f"not found: {path}")
        os.environ[var] = path
    os.environ["G1_MARS_SCENE"] = "0"

    scene = "/opt/humanoid/models/unitree_g1/scene.xml"
    sim = G1Simulation(scene, motion_mode="physics", locomotion=False)
    if sim.pmt is None:
        raise SystemExit("PMT adapter did not initialise")
    model, data = sim.model, sim.data

    # --- scene / plant snapshot ---------------------------------------
    print(f"[c] timestep={model.opt.timestep} iterations={model.opt.iterations} "
          f"ls_iterations={model.opt.ls_iterations} "
          f"o_solref={np.asarray(model.opt.o_solref)} o_solimp={np.asarray(model.opt.o_solimp)}")
    foot_ids = [int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, b))
                for b in FOOT_BODIES]
    foot_geoms: list[int] = []
    for bid, name in zip(foot_ids, FOOT_BODIES):
        gids = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == bid]
        foot_geoms.extend(gids)
        fr = np.asarray(model.geom_friction[gids[0]]) if gids else np.zeros(3)
        print(f"[c] {name}: z@reset={data.xpos[bid][2]:+.4f} geoms={gids} "
              f"friction={fr[0]:.2f}/{fr[1]:.2f}")
    print(f"[c] foot z@reset: L={data.xpos[foot_ids[0]][2]:+.4f} "
          f"R={data.xpos[foot_ids[1]][2]:+.4f} (0=ground, <0=penetration)")

    # joint-level damping/frictionloss (URDF leftovers would add phase lag
    # vs training/mjlab, which have none) + foot geom detail.
    damp = np.asarray(model.dof_damping)
    fro = np.asarray(model.dof_frictionloss)
    print(f"[c] dof_damping: max={damp.max():.4f} sum={damp.sum():.4f} "
          f"nonzero={int((damp > 0).sum())}/{model.nv} | "
          f"frictionloss: max={fro.max():.4f} nonzero={int((fro > 0).sum())}")
    leg_dof_ids = []
    for bid, name in zip(foot_ids, FOOT_BODIES):
        gids = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == bid]
        for g in gids:
            gtype = int(model.geom_type[g])
            size = np.asarray(model.geom_size[g])
            pos = np.asarray(data.geom_xpos[g])
            fr = np.asarray(model.geom_friction[g])
            # approximate lowest point: box -> z-size2; capsule/sphere -> z-size0
            if gtype == 6:      # mjGEOM_BOX
                bottom = pos[2] - size[2]
            elif gtype in (2, 5):  # SPHERE/CAPSULE (capsule along local z)
                bottom = pos[2] - size[0]
            else:
                bottom = float("nan")
            if gtype == 7:      # mjGEOM_MESH: true lowest vertex in world
                mid = int(model.geom_dataid[g])
                va, vn = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
                v = np.asarray(model.mesh_vert[va:va + vn], dtype=float)
                xmat = np.asarray(model.geom_xmat[g], dtype=float).reshape(3, 3)
                wz = (v @ xmat.T + pos)[:, 2]
                bottom = float(wz.min())
            print(f"[c] foot geom[{g}] type={gtype} size={np.round(size,4)} "
                  f"z={pos[2]:.4f} bottom~{bottom:+.4f} "
                  f"condim={int(model.geom_condim[g])} "
                  f"friction={fr[0]:.2f}/{fr[1]:.2f}/{fr[2]:.2f} "
                  f"solref={np.asarray(model.geom_solref[g])}")

    leg_dofs, leg_limits, leg_kp = [], [], []
    for aid in range(model.nu):
        aname = mj.mj_id2name(model, mj.mjtObj.mjOBJ_ACTUATOR, aid) or ""
        if any(k in aname for k in LEG_KEYS):
            jid = int(model.actuator_trnid[aid, 0])
            leg_dofs.append(int(model.jnt_dofadr[jid]))
            leg_limits.append(float(model.actuator_forcerange[aid, 1]))
            leg_kp.append(float(model.actuator_gainprm[aid, 0]))
    leg_dofs_a = np.asarray(leg_dofs)
    leg_limits_a = np.asarray(leg_limits)
    print(f"[c] leg actuators={len(leg_dofs)} kp=[{min(leg_kp):.2f},"
          f"{max(leg_kp):.2f}] effort=[{leg_limits_a.min():.1f},"
          f"{leg_limits_a.max():.1f}] Nm")

    chunk = max(1, int(round(0.02 / float(model.opt.timestep))))
    max_steps = int(round(args.seconds / 0.02))
    state = {"n": 0, "fell": None}
    real_update = sim.pmt.update

    def tilt_deg() -> float:
        quat = data.qpos[sim._base_qpos_index + 3:sim._base_qpos_index + 7]
        mat = np.zeros(9)
        mj.mju_quat2Mat(mat, quat)
        up = mat.reshape(3, 3)[:, 2]
        return float(np.rad2deg(np.arccos(np.clip(up[2], -1.0, 1.0))))

    def wrapped() -> None:
        real_update()
        state["n"] += 1
        n = state["n"]
        z = float(data.qpos[sim._base_qpos_index + 2])
        if state["fell"] is None and (z < 0.3 or tilt_deg() > 60.0):
            state["fell"] = n * 0.02
        if n % args.every and n != 1 and state["fell"] is None:
            return
        fz = [float(data.xpos[b][2]) for b in foot_ids]
        ncon, foot_ncon, fmax = int(data.ncon), 0, 0.0
        for ci in range(ncon):
            c = data.contact[ci]
            if int(c.geom1) in foot_geoms or int(c.geom2) in foot_geoms:
                foot_ncon += 1
                addr = int(c.efc_address)
                if addr >= 0:
                    fmax = max(fmax, abs(float(data.efc_force[addr])))
        tau = np.abs(np.asarray(data.qfrc_actuator))
        sat = int(np.sum(tau[leg_dofs_a] >= 0.99 * leg_limits_a))
        tmax = float(tau[leg_dofs_a].max()) if leg_dofs else 0.0
        print(f"[c] t={n*0.02:4.2f}s z={z:.3f} tilt={tilt_deg():4.1f} "
              f"foot_z L={fz[0]:+.3f} R={fz[1]:+.3f} ncon={ncon} "
              f"foot_ncon={foot_ncon} foot_fmax={fmax:6.1f}N "
              f"leg_sat={sat}/{len(leg_dofs)} leg_tau_max={tmax:5.1f}Nm"
              + (f"  <-- FELL" if state["fell"] else ""))

    sim.pmt.update = wrapped
    print(f"[c] mode=contacts onnx={args.onnx} clip={args.clip} "
          f"seconds={args.seconds}")
    while state["n"] < max_steps and state["fell"] is None:
        sim.step(chunk)
    if state["fell"] is None:
        print(f"[c] verdict: survived {args.seconds:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
