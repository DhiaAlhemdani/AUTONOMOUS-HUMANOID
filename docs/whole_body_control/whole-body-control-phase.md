# The Whole-Body Control Phase

**A phase plan for Layer 3 — whole-body control with Perceptive BFM (PMT)**

> *From knowing where the robot is to making it move: one motion-tracking
> foundation policy, brought up deliverable-by-deliverable, measured before
> it is believed.*

**Status: approved 2026-12-13 (owner: *"iapprove"*); D1 CLOSED (env
verified, baseline ❌ recorded, velocity-obs hypothesis rejected by
Probe A); D2 design notes recorded — including the owner's policy-role
direction (PMT = main controlling policy, holosoma = temporary) —
implementation next.** Written 2026-12-13 on
`arena/3ce73da6-autonomous-humanoid` (branched from merged `main` at
`8152dbc`). Execution follows the milestones below deliverable-by-deliverable;
PR creation, granularity and merging remain the owner's
say, exactly as in the localization phase.

> **Scope.** Simulation only — our MuJoCo G1 stack, PMT's research codebase,
> and its pretrained checkpoints. Nothing here claims hardware readiness,
> safety, or comparability with published numbers. Ground truth in our
> simulator stays *diagnostic only*: never published into, never consumed
> by any policy.

---

## Chapter 1 — Why this, and the decision

The project's [roadmap](../roadmap.md) reserves Layer 3 as *whole-body
control* and names the desired approach outright:

> `### a. Desired approach: Perceptive-BFM RL`

On 2026-12-13 the owner confirmed both the phase and the specific system:
**Perceptive BFM**, first milestone = *plan document first* (this document),
then deliverable-by-deliverable execution — the same rhythm that closed the
localization phase.

**Selected: [Mondo-Robotics/PMT](https://github.com/Mondo-Robotics/PMT)** —
the official implementation of *Perceptive Behavior Foundation Model*
([project page](https://acodedog.github.io/perceptive-bfm/),
[arXiv:2606.08059](https://arxiv.org/abs/2606.08059), CoRL 2026, BSD-3
license). The alternative sharing the name space —
[Roboparty/P-BFM](https://github.com/Roboparty/P-BFM) (arXiv 2610.15833,
unsupervised-RL variant) — was considered and not selected.

**What Perceptive BFM does.** A single policy takes a *raw kinematic motion
reference* as its command interface and adapts it to terrain from a
robot-centric elevation grid: TCRS synthesizes terrain-conformal references
offline for supervision only, a blind teacher tracks them, and a distilled
vision student imitates the teacher through identity-gated residual paths
that add terrain corrections only where needed. At deployment the raw
reference remains the command; no terrain-conformal reference is supplied.

---

## Chapter 2 — What PMT gives us (repo reconnaissance)

Cloned and read (shallow, LFS blobs skipped — 51 MB) on 2026-12-13:

| Piece | What it is | Why it matters here |
|---|---|---|
| `motion_tracking_rl/` | RL core: network classes (ActorCritic, VisionTransformerActorCritic, …) | loads the `.pt` checkpoints |
| `pmt_tasks/` + `configs/` | ~25 config-composed G1 tasks (robot/terrain/motion/obs/reward/network/algorithm/stage axes) | task catalog for rollouts |
| `scripts/play.py` | rollout any pretrained checkpoint on its task | D1 entry point (Isaac Lab) |
| `scripts/mjlab_eval_pmt_ckpt.py`, `mjlab_view_pmt_ckpt.py` | eval/view a PMT flat checkpoint on the **mjlab** (MuJoCo-Warp) backend | **recommended D1**: lighter than Isaac, MuJoCo-family physics |
| `checkpoints/pretrained/` | 14 validated checkpoints (Git LFS + [HuggingFace mirror `aCodeDog/PMT-assets`](https://huggingface.co/datasets/aCodeDog/PMT-assets) with `SHA256SUMS.txt`) | the policies themselves |
| `sonic_onnx/` | official ONNX release (encoder/decoder) + observation config | proof ONNX is a sanctioned deploy artifact in this project |
| `TCRS/`, `assets/` | MPPI terrain-motion optimizer; 99 raw/optimized demo clip pairs + terrain meshes | later terrain milestones; clip examples for D2 |
| `docs/` | `USAGE.md`, `MJLAB_USAGE.md`, `MOTION_DATA_FORMAT.md`, `ARCHITECTURE.md`, `compat_matrix.md` | the clip schema, backend scope, env-var table |

**Checkpoint map (from `checkpoints/pretrained/README.md`):**

- **Deployable perceptive student:** `ppoft_vision_bigmap_walkdance.pt`
  (stage-3 PPO-finetuned vision student; pairs with the blind teacher
  `walkdance_bigmap_teacher.pt`). *Vision/terrain tasks are Isaac-Lab only —
  no mjlab builder yet.*
- **mjlab-wired flat family:** `multimotionv2_{flat,streaming_flat,adaptive_flat,uniform_flat}.pt`
  and siblings — roll out today on mjlab with `mjlab_eval_pmt_ckpt.py`.
- Training provenance: internal A800 cluster, Isaac Lab / rsl_rl. The repo
  is explicit: *Isaac-trained checkpoints are only a partial zero-shot in
  mjlab; exact cross-engine tracking may need a short fine-tune.*

---

## Chapter 3 — Our integration surface (what already exists)

From `src/g1_sim` (read 2026-12-13):

- **Command interface:** `/g1_sim/joint_position_commands`
  (`sensor_msgs/JointState`) → `node.on_command` — position targets for the
  29-actuator Menagerie G1. This is where a PMT policy must publish.
- **Two precedent adapters** — the pattern to copy:
  - `holosoma_policy.py`: ONNX Runtime session, pinned blob hash, single
    `[1,100] → [1,29]` interface, metadata-carried `dof_names`/`kp`/`kd`,
    name-set validation against the live model.
  - `locomotion.py`: 50 Hz velocity policy, explicit **joint-order
    permutation** (hardware order ↔ policy order), kp/kd arrays, action
    clamps, command watchdog, and an honest docstring about Menagerie-vs-
    training actuator drift.
- **Sensing for later perception:** dual LiDAR (`/g1/lidar/*`, 10 Hz,
  16 beams) + GLIM map topics from the closed localization phase — the
  future source of a torso-centered elevation grid.
- **Truth topics** (`/g1/ground_truth/*`): diagnostic only, same rule as
  before.
- **Measurement culture:** `evaluate_*.py` JSON-line reporters and the
  `tools/glim_diagnostics` standalone pattern — D3 extends this lineage.

---

## Chapter 4 — Milestones (deliverable-by-deliverable)

Each deliverable lands with: code/tests, an honest doc section, a recorded
measurement where one exists, and CI green. PRs remain the owner's call.

### D1 — Environment + pretrained rollout *(first, after approval)*

Bring PMT up on the laptop and roll out a pretrained checkpoint.

- **Recommended path:** mjlab (MuJoCo-Warp) env + PMT editable install →
  `scripts/mjlab_eval_pmt_ckpt.py` on `multimotionv2_flat.pt` (flat family,
  mjlab-wired) → record the printed tracking error (joint-pos err, rad).
- **Alternative/parallel:** Isaac Lab env (large install; RTX 2060 is
  minimum-class) — required later anyway for the *vision* student.
- **Assets:** `hf download aCodeDog/PMT-assets` (checksum-verify) +
  `scripts/download_robot_assets.py` (SHA-pinned, ~181 MB expanded).
- **Acceptance:** checkpoint rolls out; environment + versions documented
  in this file's record section; first numbers captured with engine, task,
  clip, and rate stated. Caveat carried into the record: *cross-engine
  zero-shot is partial by PMT's own documentation.*

### D2 — Adapter into `g1_sim`

Run a PMT policy inside **our** simulator on flat ground.

- New adapter following the `holosoma_policy`/`locomotion` patterns:
  reference-clip player (`.npz` per `MOTION_DATA_FORMAT.md`), observation
  builder (proprioception + reference window [+ elevation grid when D4
  comes]), policy session (`.pt` via exported ONNX, or torch if export is
  not viable — see risks), publishing to
  `/g1_sim/joint_position_commands` at the policy's rate.
- Joint-order mapping: Menagerie ↔ PMT's Isaac-Lab BFS order — reuse the
  permutation discipline from `locomotion.py`; verify by forward kinematics
  like PMT's own mjlab conversion check.
- **Acceptance:** robot tracks a walk reference flat-ground for a stated
  duration without falling; adapter docstring records engine/actuator
  drift caveats exactly as `locomotion.py` does; sim-only warnings intact.

### D3 — Measurement tool + first recorded measurement

The deliverable that makes D2 *believable* — localization-phase style.

- `tools/whole_body_diagnostics/` (or `evaluate_*` node, whichever fits):
  compares the **command reference** against `/joint_states` + base state
  and emits JSON: joint tracking error (mean/max, rad), root
  velocity/heading error vs reference, foot-slide, contact timing
  deviations — aligned with the paper's reported metric families where our
  data allows.
- **Honesty rules (binding):** metrics are *vs the command reference*, not
  vs ground truth; every number states engine, asset version, clip, control
  rate, kp/kd, and sim-to-sim caveats; no comparison to paper numbers
  (different physics, assets, and clips); single-run, re-measure before
  reusing.
- **Acceptance:** tool + tests + JSON sample + first measurement recorded
  in this document, with all parameters stated.

### D4 — Perceptive input in our stack *(after D3)*

Make the "perceptive" half real here: produce a torso-centered elevation
grid for the policy from our LiDAR/GLIM stack, add a terrain scene in
`g1_sim`, and run a blind-vs-perceptive comparison (the paper's
zeroed-grid probe, restated for our sim). Scope confirmed with the owner
before starting.

### D5 — Training / fine-tune *(parked)*

Only if D2/D3's transfer measurement shows zero-shot is insufficient
(PMT documents exactly this risk). Isaac Lab training on local hardware is
out of scope (paper/A800-class compute); roadmap Layer 4
(*train off-robot → ONNX → ROS 2*) governs if/when this un-parks.

---

## Chapter 5 — Measurement methodology (phase-wide)

Carried over from the localization phase, adapted to tracking:

1. **Reference discipline.** Tracking error is measured against the
   *command reference* (the raw clip the policy was given) — state that
   explicitly with every number; it is not absolute truth and not the
   paper's evaluation harness.
2. **Environment stamp.** Engine (g1_sim MuJoCo / mjlab / Isaac), robot
   asset (Menagerie pin vs PMT description), clip identity, control rate,
   kp/kd, and checkpoint file go in every recorded measurement.
3. **No cross-engine number-mixing.** A number from mjlab never sits in a
   table with a number from g1_sim; paper numbers never sit in our tables.
4. **JSON artifacts + recorded prose.** Tools print machine-readable
   reports; this document records the human reading with caveats.
5. **Single-run honesty.** Every record says what it cannot tell you.

---

## Chapter 6 — Risks & open questions

| # | Risk / question | Status |
|---|---|---|
| 1 | **Joint ordering** — three orders in play: Menagerie MJCF, PMT Isaac-Lab BFS, hardware. PMT ships `pmt_npz_to_mjlab.py` for BFS↔MJCF; we need Menagerie↔BFS. | Mechanism exists (`locomotion.py` pattern); verify by FK in D2 |
| 2 | **Checkpoint → runnable artifact in g1_sim.** `.pt` needs torch; sim image has ONNX Runtime only. ONNX export of the vision student is not shipped (SONIC is the only official ONNX). | Decide in D1/D2: export ourselves in a dev env vs torch-in-image |
| 3 | **Engine transfer is three-way now:** Isaac-trained → (mjlab) → our Menagerie MuJoCo. PMT documents partial zero-shot even engine-to-engine. | Quantified honestly by D3, not assumed away |
| 4 | **Elevation grid mismatch.** Training grid is torso-centered, dense, control-rate; our LiDAR is 10 Hz, 16-beam, sparse; GLIM map throttles/decays. | Design question for D4 — flat-ground D1–D3 unaffected |
| 5 | **Policy rate.** PMT configs show `sim_dt 0.005 × decimation 4` marked `TODO(real value)`; the product is 0.02 s → **50 Hz**, the same rate as our walking adapter (an earlier note here wrote 25 Hz — arithmetic slip, corrected 2026-12-13). | Pin the real rate from code in D1; publish at that rate in D2 |
| 6 | **Compute.** Isaac Lab install is large; RTX 2060 is entry-class; mjlab (Warp) is the lighter path. Training is cluster-class (D5 parked). | D1 chooses mjlab-first |
| 7 | **Assets & mirrors.** Checkpoints are LFS pointers until fetched from HuggingFace/Drive; robot archive is external (SHA-pinned). | Documented commands in D1 |
| 8 | **Config honesty quirks.** PMT configs carry `TODO(real value)` comments; provenance notes disclaim exact transfer. | Read code, not comments, when pinning parameters |

---

## References

- Roadmap: [docs/roadmap.md](../roadmap.md) — Layer 3a (this phase), Layer 4 (training/deployment pattern)
- PMT: [github.com/Mondo-Robotics/PMT](https://github.com/Mondo-Robotics/PMT) · [project page](https://acodedog.github.io/perceptive-bfm/) · [arXiv:2606.08059](https://arxiv.org/abs/2606.08059)
- Assets mirror: HuggingFace dataset `aCodeDog/PMT-assets`
- mjlab: [github.com/mujocolab/mjlab](https://github.com/mujocolab/mjlab) (PMT `docs/MJLAB_USAGE.md` is the how-to)
- Clip schema: PMT `docs/MOTION_DATA_FORMAT.md` (Isaac-Lab BFS order trap included)
- Our precedents: `src/g1_sim/g1_sim/holosoma_policy.py`, `src/g1_sim/g1_sim/locomotion.py`
- Localization phase record: [docs/localization/localization-phase.md](../localization/localization-phase.md) — the rhythm this phase reuses

---

## Record

### 2026-12-13 — Plan approved; D1 issued

Owner: *"iapprove"* — this plan is binding; execution starts with D1.

**D1 — Environment + pretrained rollout (runbook, laptop).**
The build sandbox has no GPU, no Git-LFS egress, and no Google Storage
route, so the rollout runs on the laptop (as the plan anticipated); the
sandbox validated every command below against the cloned repo first
(eval-script flags, clip paths, venv split, and which downloads the mjlab
path does *not* need — `download_robot_assets.py` is Isaac-only).

```bash
# 0) one-time: HuggingFace CLI (assets mirror host)
python3 -m pip install -U "huggingface_hub[cli]"

# 1) clone PMT — separate from the project repo, no mixing
git clone https://github.com/Mondo-Robotics/PMT.git ~/PMT
cd ~/PMT

# 2) checkpoints + demo clips (Git-LFS content lives on the HF mirror),
#    checksum-verify, then copy into the checkout
hf download aCodeDog/PMT-assets --repo-type dataset --local-dir /tmp/PMT-assets
(cd /tmp/PMT-assets && shasum -a 256 -c SHA256SUMS.txt)
rsync -a /tmp/PMT-assets/assets /tmp/PMT-assets/checkpoints /tmp/PMT-assets/TCRS ~/PMT/
# guard against silent LFS pointers (each file must be far larger than ~133 bytes):
ls -la ~/PMT/checkpoints/pretrained/multimotionv2_flat.pt   # expect ~7.5 MB
find ~/PMT/assets/motions -name "*_raw.npz" | head -3      # expect real sizes

# 3) mjlab gets its OWN venv; PMT installs editable into it
python3 -m venv ~/mjlab-venv
source ~/mjlab-venv/bin/activate
python -m pip install -U pip
python -m pip install mjlab
python -m pip install -e ~/PMT        # provides motion_tracking_rl; run scripts from ~/PMT

# 4) pick a shipped flat-retargeted demo clip and remap it to mjlab order
cd ~/PMT
CLIP=$(find assets/motions/terrain_mocaphouse/walk_dance1sub2start/raw -name "*_raw.npz" | head -1)
echo "clip: $CLIP"
python scripts/pmt_npz_to_mjlab.py "$CLIP" /tmp/eval_clip_mjlab.npz

# 5) evaluate the pretrained flat checkpoint (mjlab backend)
python scripts/mjlab_eval_pmt_ckpt.py \
  --ckpt checkpoints/pretrained/multimotionv2_flat.pt \
  --motion /tmp/eval_clip_mjlab.npz --steps 200 --num-envs 16

# 6) versions for the record
python -m pip show mjlab torch warp-lang | grep -E "^(Name|Version)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
```

**Acceptance (D1):**

1. Checkpoint rolls out — finite joint/anchor/body tracking errors printed
   (expected shape: `[track] joint_pos err mean=… rad final=…`).
2. Versions recorded below (mjlab, torch, warp-lang, GPU, driver).
3. First numbers captured with engine, task, clip, and rate stated, plus
   the standing caveat: *cross-engine zero-shot is partial by PMT's own
   documentation* — these numbers are **mjlab-vs-clip**, not paper numbers
   and not g1_sim numbers.

### 2026-12-13 — D1 results: first pretrained rollout (baseline ❌)

Laptop run, output verbatim-recorded below. Environment table from the
run itself: 16 envs, `cuda:0` (NVIDIA GeForce RTX 2060, driver
595.112.07), physics step 0.005 s, **environment step 0.02 s → 50 Hz
policy rate** (this pins the config's `TODO(real value)` pair: 0.005 ×
decimation 4 = 0.02 s; *correction 2026-12-13: earlier recorded here as
25 Hz — 1/0.02 s = 50 Hz, arithmetic slip caught while building D2*), actor obs 286 (command 58 / anchor 3+6 / body 42+84 /
base vel 3+3 / joint 29+29 / actions 29), action term `joint_pos` (29),
command term `MotionCommand`. Software: mjlab 1.6.1, torch 2.15.0,
warp-lang 1.20.1.

- Checkpoint: `checkpoints/pretrained/multimotionv2_flat.pt`
  (ActorCritic MLP, 20k iters, train reward 40.9)
- Clip: first `*_raw.npz` shipped under
  `assets/motions/terrain_mocaphouse/walk_dance1sub2start/raw`
  (walk_dance family; stem resolved 2026-12-13 — D2's step 2 reran the
  same `find … | head -1` and got
  `walk_with_dance1_subject2_arms_f30_round_0019_dx+7.900_dy+19.630_dyaw-0.3163_raw.npz`)
- Eval: `mjlab_eval_pmt_ckpt.py --steps 200 --num-envs 16` (mjlab backend)

| metric | mean | final | script threshold | verdict |
|---|---|---|---|---|
| joint_pos err | **0.7542 rad** | 0.7050 | < 0.3 rad | **FAIL** |
| anchor_pos err | 0.3183 m | 0.5993 | reported only | — |
| body_pos err | **0.0514 m** | 0.0528 | < 0.3 m | PASS |

**`PHASE D: DOES NOT TRACK ❌ (joint 0.754 rad, body 0.051 m)`** — the
script's verdict needs joint mean < 0.3 *and* body mean < 0.3; its own
comment notes a tracking policy should hold joint error well under the
~0.6 rad zero-action drift, and ours sits above that line.

**Reading (single run; three causes are confounded — probes below):**

1. **Velocity-obs convention.** By default the policy sees mjlab's
   `base_lin/ang_vel` obs slices; PMT trains with root-frame velocities.
   The eval ships `--root-frame-basevel`, which patches obs[193:199] with
   `robot.data.root_link_{lin,ang}_vel_b`. *Probe A issued* (below).
2. **Clip style out-of-distribution.** `multimotionv2_flat` trains on
   LaFAN walk clips (not shipped publicly); the shipped raw clips are
   arm-heavy `walk_dance` retargets. Tight body tracking (5 cm) alongside
   huge joint deviation is consistent with following gross locomotion
   while missing the dance/arm style — the tracked-body set can stay
   close while wrist/shoulder joints diverge. Cannot be isolated without
   LaFAN clips (not in the public asset bundle).
3. **Cross-engine zero-shot** (Isaac Lab → mjlab) — the partial
   zero-shot PMT's own docs warn about.

What is *not* in doubt: the environment is healthy — finite rollout,
MJCF↔BFS ordering bridge intact (5 cm body error would be garbage
otherwise), checkpoint + normalizer load, kernels compiled on the RTX
2060. The ❌ is a tracking-fidelity question, exactly what D1 exists to
surface before D2 builds an adapter on top of it.

**D1 acceptance: met** — rollout ✓, versions ✓, numbers stamped with
engine/clip/rate + cross-engine caveat ✓. Baseline recorded.

**Probe A (issued):** same command plus `--root-frame-basevel` —
separates hypothesis 1 from 2/3:

```bash
source ~/mjlab-venv/bin/activate && cd ~/PMT
python scripts/mjlab_eval_pmt_ckpt.py \
  --ckpt checkpoints/pretrained/multimotionv2_flat.pt \
  --motion /tmp/eval_clip_mjlab.npz --steps 200 --num-envs 16 \
  --root-frame-basevel
```

_Record the three `[track]` lines and the verdict; append here with the
clip stem from the original run's `clip:` echo._

**Probe A results (2026-12-13):** joint_pos err mean **0.7731 rad**
(baseline 0.7542), anchor_pos 0.2925 m (baseline 0.3183), body_pos
0.0527 m (baseline 0.0514) — verdict unchanged: `DOES NOT TRACK ❌`.
Patching obs[193:199] with root-frame velocities moved everything by
noise-level amounts. **Hypothesis 1 (velocity-obs convention) rejected.**
Remaining confounded pair: LaFAN-vs-walk_dance style OOD, and the
Isaac→mjlab engine gap — not separable with publicly shipped assets
(LaFAN-retargeted clips are not in the bundle).

### D1 — CLOSED

Acceptance met: rollout finite ✓, versions stamped ✓, numbers recorded
with engine/clip/rate + cross-engine caveat ✓, one diagnostic probe
falsified the cheapest hypothesis ✓. Baseline stands as: **mjlab zero-shot
of `multimotionv2_flat.pt` on a shipped walk_dance raw clip tracks bodies
at ~5 cm but joints at ~0.77 rad — g1_sim expectations for D2/D3 are set
from this baseline, not from the paper.** Clip-stem trivia: **resolved**
2026-12-13 — D2's rerun of the runbook's `find … | head -1` yields
`walk_with_dance1_subject2_arms_f30_round_0019_dx+7.900_dy+19.630_dyaw-0.3163_raw.npz`
(same command, same tree → same file as D1).

### D2 design notes (recorded 2026-12-13, before implementation)

Decisions:

1. **Policy artifact = ONNX**, exported on the laptop from
   `multimotionv2_flat.pt` using mjlab-venv's torch (the sim image ships
   ONNX Runtime only — `holosoma_policy.py` precedent). Export bakes the
   obs normalizer (`actor_obs_normalizer._mean/_std`) into the graph:
   contract `obs [1,286] → action [1,29]`, **BFS joint order inside the
   graph**, mirroring the eval's weight loading (actor layers
   0/2/4/6 = 512/256/128 ELU).
2. **Control rate 50 Hz** (env step 0.02 s = physics 0.005 × decimation 4;
   *corrected from an earlier "25 Hz" note: 1/0.02 s = 50 Hz, and the flat
   clips are 50 fps, so exactly one clip frame advances per policy step*).
   The adapter runs **in-loop** through `G1Simulation.step()` exactly like
   the locomotion policy — a deliberate deviation from the milestone's
   `joint_position_commands` wording, because the observation needs body
   world poses every step (recorded at build below). The `actions` obs
   slice is the previous 50 Hz action (zeros at start).
3. **Joint order bridged by NAME** at the adapter boundary
   (BFS list from the eval script vs Menagerie names — same
   `side_joint_joint` vocabulary as `locomotion.py`; set-equality check
   before permutation, holosoma discipline).
4. **Clip for D2 = the same walk_dance raw clip as D1** so mjlab and
   g1_sim numbers are an engine-to-engine pair on identical
   checkpoint+clip (still not paper numbers; still caveated).
5. **Velocity obs: root-frame convention** (probe showed insensitivity;
   follow PMT's documented training convention anyway).
6. **Role (owner direction, 2026-12-13):** PMT = main controlling policy;
   holosoma = temporary localization-phase walker, fallback until the
   handover, retirement later and explicit.

**286-dim observation spec** (extracted from `mjlab_eval_pmt_ckpt.py`'s
layout comment + `pmt_tasks/mdp/observations.py` + `commands.py`; joint
slices in BFS order):

| slice | dims | content | frame / semantics |
|---|---|---|---|
| 0:58 | 58 | reference `joint_pos`(29) + `joint_vel`(29) at the current command time step | clip values, BFS order |
| 58:61 | 3 | motion anchor position | `subtract_frame_transforms(robot_anchor ← motion anchor)` |
| 61:67 | 6 | motion anchor orientation | rotation matrix, **first two columns** (6D) |
| 67:109 | 42 | 14 tracked robot body positions | in robot-anchor frame; anchor = `torso_link` |
| 109:193 | 84 | 14 tracked body orientations | 6D (first two columns) |
| 193:196 | 3 | base linear velocity | root-frame (decision 5) |
| 196:199 | 3 | base angular velocity | root-frame (decision 5) |
| 199:228 | 29 | robot joint positions **minus default** (`qpos − KNEES_BENT`; mjlab `joint_pos_rel`) | BFS order |
| 228:257 | 29 | robot joint velocities | BFS order |
| 257:286 | 29 | previous action | BFS order |

Tracked bodies (14, from `TRACKED_BODY_NAMES`): `pelvis`,
`left/right_hip_roll_link`, `left/right_knee_link`,
`left/right_ankle_roll_link`, `torso_link`,
`left/right_shoulder_roll_link`, `left/right_elbow_link`,
`left/right_wrist_yaw_link`. Robot anchor = `torso_link`.

**D2 open items:** verify the 14 body names + 29 joint names against the
Menagerie MJCF at implementation time (URDF-derived names should match;
verify, don't assume); clip start initialization (policy begins at clip
t=0 with zero previous-action); clip stem trivia above.

### 2026-12-13 — Owner direction: policy roles

Verbatim: *"The main controlling policy is Perceptive-BFM, while holosoma
was a temporary solution through the localization phase until we move on
to the whole-body control phase."*

Recorded consequences:

1. **Perceptive-BFM (PMT) is the project's main controlling policy**
   going forward — the WBC phase's adapter is the new control path, not a
   side experiment.
2. **`holosoma_policy` is a temporary localization-phase walker.** It
   stays functional until the PMT adapter proves itself (D2 tracks; D3's
   first measurement recorded) because nothing else walks the sim today
   — disabling it before then would break the Mars/GLIM runbooks and the
   `native_ray` smoke test (which asserts it).
3. **Handover:** at D2-acceptance + D3-recorded, PMT becomes the default
   controlling policy of the sim (`G1_LOCOMOTION_POLICY`-style switch or
   an adapter launch flag — exact wiring at implementation). Holosoma
   then remains fallback-only until the owner retires it; **removal is an
   explicit PR, owner's say**, not an assumption of this phase.

### 2026-12-13 — D2 build: adapter implemented (awaiting laptop run)

Deliverables (this branch):

- `tools/whole_body_control/export_pmt_onnx.py` — laptop-run exporter:
  rebuilds the eval MLP (512/256/128 ELU), loads `actor.0/2/4/6` weights
  plus `actor_obs_normalizer._mean/_std`, bakes normalization into the
  graph (`obs [1,286] → action [1,29]`, BFS inside), exports opset-17
  ONNX, prints the SHA256, and asserts a torch-vs-ONNXRuntime parity
  below 1e-4.
- `src/g1_sim/g1_sim/pmt_policy.py` — the in-loop adapter: clip player
  (50 fps, one frame per 0.02 s policy step, wraps), 286-dim obs builder
  per the spec table, ONNX Runtime session (name/shape checks, optional
  `G1_PMT_ONNX_SHA256` pin), BFS↔Menagerie mapping **by name** (29 joints,
  14 tracked bodies, anchor — all resolved at init, fail-loud), mjlab
  actuator port, and `tracking_errors()` (joint/anchor/body, same
  definitions as `mjlab_eval_pmt_ckpt.py`).
- `src/g1_sim/g1_sim/simulation.py` — wiring: `G1_PMT_POLICY` (ONNX path)
  + `G1_PMT_CLIP` (npz path) enable the tracker; mutually exclusive with
  `locomotion` (both on → `ValueError`); the `set_positions` guard is
  extended; `step()` drives either controller through the same
  `period_steps` machinery.
- `tools/whole_body_control/run_pmt_acceptance.py` — headless acceptance
  run: one clip pass (or `--seconds`), per-second joint/anchor/body log,
  fall watch (pelvis z < 0.30 m or tilt > 60°), verdict using the mjlab
  eval's thresholds (joint mean < 0.3 rad AND body mean < 0.3 m), JSON
  env stamp, exit code 0/2/3.
- `tests/test_pmt_policy.py` — 20 ROS-free tests (constants, actuator
  group table, quaternion/6D math, obs slice assembly, clip validation,
  sha256).

Build-time findings (they sharpen the spec above):

1. `joint_pos`/`joint_vel` obs are **relative to default** — mjlab's
   critic terms use `joint_pos_rel` (`qpos − KNEES_BENT`), not raw qpos.
2. The `body_pos`/`body_ori` slices are the **robot's own** tracked
   bodies in the robot-anchor frame (clean proprioception — training
   noise is applied only to the joint slices), not the reference's body
   cloud; the reference enters through the command and anchor slices.
3. mjlab `JointPositionAction`: `target = KNEES_BENT + scale·action`
   with `scale = 0.25·effort/stiffness` per joint; actions are **not
   clipped**.
4. The actuator port sets per joint: kp/kd from mjlab's motor groups
   (5020 family, 7520×2 hips/knees, 2×5020 waist/ankle), `jnt_armature`
   = reflected rotor inertia, `ctrllimited = 0` (setpoints may leave the
   joint range, as in mjlab), `forcerange = ±effort_limit`.
5. Init pose = **clip t=0** (root from the clip's pelvis, joints from the
   clip), zero base velocity, previous action zeros; ctrl starts at
   KNEES_BENT targets.
6. Base velocity obs = free-joint qvel in the body-local frame — already
   the root-frame convention (decision 5); Probe A's patch and the
   default reading are the same quantity here.

Test evidence: 20/20 new tests pass; full local suite **343 passed**
with the same 14 pre-existing env-only failures (the sandbox lacks
`/opt/humanoid/models/unitree_g1/scene.xml` — CI is the authority).

Status: **implemented; first acceptance run recorded below** (fell at
2.85 s — baseline-bound, reading in the run record).

**D2 runbook (laptop — export, then acceptance).** The tools are not on
`main`; step 0 pulls this branch.

```bash
# 0) pull this branch (the D2 tools are not on main)
cd ~/AUTONOMOUS-HUMANOID
git pull --ff-only origin arena/3ce73da6-autonomous-humanoid

# 1) export the ONNX (the mjlab venv from the D1 runbook has torch)
source ~/mjlab-venv/bin/activate
python -m pip install -q onnx onnxruntime        # once
mkdir -p ~/g1_pmt
python tools/whole_body_control/export_pmt_onnx.py \
  --checkpoint ~/PMT/checkpoints/pretrained/multimotionv2_flat.pt \
  --out ~/g1_pmt/pmt_flat_policy.onnx 2>&1 | tee ~/g1_pmt/export.log
grep sha256 ~/g1_pmt/export.log

# 1b) start the sim container in ITS OWN terminal and leave it attached
#     (run-glim-mars.sh is --rm -it foreground by design); run steps 2-5
#     in a SECOND terminal:
#       cd ~/AUTONOMOUS-HUMANOID
#       ./docker/run-glim-mars.sh --image autonomous-humanoid:glim-gpu

# 2) the SAME raw walk_dance clip D1 used (BFS order, 50 fps — not the
#    mjlab-remapped derivative)
CLIP=$(find ~/PMT/assets/motions/terrain_mocaphouse/walk_dance1sub2start/raw -name "*_raw.npz" | head -1)
echo "clip: $CLIP"
cp "$CLIP" ~/g1_pmt/walk_dance_raw.npz
ls -la ~/g1_pmt/

# 3) preflight inside the sim container
docker --context default exec g1-sim /glim-gpu-entrypoint.sh \
  python3 -c "import g1_sim, onnxruntime; print('preflight OK:', g1_sim.__file__)"

# 4) stage artifacts and run the acceptance (one full clip pass)
docker --context default cp ~/g1_pmt/pmt_flat_policy.onnx g1-sim:/tmp/pmt_flat_policy.onnx
docker --context default cp ~/g1_pmt/walk_dance_raw.npz g1-sim:/tmp/walk_dance_raw.npz
SHA=$(sed -n 's/.*G1_PMT_ONNX_SHA256=//p' ~/g1_pmt/export.log)
docker --context default exec -i -e "G1_PMT_ONNX_SHA256=$SHA" g1-sim \
  /glim-gpu-entrypoint.sh python3 - \
  --onnx /tmp/pmt_flat_policy.onnx \
  --clip /tmp/walk_dance_raw.npz \
  --log /tmp/pmt_acceptance.json \
  < tools/whole_body_control/run_pmt_acceptance.py
echo "acceptance exit=$?"

# 5) pull the JSON log out for the record
docker --context default cp g1-sim:/tmp/pmt_acceptance.json ~/g1_pmt/pmt_acceptance.json
ls -la ~/g1_pmt/
```

_Paste the full output of steps 1, 3 and 4 here; the `[pmt] VERDICT: …`
line plus the means line become the D2 acceptance record._

### 2026-12-13 — D2 first acceptance run: baseline transfers; FELL at 2.85 s

Full pipeline executed on the laptop (export → parity → container run).
Environment stamp from the run (`~/g1_pmt/pmt_acceptance.json`): python
3.12.3, mujoco 3.3.7, onnxruntime 1.20.1, scene
`/opt/humanoid/models/unitree_g1/scene.xml`, ONNX sha256
`e8423eac4c96bca61d271efd9fd0216b48098dc46b72922280e11c241f91f6d4`
(torch-vs-ORT parity 2.861e-06), clip
`walk_with_dance1_subject2_arms_f30_round_0019_dx+7.900_dy+19.630_dyaw-0.3163_raw.npz`
(1500 frames @ 50 fps = 30.0 s), physics timestep 0.002 s, policy
period 0.02 s (**50 Hz**), started 2026-12-13T20:37:05Z.

| t (s) | joint err (rad) | anchor err (m) | body err (m) | pelvis z (m) |
|---|---|---|---|---|
| 0.05 | 0.3531 | 0.0095 | 0.0349 | 0.787 |
| 1.00 | 0.7573 | 0.2870 | 0.0511 | 0.797 |
| 2.00 | 0.7802 | 0.4459 | 0.0590 | 0.790 |
| 2.85 | **FELL** (z < 0.30 m or tilt > 60°) → exit 3 | | | |

**`VERDICT: FELL ❌ at t=2.85 s`** (acceptance: 30 s without falling).

**Reading:**

1. **The adapter reproduces the mjlab baseline almost exactly.** Body
   error 5.1 → 5.9 cm against mjlab's 5.1 cm; joint error 0.76–0.78 rad
   against mjlab's 0.75–0.77 rad; anchor drift of the same order (0.45 m
   by t=2 vs mjlab's 0.32 → 0.60 m over 4 s). The 286-dim obs, BFS
   mapping, action scaling and the ported PD therefore behave like the
   eval — design decision 4's engine-to-engine pair did its job:
   **g1_sim inherits D1's ❌, it does not invent a new failure.**
2. **Acceptance not met — the fall is the third-engine gap on top of a
   non-tracking policy.** mjlab held this clip for 4 s (200 steps) with
   body error still ~5 cm at the end; g1_sim buckles at 2.85 s with the
   joint error sitting at ~0.78 rad (above the ~0.6 rad zero-action
   drift line PMT's own eval comment cites). Menagerie model + ported
   actuator constants vs mjlab's g1.xml is the plausible earlier-collapse
   cause; a `--hold-default` probe (bypass policy, hold KNEES_BENT
   targets) was added to the runner to demonstrate the PD port holds
   stance on its own.
3. **No alternative walk clip exists in the public bundle.** The assets
   ship exactly one family — 99 `walk_with_dance1_subject2_arms_f30_*`
   raw variants under `terrain_mocaphouse/walk_dance1sub2start`
   (arm-dance style; the LaFAN walk clips the policy trained on are not
   public, per D1). The flat checkpoint family is all Isaac-trained
   (documented partial zero-shot in mjlab). **With shipped assets,
   strict D2 acceptance is bounded by D1's baseline.**

**Status: D2 implementation complete, first run recorded, acceptance
NOT met (baseline-bound).** Disposition options put to the owner:
(a) run the `--hold-default` PD probe for the stability line;
(b) proceed to D3 (measurement tool) per plan order — recommended, since
D3's stamped measurements are the plan's instrument for exactly this
transfer question; (c) owner-directed checkpoint experiment (flat family
shares the Isaac→mjlab gap; the walk-dance student `ppoft_vision_bigmap_walkdance.pt`
is vision-conditioned → D4 scope).


## D2 diagnosis (E1-E4): two failure channels (2026-12-13)

The first acceptance run fell at 2.85 s on a walk-dance clip. Four probes
partitioned the causes into two independent channels:

**Channel A - the tracking error (joint 0.75-0.78 rad) is upstream (clip style
OOD).** E1 per-joint breakdown: pre-fall group means are small and arms-
dominant - legs 0.0915, arms 0.1404, waist 0.0762 rad - with the worst
offenders all wrist/shoulder joints; the aggregate 0.75 rad is the 29-joint
L2. Clip ROM (local, 1500 frames): arm joints swing 1.6-2.83 rad (left_wrist
roll 2.827, shoulders 2.2-2.7) while legs top out at 1.41 and waist 0.36 -
the arm-dance style is measured, not guessed. mjlab's independent run showed
the same aggregate error (0.7542 vs 0.7573) with none of our code, so the
checkpoint-vs-clip gap stands unchanged from D1.

**Channel B - the fall is our actuator port (integration), not the policy.**

| probe | gains | result |
|---|---|---|
| E2 hold KNEES_BENT, 10 s | ported | FELL 1.00 s |
| E3 hold model's own `stand` keyframe | ported | FELL 1.25 s (z 0.79 -> 0.70 sag) |
| E4 hold `stand` keyframe, same start | **stock** | **stood 10 s, z locked 0.792** |

Stock actuator config (`g1.xml` default class): `kp=500 dampratio=1`,
`armature=0.01`, forcerange +/-88/139/50/25... (identical to the mjlab values
we ported - the efforts were never the problem). The ported gain values
(kp 15-99, kd 1-6.4, armature J-based) are 5-30x softer than this model's
tuning: stance sags, CoM shifts, robot tips. A dynamic policy masks soft
gains by re-targeting 50x/s (why walking can look fine at kp=25); a static
hold exposes them.

**Fix applied:** actuator gains now default to Menagerie stock
(`G1_PMT_GAINS_MODE=stock`, the E4-proven configuration); the mjlab
transplant remains available under `G1_PMT_GAINS_MODE=port` for bisects.
Forcerange stays at stock values in both modes (they match mjlab exactly).

**Consequences:** (1) E1 was measured on a collapsing plant - all policy runs
must be re-executed on stock gains before any acceptance verdict; (2) the
zero-shot style baseline (mjlab 0.75 rad DOES NOT TRACK) still bounds D2's
ceiling - fixing the plant fixes the fall, not the clip mismatch; (3) the
disposition question (D3 order vs iteration) stays with the owner after the
re-run.

### External evidence (web research, 2026-12-13)

- **The port is training-faithful.** PMT's own Isaac training robot cfg
  (`pmt_tasks/robots/g1.py`) uses exactly the transplanted constants:
  `stiffness = armature * (2*pi*10Hz)^2` -> 14.26 / 40.31 / 99.34 / 16.85,
  `damping = 2 * 2 * armature * 2*pi*10`, the same four armatures
  (0.00361 / 0.01018 / 0.02510 / 0.00425), the same effort limits, the same
  action-scale formula (0.25*effort/stiffness), and the same init pose
  (z=0.78, KNEES_BENT). Stock kp=500 is 5-30x off the policy's training
  plant; soft gains are in-distribution, stock is not.
- **PMT docs/MJLAB_USAGE.md:** "Checkpoints do not transfer for free - two
  physics engines, two policies. An Isaac-trained policy is only a partial
  zero-shot in mjlab (stays upright, positive reward, body tracked - but not
  deployment-grade). Exact tracking needs a short fine-tune." D1/D2's
  fingerprint (body ~5 cm, joints ~0.75 rad, upright for seconds) IS this
  documented partial transfer, not an integration bug.
- **Sim-to-sim study** (earosenfeld/humanoid-locomotion-sim2sim): for
  Isaac->MuJoCo G1 transfer, matching **armature** to the training value was
  the dominant gap lever (Menagerie 0.01 vs training 0.03 -> 0.63 vs
  0.80 m/s); joint friction made no measurable difference; one policy step
  of action delay caused 20% falls unless training randomized delay.
- **Menagerie now ships `g1_mjlab.xml`** (PR #343, merged 2026-10-20):
  mjlab's model with capsule feet, refined colliders, and no baked
  actuators - a candidate closer plant if the image carries it.
- **Real G1 hardware gains** (Unitree tables): hip 100/2.5, knee 150/4,
  ankle 40/1 - between the training soft gains and Menagerie's 500.

**Action scale fix (commit a35dc45):** stock gains + baked mjlab scale
thrashed the robot down in 0.75 s (5-30x oversized setpoints). `_scale` is
now `0.25 * live forcerange / live gainprm` at init: torque-faithful under
either gain mode.

### Stock branch closed (stock2 run, 2026-12-13T22:39:54Z)

Stock gains + live scale (the torque-faithful mapping) FELL at t=1.75 s:
arms pinned at shoulder_roll err ~1.1-1.2 rad (never left DEFAULT), anchor
drifted to 0.50 m, z leaned 0.79 -> 0.69 -> collapse. Mechanism: on kp=500
the live scale yields 0.25*25/500 = 0.0125 rad per unit action - 12x too
little target excursion - so the policy cannot reach reference poses and its
balance corrections are 12x too weak. Together with the baked-scale run
(12x too much torque -> 0.75 s thrash) this is structural: when kp differs
12x, an action mapping cannot be torque-faithful and excursion-faithful at
the same time, and the policy needs the training impedance itself.

**Conclusion:** gains default flipped back to the training plant
(`G1_PMT_GAINS_MODE=port`, bit-for-bit PMT `g1.py`); stock remains
available only for the E2-E4 hold probes. The image carries
`g1_mjlab.xml` but Menagerie PR #343 ships it WITHOUT actuator definitions
(programmatic MjSpec config), so it is not a drop-in scene swap.

**Root cause (final):** H1 integration - guilty for the fall, now fixed
(training-plant gains + live scale); the residual port-mode gap (2.85 s vs
mjlab 4 s) is third-engine structure (feet/scene/solver) documented since
D1. H2 clip - guilty for the tracking ceiling (arms OOD, mjlab parity,
0.75 rad both engines). H3 checkpoint - no independent evidence of a
problem; PMT's own docs state Isaac->mjlab zero-shot is partial by design
and exact tracking needs the (parked) fine-tune.

### Disposition (owner decision, 2026-12-13): in-distribution walk clip

The owner elected to **supply a flat-ground walk clip** so D2's acceptance
is re-run in-distribution (both fall and tracking tested where the
checkpoint has a chance to pass). Clip contract (`load_clip` validation):

- `.npz` with keys `fps` (scalar, exactly **50.0**), `joint_pos` (T, 29),
  `joint_vel` (T, 29), `body_pos_w` (T, 14, 3), `body_quat_w` (T, 14, 4);
- joints in **BFS order** (as `BFS_JOINTS`), bodies in **BFS_BODIES order**,
  body poses in **world frame**; quaternions unit-norm (1e-3);
- finite values; T >= 2 - recommend >= 600 frames (12 s), ideally 1500
  (30 s) to fill the acceptance window;
- easiest source: any raw walk clip in the same format as
  `walk_dance_raw.npz` (PMT motion library `*_raw.npz` - zero conversion).
  If the source is BVH/other, a converter (resample to 50 fps + BFS
  ordering + world-frame FK) will be written on arrival.

Drop-off: `~/g1_pmt/<name>_raw.npz` (laptop) -> `docker cp` to `/tmp/` ->
acceptance run with `--clip /tmp/<name>_raw.npz` on the current default
(training-plant gains). Interpretation plan: fall persists -> plant parity
iteration (feet/scene); both clean -> first valid D2 verdict.

### Walk-clip run: `walk1_subject1` (2026-12-13T23:06:56Z) - FELL 4.15 s

Clip: `~/PMT/TCRS/assets/motions/walk1_subject1.npz`, 13065 frames @50 fps
(261.3 s), schema-valid (BFS, 30 bodies). Gains: port (training plant),
env-pinned. Stamp otherwise = standard (python 3.12.3 / mujoco 3.3.7 /
onnxruntime 1.20.1, scene `scene.xml`, physics 0.002, policy 50 Hz).

Samples: t=0.05 joint=0.3876 anchor=0.0122 body=0.0178 z=0.787;
t=1.00 joint=0.8282 anchor=0.3989 body=0.0589 z=0.786; t=2.00 joint=0.7348
anchor=0.9095 body=0.0233 z=0.793; t=3.00 joint=0.8893 anchor=1.0347
body=0.0565 z=0.747; t=3.50 joint=1.0116 anchor=0.8054 body=0.0652
z=0.743; t=4.00 joint=2.1418 anchor=0.8720 body=0.2226 z=0.609.
Group means: legs=0.1327, arms=0.1607, waist=0.1076 rad; worst = left_elbow
0.306, left_wrist_roll 0.221, right_wrist_pitch 0.215, right_knee 0.198.
**VERDICT: FELL at t=4.15 s; exit 3** (`~/g1_pmt/pmt_walk1.json`).

Reading: body tracking excellent (<=6.5 cm pre-fall), per-joint errors
modest, but the reference root outpaces the robot (anchor lag ~1.0 m by
t=2.5-3.0) until the policy leaves its training envelope and collapses -
the same anchor-lag signature D1 saw on the dance clip (0.6 m at 4 s),
here reaching the fall. Survival 4.15 s ~ mjlab's 4.0 s (D1). Decisive
next test: mjlab eval on THIS clip (E5) - mjlab also falls ~4 s ->
deficit is upstream zero-shot (all public clips at ceiling -> D3);
mjlab survives 30 s -> our plant still has a gap -> iterate.

### PMT repo inventory: checkpoints & motion clips (2026-12-13, owner hypothesis verified)

Owner hypothesis: performance suffers because we use a simpler checkpoint
and the wrong clips. Full repo/HF-bundle enumeration confirms BOTH counts.

**Training distribution (configs/paths.yaml + task yamls):** every flat
MultiMotionV2 task (`obs: proprio`, `network: mlp`) trains on
`MULTIMOTION_FLAT_MOTION` = local `${MOTION_ROOT}/lafan_walk` / cluster
`${SONIC_ROOT}/lafan1/robot_lafan1` (**40 paired SONIC LaFAN1 robot clips**).
Neither path ships in the repo or the HF bundle - the training clips are
cluster/local data. We have been testing on arm-dance terrain clips
(99 `walk_dance*` in `assets/motions/`) that the flat family never trains on.

**Checkpoint table (checkpoints/pretrained/README.md, reward = max
Train/mean_reward):**

| ckpt | network | reward | drop-in for our 286 adapter? |
|---|---|---|---|
| multimotionv2_flat (OURS) | ActorCritic MLP | 40.9 | yes |
| multimotionv2_streaming_flat | ActorCritic MLP | 39.5 | yes |
| **multimotionv2_adaptive_flat** | ActorCritic MLP | **46.4** | **yes (obs: proprio, mlp)** |
| **multimotionv2_uniform_flat** | ActorCritic MLP | **46.4** | **yes (obs: proprio, mlp)** |
| bpo_multimotionv2_flat | ActorCritic MLP | 33.7 | yes |
| add_multimotion_flat | ActorCritic+disc | 18.0 | yes |
| fpo_plus_singleclip_flat | DiffusionActorCritic | 39.9 | no (different network) |
| rgmt_flat | TransformerActorCritic | 33.5 | no (history obs) |
| sonic_onnx/ | SONIC 2-file ONNX | - | no (own contract) |
| walkdance_bigmap_teacher / ppoft_vision / distill / perceptive_token / pcrbt | vision/terrain | 62-87 | no - elevation grid = **D4 scope** |

**Motion inventory (repo == HF bundle `assets/`+`checkpoints/`+`TCRS/`):**
99x `walk_with_dance1_subject2_arms_f30_*` (arm-dance, OOD) +
`TCRS/assets/motions/walk1_subject1.npz` (261 s, all 7 schema keys, BFS
30-body - closest public clip to the LaFAN walk distribution). LaFAN1 raw
is an external public dataset, but PMT's retargeting pipeline
(`motion_adapter`) is not in the repo; `robot_lafan1` is not mirrored.

**Actions:** (1) E5 mjlab-vs-ours on walk1 (pending); (2) export
`multimotionv2_uniform_flat` (46.4) with the existing exporter and re-run
the walk1 acceptance (same contract, no adapter change); (3) owner asks
PMT authors / cluster NAS for `robot_lafan1` (40 clips) - the actual
training set - for the definitive in-distribution D2.

**Full-directory sweep addenda (same date):** `assets/motions/README.md`
- the public 99 pairs are a SUBSET of a full **500-clip**
`walk_dance1sub2start` set (not mirrored); `raw/` = flat-retargeted
(student reference), `optimized/` = TCRS output (teacher reference).
`TCRS/README.md` - `walk1_subject1.npz` is the TCRS demo input, billed
only as "sample flat-ground motion clip" (LaFAN provenance unstated;
naming suggests it); TCRS also ships its own G1 MJCFs
(`g1_29dof_rev_1_0*.xml` + meshes) and the MPPI stair planner.
`motion_tracking_rl/networks/` maps every checkpoint to its network
class (ActorCritic / TransformerActorCritic / DiffusionActorCritic /
vision families / SONIC / perceptive token trackers). `scripts/` holds
train/play/mjlab eval+view+smoke, `pmt_npz_to_mjlab.py`,
`download_robot_assets.py`, `precompute_motion_prior.py`, bfm_zero +
sonic_test + submit/train_pmt. `tests/` = 37 files incl. phase gates.

### E5 - mjlab parity on walk1 (2026-12-13): survives 30 s, ALSO does not track

Command (laptop, mjlab-venv, D1 runbook): `mjlab_eval_pmt_ckpt.py --ckpt
multimotionv2_flat.pt --motion walk1_mjlab.npz --steps 1500 --num-envs 16`
(30 s, actor obs 286 / act 29 as expected). Results verbatim:

```
[track] joint_pos err  mean=0.6851 rad  final=0.7949
[track] anchor_pos err mean=0.4068 m    final=0.7244
[track] body_pos  err  mean=0.0371 m    final=0.0387
PHASE D: DOES NOT TRACK ❌  (joint 0.685 rad, body 0.037 m)
```

Two conclusions, one per failure channel:

1. **Tracking ceiling is upstream, proven on PMT's own engine:** mjlab +
   PMT's eval script + their checkpoint + a flat walk clip = joint 0.685
   rad >> 0.3. D2's joint gate cannot pass zero-shot on ANY engine; only a
   stronger ckpt (uniform 46.4?) or the parked fine-tune (D5) can move it.
2. **The fall IS our plant:** mjlab held 30 s upright on the same clip
   (body err bounded 0.039 m at the final frame) where g1_sim fell at
   4.15 s, and mjlab's anchor lag grows ~2x slower (0.72 m at 30 s vs our
   1.0 m at 3 s). Plant parity (feet/scene/solver) is the remaining
   integration work for the no-fall criterion.

**uniform_flat export (queue item ②):** GREEN - sha256
`888571be8e70a49d28ac1dc360559c7f218e9d0e1a960b07dfb22eb7337210fe`,
ORT parity 3.338e-06, arch identical (286 -> 512/256/128 -> 29), same 5
zero-std dims.

### ② / ②b - uniform_flat on both engines (2026-12-14): worse everywhere

| | mjlab (PMT engine) | g1_sim (our plant) |
|---|---|---|
| original (40.9) | survive 30 s, joint **0.685** ❌, anchor 0.41/0.72 m | FELL 4.15 s, joint ~0.8 ❌ |
| uniform (46.4) | survive 30 s, joint **0.787** ❌, anchor 1.42/1.11 m | **FELL 1.60 s** ❌, legs first (right_knee 1.52 @1 s; legs mean 0.26 rad) |

uniform run stamps: ours 2026-12-14T15:18:25Z (gains_mode port, walk1,
sha 888571be...); mjlab `e5b_mjlab_uniform_walk1.txt` (1500 steps, 16 envs,
obs 286/act 29, terminations time_out+anchor_pos+anchor_ori+ee_body_pos).

**Conclusions:** (1) the higher training reward does not transfer - uniform
is worse on BOTH engines; checkpoint swapping within the same contract does
not move the 0.3 gate; (2) zero-shot joint < 0.3 is unreachable with the
shipped flat family (2 ckpts x 2 engines, all DOES NOT TRACK), so D2's
joint gate requires either the teacher/other-architecture ckpt (④) or the
parked fine-tune (D5); (3) the stability gap remains ours (both ckpts
survive mjlab 30 s; both fall on g1_sim - uniform faster at 1.60 s).

### ④ - Teacher integration (2026-12-14): `walkdance_bigmap_teacher.pt`

**Decision** (ask_user `d2_next`, option "teacher"): the flat family is closed
for the 0.3 gate (②/②b: uniform worse on both engines), so D2's next lever is
the reward-86.6 `walkdance_bigmap_teacher.pt` — a `TransformerActorCritic`
with 10-frame proprio history + 21-frame command window (trained on the
walk_dance optimized clips, i.e. the clip family we own). No mjlab eval
builder exists for it → no cheap parity; acceptance = the walk1 D2 gate on
g1_sim.

**Input contract** (reverse-engineered from the PMT repo; every number cites
its defining source in `tools/whole_body_control/export_pmt_teacher_onnx.py`):

| ONNX input | shape | source |
|---|---|---|
| `policy` | [1, 3440] | `SteppingStoneObservationsCfg.PolicyCfg`, history 10 per term (`robot_motion`=1, 580-dim SONIC future window t+0..t+45 stride 5), terms time-major oldest-first (`history_newest_first=False`) |
| `proprio` | [1, 93] | `mdp.proprio` = [g_proj, ang_vel, q_rel, dq_rel, last_action] |
| `proprio_history` | [1, 10, 93] | `ProprioHistoryCfg` (flatten off) |
| `command_window` | [1, 21, 38] | `get_command_window`: t-10..t+10 clamped, [v_ref_b, w_ref_b, g_ref_b, q_ref] in the clip anchor frame |
| `motion_anchor_delta_window` | [1, 21, 3] | `get_motion_anchor_delta_window`: R_anchor(t)^T (p_k - p_t) |
| `anchor_body_pose` | [1, 126] | `AnchorBodyPoseCfg` body_pos+body_ori (for the anchor estimator head) |

Anchor = `torso_link` (same constant as the flat adapter); tracked bodies =
the same 14-name list; actor input additionally carries the in-graph
`vel_hat`/`anchor_hat` (`use_vel_estimator/use_anchor_estimator=True`), and
the three normalizers (actor/history/command) are ordinary state-dict buffers.

**Built** (all on `arena/3ce73da6-autonomous-humanoid`):
- `tools/whole_body_control/export_pmt_teacher_onnx.py` — constructs the
  transformer from verified cfg values, `load_state_dict(strict)` as the
  dimension check, exports 6 inputs → `action`, torch-vs-ORT parity, prints
  `G1_PMT_TEACHER_ONNX_SHA256=`.
- `src/g1_sim/g1_sim/pmt_policy.py` — auto-detects the teacher model from the
  ONNX input count (1 input = flat, 6 = teacher); teacher path adds the
  Isaac-faithful history ring (zero-padded, oldest-first), clip-side window
  builders (7-key npz now read: `body_lin_vel_w`/`body_ang_vel_w`), projected
  gravity, and the same gains/port plant + action mapping as flat.
- `tools/whole_body_control/run_pmt_acceptance.py` — stamp now records
  `policy_kind: flat|teacher`.
- `tests/test_pmt_teacher.py` — 18 tests (windows incl. clamping, ring,
  feed layout term-by-term, 7-key clip); suite green: 38/38 with the flat
  tests.

**Runbook (laptop)** — export, then re-stage + acceptance:

    source ~/mjlab-venv/bin/activate
    pip install tensordict GitPython onnx      # once, if missing
    python3 tools/whole_body_control/export_pmt_teacher_onnx.py \
        --checkpoint ~/PMT/checkpoints/pretrained/walkdance_bigmap_teacher.pt \
        --out ~/g1_pmt/pmt_teacher.onnx \
        2>&1 | tee ~/g1_pmt/export_teacher.log
    # container: pull + restart + re-stage /tmp (onnx + walk1 npz), then
    SHA=$(sed -n 's/.*G1_PMT_TEACHER_ONNX_SHA256=//p' ~/g1_pmt/export_teacher.log)
    docker --context default exec -i \
        -e "G1_PMT_ONNX_SHA256=$SHA" -e G1_PMT_GAINS_MODE=port g1-sim \
        /glim-gpu-entrypoint.sh python3 - \
        --onnx /tmp/pmt_teacher.onnx --clip /tmp/walk1_subject1.npz \
        --log /tmp/pmt_teacher_walk1.json \
        < tools/whole_body_control/run_pmt_acceptance.py

**Caveats / open**: (a) no reference parity for the teacher — a wrong
window convention would show up only as poor tracking; (b) history reset
semantics are now VERIFIED from IsaacLab source: `reset()` calls
`compute(update_history=True)` and `CircularBuffer` backfills the first
append across the whole window, so a fresh history is `[x0 x10]`, never
zeros (see the 2026-12-14 fix below); (c) the teacher expects the 7-key npz
(PMT format) — `walk1_subject1.npz` and the dance clips satisfy it; (d)
teacher obs assembly reuses the flat per-frame 286 vector term-for-term (the
flat layout was validated by the mjlab parity work), so only g_proj + the
windows are new quantities.

### ④ first teacher acceptance (2026-12-14): FELL 0.35 s — history backfill bug, fixed

Export GREEN on the laptop (`walkdance_bigmap_teacher.pt` strict-loaded at
exactly 3.3M params → cfg reconstruction confirmed; parity 9.5e-06; sha
`40d3fd9a050926bc5507438e9c6b90fedc02f61d1b20b84e7ea9bb8d0a1b04e5`).
Acceptance (`policy_kind: teacher` ✓, port gains, walk1): upright start
(z=0.786, anchor 0.029 m) but joints already 2.66 rad off at t=0.05 s
(worst right_elbow 0.96), **FELL at 0.35 s**.

Root cause (IsaacLab source): the ring zero-padded a fresh history, but
Isaac's `ManagerBasedEnv.reset()` computes with `update_history=True` and
`CircularBuffer.append` backfills the first push across all slots
(`torch.where(is_first_push, data, buffer)`) → training history is
`[x0 x10]`, `[x0 x9, x1]`, … — **never zeros**. The adapter's first actions
therefore consumed 9/10 zero history tokens (out-of-distribution) → wild
first action → slam → fall. Fix: `_TeacherHistory.push` replicates the first
record (one-line semantic change; tests updated, 39/39 green). ONNX
unchanged — same sha, re-run the same acceptance after pull + restart.

### ④ second bug (2026-12-14): teacher is a RESIDUAL policy — `q_target = q_ref + a`

After the history fix the teacher survived (walk1 2.60 s, native dance clip
3.05 s) but the arms diverged to a persistent ~1.4 rad shoulder_roll error
while legs tracked 0.21-0.23 rad. Per-step diag (`q/ref/tgt` column) showed
the clip holds shoulders at ±1.64, the robot starts there, but the
teacher's **targets sit at +0.1..+0.5 (arms down)** and the robot follows
them — plateau error = `ref (1.64) - default (0.2) ≈ 1.44`.

Source: `PMTSteppingStoneEnvCfg.__post_init__`
(`pmt_tasks/env_cfgs/pmt/stepping_stone.py:404-405`):

    # robot + residual action setup (residual action: q_target = q_ref + a, scale 1.0).
    self.actions.joint_pos.scale = 1.0
    self.commands.motion.update_action_offset_with_ref = True

So the teacher (and the whole stepping-stone family) applies actions
**residually on the current reference**: `q_target = q_ref + action`
(scale 1.0, radians). The flat family uses
`q_target = default + G1_ACTION_SCALE * action` (absolute —
`multi_motion_flat.py:162` sets `scale = G1_ACTION_SCALE`, offset flag
stays False), which is what the flat adapter always did. The teacher
adapter had reused the flat mapping → every joint whose reference sits far
from `default` (arms: 1.44 rad on shoulder_roll, 0.6-0.8 on elbows) was
commanded ~that far off; legs partly worked because leg refs hover near
`default`.

Fix: `teacher_action_target()` in `pmt_policy.py` —
`target = clip_joint_pos[frame] + action` — used by `_update_teacher`;
diag's target column follows the mode. Tests 41/41. This also explains
why the closed loop "acted as if error = 0": under a residual mapping a
small action still targets the reference, which is exactly what the
teacher printed while our absolute mapping dragged the arms off it.

### ⑤ closed-loop gap isolated to the physics engine (2026-12-14)

The flat MLP (`pmt_flat_policy.onnx`, sha `e8423eac…f6d4`) on walk1 is the
apples-to-apples case (mjlab E5 survived 30 s with the same ONNX + clip).
g1_sim fell at 3.30 s; a solver-match patch (`704074c`: PMT ctor now sets
`timestep=0.005`, `integrator=implicitfast`, `iterations=10`,
`ls_iterations=20` — the exact `tracking_env_cfg` values, before the 20 ms
ratio check) raised it to **4.50 s**. Final matrix:

| loop | plant | result |
|---|---|---|
| mjlab (`--neutral`: friction 0.6, no CoM/encoder/RSI draws) | mjlab scene | **30.00 s ✅** |
| g1_sim adapter | container scene | 4.50 s ❌ |
| g1_sim adapter | mjlab scene (export) | **3.98 s ❌** |

**Two-sided obs dump proves the adapter's inputs are clean.**
`diag_pmt_teacher.py --dump-obs` (side A) vs
`tools/whole_body_control/dump_mjlab_flat_obs.py` (side B, mjlab env +
ckpt MLP, actor=critic terms, no corruption): at the reset state every
slice matches — `jp` 1.4678 exact, `body_pos` 0.7946 exact, `jv`/`ang`
bit-exact, `command` = motion arrays at `time_steps` exactly
(2.5766/1.6627). All n=1 deltas are mjlab-side harness artifacts: its
first obs is at `time_steps=1` (reset path runs `_update_command` →
`+1`) and `play` never clears `joint_position_range=(-0.1,0.1)` (±0.1
rad RSI noise; our reset is the exact clip pose). Converter
`pmt_npz_to_mjlab.py` = pure permutation (max-invariant).

**mjlab eval config is stochastic by default** (not cleared by `play=True`
except push_robot/pose/velocity): `foot_friction` startup draws
U(0.3,1.2) on the 14 foot strips, `base_com` shifts torso CoM ±(0.025,
0.05, 0.05), `encoder_bias` ±0.01. E5's 30 s was one sample; the neutral
control shows 30 s holds without any of it, so draw-luck is refuted.

**Eliminated this round:** obs layout/order/content (bit-clean vs
oracle), converter values, action clip (mjlab `cfg.clip=None` — same
`default + scale·a` unbounded formula), normalizer (baked with identical
`(x−mean)/(std+1e-8)`), reset draws, plant/feet geometry (mjlab scene
still 3.98 s), solver/timestep/integrator (real but partial gain).

**Verdict:** with inputs, config and plant all matched, the residual is
**cross-engine closed-loop divergence — mujoco_warp (f32, GPU) vs CPU
MuJoCo 3.3.7** — a documented upstream phenomenon: same policy, bit-
identical single-step forces, yet 99.6% (warp) vs 87.4% (CPU) success
(google-deepmind/mujoco#3663). Consistent with PMT's own README
("exact closed-loop transfer to a different physics engine may need a
short fine-tune") and the sim2sim literature (armature/delay/sysid
playbooks — our gains/scales/armature(0)/delay already match).

**D2 options (owner decision):** (a) short fine-tune/distillation of the
flat+teacher checkpoints on the g1_sim engine (cluster GPU — touches the
parked D5 scope); (b) accept D2 with the engine caveat in the adapter
docstring and a demonstrated duration of ~4 s (below the stated
duration); (c) keep holosoma as the active controller (per the role
direction) until (a) lands. Tooling for either path: `--dump-obs` npz
side A (`/tmp/flat_obs_g1sim.npz`, 225 rows) + side B
(`/tmp/mjlab_flat_neutral.npz`, 1500 rows) for trajectory-level diffs.

### ladder decision (2026-12-14): D2 = distill a blind student in g1_sim; D4 = vision student

Owner approved the ladder after the engine-gap isolation (⑤ above). Checkpoint
inventory (checkpoints/pretrained/README.md): the walkdance family is
teacher (blind, 86.6) → `distill_bigmap_walkdance.pt` (VisionStudentTeacher,
stage 2) → `ppoft_vision_bigmap_walkdance.pt` (VisionTransformerActorCritic,
71.9, stage 3, **"the deployable vision-conditioned checkpoint"**). Rewards
are per-task, not cross-comparable; the teacher is PMT's top blind tracker
and the only top-tier policy our adapter runs today.

**D2 — blind student distillation (no vision, flat-286 drop-in):**
- Student = MLP in the flat 286 contract → **zero adapter changes**
  (ctor auto-detect 1 input = flat path; export/acceptance machinery reused).
- Teacher (`pmt_teacher.onnx`, `40d3fd9a…`) is the labeler, executed
  alongside the student in g1_sim: same robot state, same clip frame.
- Action-space label transform (teacher is residual, student is absolute):
  `a_student_label = (clip_joint_pos[frame] + a_teacher − _default) / _scale`
  — all terms already in `pmt_policy.py`.
- Data: phase 1 BC = resets to random clip frames (we control resets via
  `_apply_clip_pose`), teacher rollouts short (falls ~2–4.5 s — plenty of
  clean labelled steps per reset); phase 2 DAgger = student rollouts with
  teacher relabeling on student-visited states.
- Train: PyTorch on the laptop (mjlab-venv, RTX 2060), MLP dims to start
  `[512, 256, 128]` ELU (flat-family parity; PMT's own blind distill cfg
  `configs/network/student_teacher.yaml` uses `[1024, 512, 256, 128]` —
  adopt if capacity limits).
- Deliverables: `collect_teacher_labels.py` (dump `(flat_obs,
  a_student_label)` pairs), `train_blind_student.py` (train → ONNX → parity
  → SHA), then the standard acceptance run. Success bar: survival
  ≫ 4.5 s (target ≥ 10 s, stretch 30 s = mjlab neutral).

**D4 — vision student input contract (scope re-confirmed 2026-12-14):**
- Policy: `ppoft_vision_bigmap_walkdance.pt` primary,
  `distill_bigmap_walkdance.pt` fallback.
- Exteroception = **height_scan**: Isaac `RayCasterCfg` on `torso_link`,
  offset (0,0,20), `ray_alignment="yaw"`, `GridPatternCfg(resolution=0.1,
  size=(1.6,1.0))` → **17 × 11 = 187 rays**, `max_distance=30`,
  mesh `/World/terrain` (source: `pmt_tasks/env_cfgs/pmt/stepping_stone.py`;
  `configs/sensor/height_scan.yaml` TODOs these — resolved here).
- Obs term `height_scan_fill`: nan→fill, **clip (−3, 3) m**, noise ±0.06
  (student group), `nan_dropout_prob=0.05`; student proprio terms carry
  `history_length=10` and **drop the privileged anchor** (`no_anchor_fair`).
- Our side (D4 work): build the same 187-ray yaw-aligned grid from our
  LiDAR/height source (GLIM ground geometry), export the ckpt with the
  grid as an additional ONNX input (7-input contract, same parity
  discipline), extend `build_obs`. On flat ground the grid is constant, so
  D2's blind student remains valid until D4 lands.


## D2 pivot → mjlab GPU fine-tune (2026-12-16, user decision)

### Container PPO verdict (runs 1–5, tool kept at `ppo_finetune_student.py`)

- ES ×3 exhausted earlier (noise-limited at the sharp BC peak).
- PPO runs 1–4 all carried a driver-side ±6 action clamp (fixed
  `1642255`): the collector stored the POST-clip action while `LP` was
  logged on the pre-clip sample → clipfrac 0.5 at an unmoved policy →
  structurally corrupted ratios → every gradient noise-ranked → the
  declines (24→19, 29.5→12.8, 20.2→14). The clamp also did not exist
  in the real adapter (deployment has no action clip).
- Run 5 = first honest run: clipfrac 0.5→0.25–0.4 (residual = float32
  obs quantisation × trunk Jacobian, fixed `1356006` float64 replay),
  but lr 1e-5 + anchor 1e-3 moved the policy only 0.6% (`dmu` 0.006) →
  flat at 115k steps (`je` ~0.78, `ep_len` ~15.5, best_ep 20.2 =
  θ0 anyway).
- Honest gradient × standard PPO × adequate data (10⁶+) never ran
  in-container. `ask_user d2_path` → **user selected the mjlab GPU
  fine-tune (playbook path)** over container scale-up / DAgger / park.

### mjlab recon (wheel 1.6.1 + mujocolab/mjlab + PMT docs)

- **Train entry** (`mjlab/scripts/train.py`): `train <task>
  --env.commands.motion.motion-file X.npz --agent.resume
  --agent.load_run --agent.load_checkpoint` → rsl_rl
  `MjlabOnPolicyRunner.load()` (full state: model/optimizer/
  normalizer/iter); `num-envs 4096` GPU is the house scale; local
  motion files supported (no wandb needed).
- **PMT mjlab backend**: `build_env_cfg(task, backend="mjlab")` wires
  7 flat stems (incl. `multimotionv2_flat`); PMT ships
  `scripts/{pmt_npz_to_mjlab,mjlab_smoke_phase_a,mjlab_eval_pmt_ckpt,
  mjlab_view_pmt_ckpt}.py`. Flat ckpt = **partial zero-shot** in mjlab
  ("upright 5 s, +reward, body tracked"); PMT's own words: "exact
  tracking needs a short fine-tune / retrain pass in mjlab".
- **PMT MJLAB_BACKEND_PLAN E+** ("mjlab fine-tune for deployment
  tracking") = ⏳ NOT implemented upstream — this milestone is the
  charting of it. Full-port estimate on their side: 1–3+ months.
- **PMT `scripts/train.py` is Isaac-Lab only** (imports
  `isaaclab_tasks`) but already has `--resume <explicit .pt>` — the
  warm-start knob we mirror on the mjlab side.
- **Stock fallback**: mjlab's own
  `train Mjlab-Tracking-Flat-Unitree-G1 --env.commands.motion.motion-file
  <clip>` (from-scratch; used for Phase-C smoke upstream).
- **Clip format**: PMT clips are Isaac BFS order; mjlab indexes MJCF
  order → convert once with `pmt_npz_to_mjlab.py` (FK-verified,
  max body-pos err 0.000 m). Eval expects `*_mjlab.npz`.
- **Metric precedent**: E5 = walk1 × `multimotionv2_flat` → 30.00 s
  survival, joint 0.6851 ❌ (acceptance needs joint < 0.3).

### Milestones

| # | Step | Status |
|---|------|--------|
| M1 | Recon: mjlab train API, PMT backend, ckpt resume, converter | ✅ 2026-12-16 |
| M2 | Convert dance clip → `*_mjlab.npz` + Phase-A smoke | ⏳ user (cmd below) |
| M3 | Baseline eval: dance × `multimotionv2_flat` → joint/body/survival row | ⏳ user (cmd below) |
| M4 | Fine-tune: warm-start PMT flat ckpt on PMT mjlab env + our clip (new wrapper; fallback = stock mjlab from-scratch) | ⏳ build next |
| M5 | Acceptance in mjlab: joint < 0.3, body < 0.3, ≥ 10 s (stretch 30 s) → D2 closed; acceptance env = mjlab per user choice (engine caveat: g1_sim numbers no longer apply) | ⏳ |

### M2/M3 commands (laptop, `~/PMT` + `~/mjlab-venv`)

```bash
# M2: convert + smoke (dance clip = the D2 bar reference)
~/mjlab-venv/bin/python ~/PMT/scripts/pmt_npz_to_mjlab.py \
  ~/PMT/assets/motions/terrain_mocaphouse/walk_dance1sub2start/optimized/walk_with_dance1_subject2_arms_f30_round_0000_dx+16.437_dy+14.202_dyaw-2.7502_optimized.npz \
  ~/g1_pmt/dance_mjlab.npz
~/mjlab-venv/bin/python ~/PMT/scripts/mjlab_smoke_phase_a.py \
  --motion ~/g1_pmt/dance_mjlab.npz

# M3: baseline eval (E5-style, 1500 steps = 30 s @ 50 Hz)
cd ~/PMT && ~/mjlab-venv/bin/python scripts/mjlab_eval_pmt_ckpt.py \
  --ckpt checkpoints/pretrained/multimotionv2_flat.pt \
  --motion ~/g1_pmt/dance_mjlab.npz --steps 1500 --num-envs 16
```


### M2/M3 results (2026-12-16, laptop RTX 2060 6 GiB)

- **M2 ✅**: `pmt_npz_to_mjlab.py` remapped dance clip (FK-verified);
  `mjlab_smoke_phase_a.py` PASS (64 steps, anchor max 0.027 m, body max
  0.289 m, finite). Stock env facts: actor obs 160 / critic 286,
  control 50 Hz, DR startup events (base_com, encoder_bias,
  foot_friction), terminations time_out/anchor_pos/ori/ee_body_pos,
  reward = motion_* (0.5/0.5/1/1/1/1) + action_rate −0.1 +
  joint_limit/self_collisions −10 (**identical weights to PMT's**).
- **M3 baseline row** (`multimotionv2_flat` x dance, 1500 steps x16):
  **30 s survival, joint 1.0253 rad ❌, anchor 0.5178 m, body 0.0598 m
  ✓** → `PHASE D: DOES NOT TRACK` — survives but joints are OOD (the
  ckpt never saw this dance clip). D2 gap = joint 1.03 → < 0.3 with
  body/survival held.
- Metric definitions (locked for comparability): per-step L2 over
  joints/bodies per env → mean over envs → mean over steps; verdict
  joint < 0.3 AND body < 0.3.

### M4: fine-tune (turnkey first, warm-start as fallback)

**M4a — stock mjlab motion-imitation from scratch (zero build risk):**

```bash
cd ~/PMT && WANDB_MODE=offline ~/mjlab-venv/bin/train \
  Mjlab-Tracking-Flat-Unitree-G1 \
  --env.commands.motion.motion-file ~/g1_pmt/dance_mjlab.npz \
  --env.scene.num-envs 512 \
  --agent.max-iterations 1000 \
  --agent.experiment-name d2_dance \
  --agent.run-name stock512
```

- RTX 2060 6 GiB: 512 envs expected OK; on OOM drop to 256.
  `save_interval=50` → stop (Ctrl+C) any time and evaluate the latest
  `model_*.pt`. Curves via `WANDB_MODE=offline` runs (or
  `--agent.logger tensorboard` if tensorboard is installed).
- Acceptance eval (same metrics as M3; tool committed):
  `tools/whole_body_control/mjlab_eval_local.py` (rsl_rl local ckpt,
  MJCF order, no BFS bridge).

**M4b — warm-start fallback (if M4a under-converges):** PMT-layout
env (286 obs, PMT reward) + rsl_rl load of `multimotionv2_flat.pt`
actor+normalizer + mjlab runner (PMT ckpt is rsl_rl format —
`model_state_dict` with `actor.{0,2,4,6}` + `actor_obs_normalizer`;
stock task obs 160 ≠ 286 so the ckpt CANNOT warm-start the stock task
— a PMT-layout training wrapper is required; build only if needed).


### Acceptance clip correction (2026-12-16, user)

> "you'd have clarified that before, our focus is on human walk style"

**D2 acceptance reference = `walk1_subject1.npz` (human walk), not the
walk-dance clip.** The M3 dance row (joint 1.025 / body 0.060) stays on
record as a side measurement; M4 trains and is judged on walk1:

- Walk1 baseline in mjlab (E5): 30.00 s survival, **joint 0.6851 ❌**
  (body not recorded → re-run M3-style eval to fill the row).
- M4a `--env.commands.motion.motion-file` = `~/g1_pmt/walk1_mjlab.npz`
  (reconvert from `~/PMT/TCRS/assets/motions/walk1_subject1.npz` if the
  E5-era file is gone).
- Acceptance: joint < 0.3, body < 0.3, ≥ 10 s, no fall — on **walk1**.


### M3 walk1 baseline + M4a launch fix (2026-12-16)

- **Walk1 baseline row (fills E5):** `multimotionv2_flat` x walk1,
  1500 steps x16: **joint 0.6869 rad ❌, anchor 0.4155 m, body 0.0376 m
  ✓, 30 s survival** (E5 joint 0.6851 ✓ reproduced). D2 gap on the
  human-walk clip: joint 0.687 → < 0.3, body held < 0.3.
- **M4a crash #1 — rsl_rl wandb writer vs installed wandb:**
  `wandb.Settings(start_method="thread")` → pydantic
  `ValidationError: Extra inputs are not permitted` at
  `runner.learn()` (WANDB_MODE=offline does NOT help — the Settings
  object is rejected at construction). Fix: **`--agent.logger
  tensorboard`** (+ `pip install tensorboard` in mjlab-venv); the
  wandb writer is then never constructed.


### M4a run-1 verdict: undertrained (2026-12-16)

Eval `model_999.pt`: joint 1.122 ❌, anchor 0.023, body 0.060,
**dones=2936 / timeouts=0 → a termination every ~8 steps (0.16 s)**.
Metrics are reset-dominated (anchor tiny = re-placed on motion, joint
1.122 = default pose vs walking ref). Diagnosis:

- **Budget:** task `rl_cfg.py` ships `max_iterations=30_000`;
  run-1 used 1000 → **12.3M samples (512 envs × 24 steps)**, far
  under the tens of millions humanoid tracking needs. Their hyperparams
  (lr 1e-3 adaptive KL, 5 epochs, 4 minibatches, entropy 0.005,
  gamma 0.99 / lam 0.95) were used as-is — only iters/envs were set.
- **Kill terms:** `ee_body_pos` = **ankles + wrists** within 0.25 m of
  ref (G1 cfg), `anchor_pos` = z within 0.25 m; `episode_length_s=1e9`
  in play → every done = real failure → an unpolished policy death-
  loops and the metrics measure fresh resets instead of tracking.
- Wall clock: 1000 iters ≈ 14 min on the RTX 2060 → 8000 iters ≈ 1.5–2 h.
- Note: G1 tracking `save_interval=500` (not 50).

**Run-2 = resume from model_999 to 8000 iters** (`--agent.resume
--agent.load-run 2026-12-16_17-47-12_stock512 --agent.load-checkpoint
model_999.pt`), then re-eval; watch tensorboard `motion_body_pos` and
the termination rate falling (rising effective episode length).

### M4a run-2 + M4c joint-reward lever (2026-12-16)

Run-2 (`--agent.resume True` — tyro bools need an explicit value —
`--agent.max-iterations 8000` counts ADDITIONAL iters: 999+8000 →
model_8998, ~2 h): **joint 0.849 (0.855/0.888 across evals, ~0.02
noise), body 0.047–0.050 ✓, dones 6–12 ✓**. Death loop gone (2936→~10);
body passes with huge margin; joint fails. Diagnostics:

- **Per-joint breakdown FLAT:** top-8 all 0.15–0.20 rad (right_wrist_roll
  0.204, right_elbow 0.195, shoulders/wrists worst, hips/knee ~0.16),
  mean ~0.16 over all 29. Body 0.05 m is the same phenomenon (9° × limb
  length) — the whole pose is uniformly ~9° off, not a few drifted joints.
- **Phase-lag scan FLAT:** joint L2 = 0.888 at every robot offset
  k=−3…+3 (best k=+1: 0.8879) — lag REFUTED, no frame mispairing.
- **mjlab's tracking reward has NO joint-angle term** (9 terms: root/body
  pos/ori/lin_vel/ang_vel, action_rate_l2, joint_limit, self_collisions).
  PPO optimizes body tracking only — joint precision is unweighted.
- **Stock PMT baseline scores joint 0.687** on walk1 with no mjlab
  training — the fine-tune (0.85–0.89) is WORSE on the acceptance joint
  metric than the un-fine-tuned checkpoint. PMT pre-trained joint
  precision; mjlab's reward does not preserve it.

**Lever (M4c):** `tools/whole_body_control/mjlab_train_joint.py` —
drop-in `train` replacement (same two-stage tyro parse, same
`launch_training`) injecting `motion_joint_pos =
exp(−‖q−q_ref‖²/std²)`, **weight 1.0, std 0.5** (same weight as
motion_body_pos; std keeps the kernel gradient alive at L2≈0.9 and
responsive at the 0.3 target). Resume from model_8998 with
`--agent.run-name jointrw`. **Gate:** joint < 0.89 (lever works) →
< 0.687 (beats baseline) → < 0.3 (acceptance), body stays < 0.3,
terminations ~0.

### M4c results: joint-reward runs jointrw → jointrw4 (2026-12-17)

| ckpt | iters | joint mean | joint final | body | dones |
|---|---|---|---|---|---|
| 8998 (no joint term) | 9k | 0.888 | 0.789 | 0.050 | 12 |
| 12997 jointrw | 13k | 0.602 | 0.449 | 0.039 | 0 |
| 16996 jointrw2 | 17k | 0.501 | 0.342 | 0.035 | 0 |
| 22995 jointrw3 | 23k | 0.425 | 0.294 | 0.033 | 0 |
| 28994 jointrw4 (entropy 0.001) | 29k | 0.391 | 0.315 | 0.029 | 0 |

Lever verified: joint 0.888 → 0.391 with body improving (0.050 → 0.029),
dones 0 throughout, baseline 0.687 beaten since jointrw. Entropy 0.005 →
0.001 (`--agent.algorithm.entropy-coef`, tyro nests it under
`agent.algorithm`). Mean improvement is decaying (0.076 → 0.034 per 6k),
so jointrw5 raises the joint-reward **weight 1.0 → 2.0** (body has a 10x
margin to its 0.3 gate; revert if dones rise or body > ~0.1). Gates:
mean joint < 0.3 = acceptance.

### M4c jointrw5: weight 2.0 trial — precision ✓, stability ✗ (2026-12-17)

model_34993 (w=2.0, 35k iters): joint mean 0.463 (worse), **final
window 0.2365 (< 0.3!)**, body 0.035 ✓, but **dones 30** (was 0) and
anchor 0.61 (was 0.36). Mechanism: the w=2.0 joint term outcompeted the
0.5-weight anchor term → anchor drift → z/ee terminations → each reset
injects a high-error acquisition segment that pollutes the mean (gap
mean−final ballooned 0.077 → 0.227). Verdict: the policy is precise
enough in steady state; it needs the w=1.0 balance back. Wrapper
reverted to weight 1.0; jointrw6 resumes model_34993 at w=1.0 — target:
dones → 0 while final stays < 0.3, then mean ≈ final < 0.3 = acceptance.

### M4c jointrw6: stability restored, weight nudged to 1.5 (2026-12-17)

model_40992 (w=1.0, 41k iters): **dones 0** ✓, anchor 0.286 (best),
body 0.028 ✓, joint mean **0.356** / final **0.280** (<0.3 steady
state). w=1.0 holds balance but drops mean only ~0.035/6k (~2 rounds to
gate); jointrw7 uses **weight 1.5** (3:1 joint:anchor, between stable
2:1 and broken 4:1) — gate: dones stay 0 while mean falls faster than
0.035/6k; revert to 1.0 if terminations return.

### ✅ M4/M5: PHASE D ACCEPTANCE — jointrw9 (2026-12-21)

`2026-12-21_14-22-34_jointrw9/model_58989.pt` (59k iters total,
w=1.5 joint reward, entropy 0.001, eval-matched sampling):

| gate | target | result | |
|---|---|---|---|
| joint L2 mean | < 0.3 rad | **0.2207** | ✅ |
| body pos mean | < 0.3 m | **0.0206** | ✅ |
| falls (dones) | ≈ 0 | **0** / 1500 steps (30 s) | ✅ |
| clip / env | walk1 / mjlab | walk1_subject1 / mjlab warp | ✅ |

`[seg]` block 0 collapsed 0.765 → **0.209** (cold-start starvation fixed
by start-sampling + 30 s episodes); all blocks 0.17–0.27; worst joint
right_knee 0.046 rad; anchor 0.123 m (campaign best). Baseline stock PMT
ckpt was joint 0.687 ❌ → trained policy 0.221 ✅, body 0.038 → 0.021.

**Campaign path (D2, mjlab GPU fine-tune):** run-1 undertrained (1.122,
death loop) → resume 9k (0.888, no joint term) → joint-reward injection
jointrw1-4 (→0.391) → w2.0 trial (precision 0.2365 but 30 dones) →
revert w1.0 (stable) → w1.5 (0.322) → [seg] cold-start diagnosis →
eval-matched sampling → **0.221 ✅**. Levers that mattered: joint reward
term (mjlab ships none), weight balance vs anchor (1.5 = 3:1), entropy
0.001, train/eval sampling match.

M4 (fine-tune) and M5 (acceptance) CLOSED. D2 tracks walk1 in mjlab.
Next per plan: D3 (measurement tool + first recorded measurement), then
D4 perceptive input build; D5 stays parked.

### D3 — measurement tool (2026-12-21, sandbox)

`tools/whole_body_diagnostics/` extends the `glim_diagnostics` /
`evaluate_*` JSON lineage to whole-body control:

- **`mjlab_tracking_report.py`** — runner that mirrors
  `mjlab_eval_local.py`'s construction EXACTLY (play cfg, corruption
  off, reference read after `env.step` = PMT off-by-one convention), so
  numbers stay comparable with the D2 acceptance row, then emits one
  JSON report (stdout + `--out`).
- **`metrics.py`** — pure-numpy kernels: joint err (mean/max-step/
  final), anchor XY+Z position, wrapped yaw heading, anchor lin-vel,
  body skeleton shape (mjlab relative-frame convention), foot slide
  (robot foot speed during reference stance), contact timing (mismatch
  rate + best lag ±10 steps). **Stance = kinematic proxy (foot |v_xy| <
  0.25 m/s), not contact forces** — stated in every report.
- **`tests/test_body_diagnostics.py`** — 8 tests (yaw wrap, stats,
  slide, lag recovery, honesty-parameter enforcement); suite subset
  14/14 green (full-suite collection needs scipy/open3d — pre-existing
  sandbox gap, CI covers).

Honesty rules enforced in code: `build_report` refuses to emit without
the full parameter set (engine/task/ckpt/clip/rate/dt/decimation/
envs/steps/duration/sampling/gains/caveats) and at least one caveat;
caveats carry vs-reference-not-GT, cross-engine non-comparability, no
paper-number comparison, single-run re-measure, stance-proxy disclosure.
Gains read from the MJCF at runtime (`gainprm[0]`/`dampingprm[0]` per
joint).

**First measurement:** pending — run on the laptop against the accepted
checkpoint (jointrw9 / model_58989, walk1, 1500 steps, 16 envs) and
paste the JSON; it gets recorded verbatim here with all parameters.

### D3 first recorded measurement (2026-12-21, laptop RTX 2060)

Tool: `tools/whole_body_diagnostics/mjlab_tracking_report.py` (tests
8/8). Artifact: `~/g1_pmt/d3_walk1_jointrw9.json`. Summary line:
**joint mean=0.2218 rad, body mean=0.0205 m, terminations=0 → TRACKS**;
heading 0.0356 rad, foot slide 0.0601 m/s (stance fraction 0.716),
contact mismatch 0.0683 @ lag 0 steps (corr 0.821).

```json
{
  "tool": "whole_body_diagnostics.mjlab_tracking_report",
  "schema_version": 1,
  "parameters": {
    "engine": "mjlab 1.6.1 (mujoco_warp via warp 1.20.1), torch 2.15.0+cu132, device NVIDIA GeForce RTX 2060",
    "task": "Mjlab-Tracking-Flat-Unitree-G1 (play cfg: corruption off, pose_range={}, episode_length 1e9)",
    "checkpoint": "/home/alhemdani/PMT/logs/rsl_rl/d2_walk/2026-12-21_14-22-34_jointrw9/model_58989.pt",
    "motion_clip": "/home/alhemdani/g1_pmt/walk1_mjlab.npz",
    "control_rate_hz": 50, "sim_dt_s": 0.005, "decimation": 4,
    "num_envs": 16, "steps": 1500, "duration_s": 30.0,
    "sampling": "frame-0 start (time_steps=zeros), no reset within the rollout, startup DR active (base_com, encoder_bias, foot_friction), reference read after env.step (PMT eval off-by-one convention)",
    "gains_source": "compiled <position> actuators of the live env model: kp = gainprm[0], kd = -biasprm[2] (mjlab BuiltinPositionActuatorCfg stiffness/damping)",
    "gains": {
      "arms (shoulders x6, elbows x2, wrist_roll x2)": {"kp": 14.2506, "kd": 0.9072},
      "hips (pitch/yaw x4), waist_yaw": {"kp": 40.1792, "kd": 2.5579},
      "hip_roll x2, knees x2": {"kp": 99.0984, "kd": 6.3088},
      "waist_roll/pitch, ankles x4": {"kp": 28.5012, "kd": 1.8144},
      "wrist_pitch/yaw x4": {"kp": 16.7783, "kd": 1.0681}
    },
    "stance_rule": "kinematic proxy: foot horizontal speed < 0.25 m/s (not contact forces)",
    "caveats": [
      "All metrics are vs the command reference, not ground truth.",
      "Cross-engine sim2sim divergence is documented in whole-body-control-phase.md section 5; numbers are engine-stamped and not comparable across engines.",
      "No comparison to paper numbers (different physics, assets, and clips).",
      "Single run - re-measure before reusing.",
      "Foot contact is a kinematic stance proxy, not measured contact forces."
    ]
  },
  "metrics": {
    "joint_pos_err_rad": {"mean": 0.2218, "max_step_mean": 0.4335, "final_step_mean": 0.2258},
    "anchor_pos_err_m": {"mean": 0.1218, "max_step_mean": 0.1795, "final_step_mean": 0.0668, "z_mean": 0.0094, "z_max": 0.0333},
    "anchor_heading_err_rad": {"mean": 0.0356, "max_step_mean": 0.1445, "final_step_mean": 0.0379},
    "anchor_lin_vel_err_mps": {"mean": 0.1548, "max_step_mean": 0.3969, "final_step_mean": 0.1230},
    "body_shape_err_m": {"mean": 0.0205, "max_step_mean": 0.0380, "final_step_mean": 0.0224},
    "foot_slide_mps_during_ref_stance": {"per_foot_mps": [0.0503, 0.0699], "mean_mps": 0.0601, "stance_fraction": 0.716},
    "contact_timing": {"stance_mismatch_rate": 0.0683, "best_lag_steps": 0, "lag_corr": 0.8212},
    "falls": {"dones": 0, "timeouts": 0, "terminations": 0}
  }
}
```

(Full-precision JSON with all 29 per-joint gain entries:
`~/g1_pmt/d3_walk1_jointrw9.json` on the laptop; gains grouped above by
motor class - each class shares one stiffness/damping pair.)

**D3 CLOSED:** tool + tests + JSON sample + first measurement recorded
with all parameters stated (engine/asset/clip/rate/gains/caveats).

### D4 vision contract (pinned 2026-12-21, dual-sourced)

Export: `tools/whole_body_control/export_pmt_vision_onnx.py` →
`~/g1_pmt/pmt_vision.onnx` **GREEN** — parity max|torch-ort| = 2.146e-06,
3.6M params, `G1_PMT_VISION_ONNX_SHA256=2269cd26a49707d0e2baf5dc549b146339127b73bda33e085186a1f708fb1589`
(fallback ckpt `distill_bigmap_walkdance.pt` shares the class; its
`student.`-prefixed state dict is handled by the overridden load).

Six ONNX inputs (dims = ckpt `policy_metadata.obs_schema` + normalizer
shapes; term orders = PMT source):

| input | shape | order / source |
|---|---|---|
| `policy` | (1, 2060) | cmd 580, robot_motion 580, base_ang_vel 30, jp 290, jv 290, act 290 (hist 10; `TransformerDistillSteppingStoneObservationsCfg.PolicyCfg`, `student_motion` = raw clip) |
| `proprio` | (1, 93) | gravity 3, ang_vel 3, jp_rel 29, jv_rel 29, last_action 29 |
| `proprio_history` | (1, 10, 93) | oldest-first |
| `command_window` | (1, 21, 38) | v3, w3, g3, q29 per frame t−10..t+10 |
| `motion_anchor_delta_window` | (1, 21, 3) | R_anchor^T (p(t+k) − p(t)) |
| `vision` | (1, 374) | 187 heights + 187 validity mask |

Vision scan (adapter MUST reproduce):

- Grid: `GridPatternCfg(resolution=0.1, size=(1.6, 1.0))` yaw-aligned on
  `torso_link` → xs = (arange(17)−8)·0.1 ∈ [−0.8, 0.8],
  ys = (arange(11)−5)·0.1 ∈ [−0.5, 0.5].
- **Flat order = y-major** (IsaacLab `ordering="xy"` default, PMT sets no
  override): `k = j·17 + i` — outer loop y, inner loop x. The network
  reshapes `flat → (17, 11)` and pairs cells with its own coord buffers;
  that fixed sensor-order pairing is what trained, so the adapter feeds
  sensor order, not the "geometrically obvious" x-major.
- Ray: origin = (torso_xy + R_yaw·(x_i, y_j), torso_z + 20 m), direction
  world −z (ray_alignment yaw affects pattern placement only);
  `rel_h = torso_z − hit_z` (`sensor_height` = prim z — the nan-fill
  default 0.78 confirms it; +20 is ray-origin only), clip ±3, validity =
  isfinite before fill (no-hit → fill 30 → clipped, mask 0).
- Eval determinism: `VisionCfg.enable_corruption=False`; adapter runs
  dropout 0 / noise 0 (training baked ±0.06 noise + 0.1 dropout into the
  normalizer stats; deterministic input documented as the deploy mode).
- Blind probe (paper's zeroed-grid ablation) =
  `zero_height_scan_for_vision`: heights 0, mask 1 (schema-preserving).

Adapter build (next): extend `src/g1_sim/g1_sim/pmt_policy.py` — switch on
ONNX input names; group assembly per table above; env guard
`G1_PMT_VISION_ONNX_SHA256`.

### D4 measurement: BLOCKED - all released perceptive ckpts structurally blind

**Built and validated (2026-12-21, reusable the moment a live ckpt exists):**

- Export `export_pmt_vision_onnx.py` -> `~/g1_pmt/pmt_vision.onnx`,
  parity max|torch-ort| = 2.146e-06, SHA
  `2269cd26a49707d0e2baf5dc549b146339127b73bda33e085186a1f708fb1589`.
- Adapter: `pmt_policy.py` vision branch (6-input dispatch, `_POLICY_TERMS_VISION`
  = 2060 sum-verified, y-major `vision_scan` with geom-group terrain split,
  `G1_PMT_VISION_BLIND` zeroed-grid mode) - offline raycast tests (flat/box/
  yaw/miss) + feed-shape tests pass; container runs execute end-to-end.
- Terrain probe scene `scene_terrain.xml` (features <= 0.12 m, absolute include).
- `run_pmt_acceptance.py` reports `policy_kind: vision`.

**Evidence that no released ckpt has a height-scan -> action path:**

| checkpoint | path status | proof |
|---|---|---|
| `distill_bigmap_walkdance.pt` | dead | `intent_gate.alpha`/`residual_gate.alpha` all 0 (128/29); `residual_policy.4` + `intent_modulator.4` exactly 0 (zero_init_last_linear) -> ReZero deadlock warned at `vtac.py:252`; `map_transformer` trained only via critic |
| `ppoft_vision_bigmap_walkdance.pt` ("deployable vision-conditioned" per README, 71.9) | dead | same zero gates/last-layers; **measured `max\|daction\| = 0.0`** for zeroed vs perturbed vision feeds |
| `perceptive_motion_token_tracker.pt` (80.9) | dead | saved `adapter_mode="no_adapter"`, `adapter_delta_scale=0` -> PMA forward returns zeros (`token_tracker.py` no_adapter branch); scan is "PMA inputs only" per its own `deployed_actor_contract` |
| `pcrbt_100style.pt` (62.4) | dead | `adapter_mode=no_adapter`, `delta_scale=0`, `gate_bias=-4` |

Empirical consistency: perceptive and `G1_PMT_VISION_BLIND=1` runs are
**identical to 4 decimals** (walk1 flat: joint 0.2861@0.05s -> FELL 0.60 s;
walk_dance_raw flat: FELL 1.25 s) - the scan cannot be influencing actions.
All numbers engine-stamped g1_sim; walk1/walk_dance raw survival there also
carries the known cross-engine divergence (section 5).

**Consequence:** the D4 perceptive-vs-blind measurement awaits a checkpoint
whose scan reaches the action (open gates / non-zero-init last layers, or a
tracker saved with a live adapter). Owner ask to PMT (combines with the
standing `robot_lafan1` ask): a deployable perceptive checkpoint, or release
of the `no_identity_gate`/live-adapter ablation saves.

#### D4 deep-dive (2026-12-21): public surface exhausted - 5th artifact also dead

Swept per owner direction ("keep digging for a live ckpt path"):

- **Repo surface:** single branch, no tags/releases; all 14 git-hosted ckpts
  are the complete set; issues #1-#4 unrelated (assets/LFS/demo bug/version
  question); no adapter-stage task in `configs/task/`; ablation configs exist
  (`vision_transformer_no_identity_gate` = PlainResidual, vision always on)
  but ship no checkpoint.
- **Paper (arXiv 2606.08059):** their INTERNAL eval model is vision-live -
  zeroing the grid costs **24.8 pp** (Full PMT 55.1% vs No vision 26.5% in
  the ablation table); gates + final residual layers are zero-init at
  insertion and opened by fine-tuning. The live artifact exists only in
  PMT's internal training storage.
- **Demo (acodedog.github.io/perceptive-bfm, MuJoCo WASM + ONNX):** mirrored
  at `ImChong/Robot_Learning_Sim2Sim_Online public/perceptive-bfm/`.
  `transformer_policy.onnx` (11.5 MB, from internal run
  `g1_rgmt_vision_teacher_student_latent_anchor_ppo_finetune/model_999999.pt`)
  has the deploy contract `policy_obs 2153 | history_tokens 10x93 |
  cmd_tokens 21x41 | vision 374 -> actions 29`, `is_vision_policy: true`,
  `action_scale: 1.0`, exact mjlab gains - **and is ALSO vision-dead**:
  measured max|daction| = 0.0 for vision perturbations (vs ~2.0 for the
  other three inputs); graph contains the same four all-zero tensors
  (`intent_modulator.4.weight/bias`, `residual_policy.4.weight/bias`)
  terminating the vision path at depth 31/32.
- **Also recovered for later use:** repo `assets/` ships 99 raw/optimized
  terrain clip pairs + `g1_29dof_big_map.stl`; the demo ships
  `g1_29dof_big_map.xml` + robot meshes + 16 demo motions.

**Conclusion:** every publicly available artifact (4 repo ckpts + the demo
ONNX) has a structurally dead height-scan -> action path. The perceptive
measurement needs PMT's internal open-gate checkpoint (owner ask, combines
with `robot_lafan1`) or a self-rescue fine-tune (open gates + reinit heads,
train in mjlab - a new milestone). D4 tooling (export, adapter, y-major
scan, terrain scene, blind mode, sensitivity probe) is complete and reuses
directly once a live model exists; the demo's 4-input deploy signature is
recorded above for a drop-in adapter branch.

### D4b self-rescue training plan (approved 2026-12-21: "send ask + D4b training")

Owner ask sent in parallel (open-gate ckpt / no_identity_gate release +
robot_lafan1). Meanwhile we train a live perceptive policy ourselves in
mjlab, following the paper's OWN recipe: *"gate vectors alpha initialized
to zero, while the residual MLPs retain standard initialization"* - the
released ckpts violate this by zeroing the last layers too, which causes
the deadlock their code comment warns about. Rescue = reinit the four zero
tensors (standard init), keep alpha=0 (identity start preserved: output is
still exactly 0 at init, but alpha gradient is now nonzero), warm-start
everything else from ppoft, fine-tune on terrain with the scan input.

Recon (mjlab 1.6.1 wheel + rsl-rl-lib 5.4.2, all verified in source):

- **Sensor:** `RayCastSensorCfg(frame=torso, pattern=GridPatternCfg
  size=(1.6,1.0) res=0.1, ray_alignment="yaw", max_distance=30,
  include_geom_groups=(terrain,))`; `TerrainHeightSensor` computes
  `frame_z - hit_z` = PMT formula; miss -> -1.
- **Obs:** mjlab `height_scan` term exists (`frame_z - hit_z`, miss ->
  max_distance); per-term AND per-group `history_length` +
  `flatten_history_dim` with CircularBuffer (Isaac semantics). Stock terms
  for everything proprio (`base_ang_vel`, `projected_gravity`,
  `joint_pos_rel`, `joint_vel_rel`, `last_action`, `generated_commands`).
  **Custom terms needed (3):** `command_window` (21x38),
  `motion_anchor_delta_window` (21x3), `robot_motion` sonic window (580) -
  computable from the motion command's clip (same math as g1_sim
  `_teacher_windows`); plus a vision term (heights clip +-3 + validity
  mask = 374).
- **Terrain:** `TerrainEntityCfg(terrain_type="generator", ...)` with
  primitive/heightfield sub-terrains (BoxRandomGrid, HfWave, stepping
  stones...); tracking env currently `terrain_type="plane"`.
- **Network plug:** mjlab runner passes a TensorDict of obs groups to
  rsl_rl; `resolve_callable("module.path:Class")` accepts dotted paths for
  `class_name`; PPO's model surface = (get_hidden_state, reset,
  update_normalization, output_distribution_params, get_output_log_prob,
  output_entropy, get_kl_divergence, is_recurrent, forward). PMT's
  `VisionTransformerActorCritic` was built against this family - use
  directly if the surface matches, else thin wrapper.
- **Warm start:** mjlab's `runner.load` migrates legacy `actor.*` keys and
  would mangle PMT keys -> bypass: construct models, load ppoft
  `model_state_dict` (strip nothing; it is already unprefixed), reinit
  `residual_policy.4.*` + `intent_modulator.4.*` with standard init
  (kaiming/orthogonal matching sibling layers), alpha stays 0.
- **Action contract:** residual `q_ref + a` (action_scale 1.0) - verify
  mjlab JointPositionAction scale/offset wiring matches during M1.

Milestones (build order, no re-asking):

- **M1 env:** extend `mjlab_train_joint.py` - PMT obs groups
  (policy 2060 / proprio 93 / proprio_history 10x93 / command_window
  21x38 / delta 21x3 / vision 374), raycast sensor + 3 custom terms +
  vision term, generator terrain (LOW amplitude first), D2 reward set
  (motion_joint_pos w1.5, sampling start, episode 30 s).
- **M2 network:** model class_name dotted-path to PMT class (or wrapper);
  critic likewise; warm-start loader + zero-head reinit; smoke 100 iters.
- **M3 gate check:** after smoke, alpha gradients nonzero / alpha moves;
  sensitivity probe (daction != 0) on the trained-in model.
- **M4 train:** D2-proven recipe on terrain (entropy 0.001, tensorboard,
  512 envs, resume rounds as needed).
- **M5 verify:** alpha > 0, sensitivity > 0, eval flat + terrain.
- **M6 D4 measurement:** perceptive vs `G1_PMT_VISION_BLIND` zeroed scan
  on terrain - joint/body/falls, engine-stamped - the blocked D4 number.

**D4b asset check — qingxin-bfm on HuggingFace (2026-12-21):** org
`qingxin-bfm` (university, github HHT0003) has **models: 0** and exactly one
dataset: `qingxin-bfm/all-experts-motion-perceptive-BFM-new` - **gated**
(accept conditions in browser; sandbox cannot access), 22.9 GB, README
empty, last updated Aug 31. Contents are **motion clips, no checkpoints**:
`lafan1_g1_npz/` = **40 LAFAN1 clips retargeted to G1 at 50 Hz npz**
(dance1/2 multi-subject, fallAndGetUp1-3, fight1, fightAndSports1, jumps1,
walk3 x5 subjects, walk4, ...) - this is the `robot_lafan1` asset named in
the owner ask; plus `g1_mimic_npz_50hz_prefix1of3` (BONES-SEED shards),
`kick`, `box_omnicontact_contact_augmented`, `stage_1_pickup_box` /
`stage_2_walkwithbox` / `stage_3_placebox`. Consequences: (1) no open-gate
ckpt here - D4b self-rescue and the owner ask both stand; (2) robot_lafan1
motions = this folder (user accepts gate, then `hf download ... --repo-type
dataset --include 'lafan1_g1_npz/*'`); (3) extra training motions available
but walk1 stays the D4b reference clip unless the user says otherwise
(clip-focus rule).

### D4b M1-M3 build + smoke (2026-12-21/22, laptop RTX 2060)

- **M1+M2 built** `8de563a`: `mjlab_train_vision.py` + `pmt_vision_models.py`
  (rsl_rl 5.4.2 wrappers around `VisionTransformerActorCritic`, shared inner,
  actor/critic param-state split, warm start) + `verify_d4b_term_math.py`
  (window math bit-exact 0.000e+00 vs `_teacher_windows`; dims policy 2060 /
  critic 866 / proprio 93 exact).
- First-execution fixes: scan frame `entity="robot"` (`robot/torso_link`,
  `f768309`); torch `Normal` uses `.scale` not `.std` (`91018e1`); runner
  logging surface `output_std`/`output_mean`/`detach_hidden_state`
  (`c7d13d9`); `as_onnx` export model - flat 4318-dim obs -> group unflatten
  -> deterministic mean (`3caa9c8`); square terrain patches 16x16
  (`cdb987f`); ONNX `deepcopy` -> fresh-module rebuild, non-leaf vision
  tensors (`39dc5e9`).
- **M2 smoke PASS** (flat, 100 iters): 7 obs groups exact; architecture
  matches ckpt (trunk 2287 / critic 930 / residual 2217 / Conv2d(2,..)); warm
  start strict-load + **revived 4/4 zero heads**; full PPO cycle ran.
- **M3 gate PASS:** `intent_gate.alpha` 3.16e-03, `residual_gate.alpha`
  3.42e-03 - off zero, ReZero deadlock broken.

### D4b M4 terrain blocks + M5 eval gate (2026-12-22)

- **terrain_a** (+2000, epochs 3, ~4.6 s/iter): reward -0.39 -> 0.58,
  episodes 3.8 -> 12.1 s, alpha -> 8.5e-03 / 1.80e-02. OOM at minibatch 6144
  on 6 GiB (reverted to 4x3072; epochs 5->3 for speed).
- **terrain_b** (+3000): reward 0.58 -> **1.81**, episodes 12 -> 37.5 s,
  vel errors x4-18 better, ee kills 42 -> 13 - but pose tracking regressed.
- **M5 eval (`mjlab_eval_vision.py`, D2-comparable protocol) - GATE FAIL:**

  | ckpt | flat joint | flat body | dones | terrain joint |
  |---|---|---|---|---|
  | model_2098 | 1.574 | 0.084 | 1896 | 1.579 |
  | model_5097 | **2.153** | 0.110 | 494 | 2.142 |

  alpha at 5097: intent 1.01e-02 / residual 3.18e-02 (gates open slowly;
  flat ~ terrain = vision still effectively dark).
- **Diagnosis (source-verified):** mjlab reward stds == PMT `RewardsCfg`
  (body_pos 0.3 / anchor 0.3 / vel 1.0 / 3.14) and **neither ships a joint
  term** (ours added D2-style w1.5/std0.5). At current errors the tight exp
  kernels are dead (joint e^-9, anchor-on-terrain e^-25): only velocity +
  survival teach -> reward farms while pose regresses. D2 never hit this -
  flat training lets errors enter the alive regions early, body terms carry
  joint error down, the joint term wakes = the 0.888 -> 0.60 -> 0.22
  compounding. Terrain-first M4 sequencing starved the pose gradient; flat
  walk1 joint<0.3 is the D4 acceptance gate anyway.
- **Pivot (ask_user `d4b_pivot` -> user chose "flat-first recovery"):**
  resume `terrain_b/model_5097` with `G1_PMT_VISION_TERRAIN=0`, w1.5/std0.5
  unchanged, +3000 (`flat_a`), eval at checkpoint; terrain stage (M6
  perceptive-vs-blind material) returns after the flat gate passes.

### D4b wiring defects found + warm-start line closed (2026-12-22)

- **flat_a FAILED (2.24)** -> full trend warm start 1.24 -> 1.57 -> 2.15 ->
  2.24 = fine-tune net-destructive. Base-proxy `model_99` (1.239 / 0 dones
  6040) beat every fine-tune -> warm-start integrity check opened.
- **Defect 1 — joint-order permutation (FIXED `0c84a6c`).** The ppoft ckpt
  operates in Isaac-Lab BFS joint order; mjlab uses menagerie MJCF order
  (`pmt_npz_to_mjlab.py` proves they differ). The trainer/eval fed MJCF-order
  joint slices into the network and applied BFS actions as MJCF. Fix =
  name-mapped `_permute_obs` at the wrapper boundary (training+eval+export),
  actions/_params kept MJCF for rsl_rl. Body slices unmapped (PMT
  `TRACKED_BODY_NAMES` == mjlab list). Base re-eval: 1.239 -> **0.900**,
  deaths 6040 -> 3511.
- **Defect 2 scare — scan geom filter (MISDIAGNOSIS, reverted `4db4912`).**
  Static analysis missed our own `regroup_terrain_geoms` (scene spec_fn moves
  all terrain geoms to group 1 before the sensor filter) => `(1,)` was
  terrain-only and correct all along. `(0,)` selected leftover robot geoms,
  dropped terrain from the render-context BVH, and segfaulted mujoco_warp.
  Evidence: (1,) and None(all-groups) evals identical (0.900/0.901,
  3510/3511), None vision@t0 mask 1.0. Vision was never broken.
- **Deterministic step-5/6 death diagnosed** (`ee_body_pos` only, anchor
  fine): eval ee-diag (added `50b0a21`) showed ankles never cross, wrists
  cross first in 16/16 envs — arms sag below reference.
- **Warm-start fine-tune closed by pre-agreed kill criteria:** block1
  (std0.5) joint 1.23 / absmax 4.76 / deaths 1480; block2 (std1.0, joint
  kernel lever `881285b`) joint **2.68** / absmax **7.6** / deaths 195 —
  survival improved every block while tracking diverged (0.90 -> 1.23 ->
  2.68); training reward-hacks survival with joints pinned (train joint err
  2.94, kernel dead even at std1.0, action std 0.07). Verdict: warm-start
  transfer NOT robust -> **pivot to scratch+vision** (user's pre-agreed
  deal). `G1_PMT_JOINT_STD` env lever added (`6762e02`).

### D4b scratch+vision line: a -> b -> c (2026-12-22, laptop RTX 2060)

- **scratch_a (3000 iters, random init, std2.0, entropy default 0.005):**
  best-ever tracking for the vision line (joint 0.603 / body 0.041) but
  `Mean episode length` pinned at exactly **6.00**, `Mean reward` 0.06 —
  death trap: from-scratch arms sag, 4-body `ee_body_pos` kills every
  episode at step 5-6, policy never sees past f6, cannot learn arm control.
- **Curriculum fix (`293efc3`):** training-only `ee_body_pos` keeps ankles
  (never fired) and drops wrists; `anchor_pos` still kills falls. **Gate
  eval NOT patched** — keeps PMT's full 4-body termination.
- **scratch_b (resume + curriculum, +3000):** trap broken — episode length
  6.00 -> **121.77**, reward 0.06 -> 3.31, eval deaths 3693 -> 144,
  first honest eval joint = **0.835** (real episodes), body 0.050, joint
  reward term alive (0.0917).
- **scratch_c (resume, +3000; total 9000 iters / ~10.5 h):**
  - training: episode length **1423/1500** (~95% max), ALL episodes end
    `time_out` (zero terminations of any type), reward **60.55**, train
    joint err 2.00 -> 1.07, joint reward term 1.26, action std 0.82 -> 0.54.
  - eval (full 4-body, gate conditions): **dones = 0** (all 4 ee's never
    cross), **body 0.052** < 0.3 ✅, joint **0.712** (0.835 -> 0.712,
    descending) ❌ vs 0.3, absmax 7.7 / mean|a| 0.79 (watch item: if joint
    plateaus while action_rate climbs -> touch lr/clipping, not before).
  - **Gate status: no-fall ✅, body ✅, joint 2.4x away and stepping down
    ~0.12/block.** D2's `model_58989` (0.22) remains the flat stopgap.
- Next: chain `scratch_d+` (same config, load newest scratch_* ckpt);
  terrain stage + M6 perceptive-vs-blind return after joint < 0.3.

### Scratch+vision line — blocks d–f (2026-12-24)

| run | eval joint | eval body | eval deaths | train reward | train joint err |
|---|---|---|---|---|---|
| scratch_d | 0.610 | 0.040 | 0 | 95.4 | 0.799 |
| scratch_e | 0.492 | 0.032 | 0 | 117.4 | 0.620 |
| scratch_f | **0.443** | **0.030** | 0 | — | — |

Gate (joint < 0.3): ~2 blocks at the current pace. Eval trajectory
0.835 → 0.712 → 0.610 → 0.492 → 0.443; body flat ~0.03; zero deaths
since scratch_c. Action std decays 0.66 → 0.37 (entropy 0.005);
eval absmax 7.0 → 9.9 → 8.7 (spike receded; watch item).

**Push recovery MEASURED (scratch_f, eval `--push`, `f7da5f1`):**
push_robot re-enabled at training strength (±0.5 m/s translation,
±0.52/±0.78 rad angular, kick every 1–3 s) → **0 terminations over
1500 steps × 16 envs**, joint 0.439 vs 0.443 clean (kicks barely dent
tracking). Claim: absorbs training-distribution velocity kicks and
re-stabilizes onto the reference. Boundary: kicks ≤ training
strength; getting up from a completed fall is a terminal reset, not
claimed. Earlier 0-done evals were push-free (play cfg pops
push_robot) — pushes now opt-in via `--push`.

**Recovery envelope (MEASURED, eval `--push-speed`, scratch_f):**

| x/y kick | vs training | total terminations / 1500×16 | real falls (`anchor_pos`) | limb sweeps (`ee_body_pos`) |
|---|---|---|---|---|
| 0.5 m/s | 1× | **0** | 0 | 0 |
| 1.5 m/s | 3× | 30 | 7 | 27 |
| 2.0 m/s | 4× | 79 | 16 | 66 |

(by-type counts events and slightly exceeds the done count where flags
overlap.) Interpretation: **most terminations under hard kicks are limb
sweeps, not pelvis drops** — the robot largely stays upright but its
stumble-recovery swings a wrist/ankle under 0.25 m; true falls are the
minority (7 / 16). Visuals agree: 1.5 m/s ≈ almost all kicks survived,
2.0 m/s ≈ mixed. Robustness margin ≈ 3× above the training
distribution; widening further = push-augmentation change
(velocity_range), only if ever needed.

**Reference re-anchor (user decision):** the training line switches to
`walk1_subject2_mjlab.npz` (LAFAN1 walk1 subject2: mean 0.77 / median
0.84 m/s, L/R shoulder antiphase corr -0.60 = natural arm swing, clean
of sub-0.25 body dips; subject1 - our original walk1 - has in-phase
arms corr +0.55 and is parked at scratch_g: joint 0.416 / body 0.029 /
0 deaths on the s1 gate eval). **The flat gate is re-measured on
walk1_subject2 with the same thresholds** (joint < 0.3, body < 0.3, no
fall). s1 skill will drift during the fine-tune (accepted); mixed-clip
blocks restore it only if ever needed. Zero-shot s2 baseline: joint
0.980, 32 ee_body_pos wrist-touches (reference-locked t=13.7 s, no
falls) - training uses ankles-only ee so these don't kill blocks.
Showcase window: `walk1s2_walkwin_mjlab.npz` (best-translating 32 s
cut; s2's opening 30 s is a 0.9 m loop - clip content, not a bug).

**Video tool (`be553ee`):** `tools/whole_body_control/render_d4b_video.py`
— offscreen mp4 (`render_mode="rgb_array"` → `env.render()`,
imageio-ffmpeg = hard mjlab dependency; camera tracks env 0;
1280×720 @ 25 fps; `--terrain` for the M6 material). scratch_e clip
rendered and reviewed good by the user.

### s2 style line (a–m): segment gate, full-clip generalisation, gate deadlock (2026-12-26/27)

The line resumes `scratch_g` on `walk1_subject2_mjlab.npz`. Two eval
protocols matter and must not be conflated: **opening** = full-clip
first 1500 steps from frame 0 (what the D2-style gate measures);
**window** = `walk1s2_walkwin_mjlab.npz` first 1500 steps (a later,
translating segment; the honest overall-walk probe). Gate thresholds
unchanged (joint < 0.3, body < 0.3, no fall). Zero-shot s2 baseline
(scratch_g): joint 0.980, 32 wrist `ee_body_pos` deaths, 0 falls.

**Opening-segment blocks (sampling=start, eval-matched):**

| run | config delta | opening joint/body | dones | absmax |
|---|---|---:|---:|---:|
| style_s2_a (+3000) | resume scratch_g, joint std 2.0 | 0.457 / 0.027 | 0 | 5.118 |
| style_s2_b (+3000) | resume a, std 2.0 | 0.390 / 0.024 | 0 | 5.580 |
| style_s2_c (+3000) | resume b, std 2.0 | 0.371 / 0.024 | 0 | 6.172 |
| style_s2_d_std1 (+2000) | resume c, **std 2.0 -> 1.0** | **0.290 / 0.022** | 0 | 6.606 |

Train finals: a reward 142.25 / ep len 1460 / joint err 0.5780;
b 149.89 / 1490.5 / 0.3372; c 154.50 / 1500 / 0.3392 (b->c eval
-0.019 = noise, train flat -> plateau criteria hit); d_std1
152.14 / 1492.4 / 0.2863. d_std1 **passes the opening-segment gate**
(margin only 0.010; absmax creeping 5.12 -> 6.61). User video review:
performing badly overall -> diagnostic eval of d_std1 on the window:
joint **0.794**, body 0.060, **27 dones** (anchor_pos 7, ee 23),
anchor 1.379/1.769 m, absmax 8.022; worst joints diffuse (elbows
0.189, knees 0.183/0.179, ankles 0.164, wrists 0.161); lag negligible
(k=+1: 0.787 vs k=0: 0.794). **Root cause:** trainer hard-codes
eval-matched `sampling_mode="start"` + 30 s episodes
(`mjlab_train_vision.py`), so the line only ever trained/evaluated
the first 30 s (s2's opening loop). Lever added (`00629e6`):
`G1_PMT_SAMPLING_MODE` (default `start` = stock behaviour).

**Full-clip generalisation blocks (window eval unless noted):**

| run | config delta | window joint/body | dones | anchor mean/final | opening joint |
|---|---|---:|---:|---:|---:|
| e_uniform (+2000) | resume d, uniform, std1.0, entropy 0.01 | 0.599 / 0.044 | 0 | 2.415/10.136 m | — |
| f_uniform (+3000) | resume e, same | 0.539 / 0.040 | 0 | 2.189/8.090 m | 0.449 |
| g_anchor (+2000) | resume f, global-anchor w2/std1 + XY-term 1.5 m | 0.671 / 0.047 | 0 | 2.259/7.436 m | 0.540 (1 death) |
| h_anchorvel (+2000) | resume f, global w1/std1 + **anchor lin-vel reward** w1/std1, no XY-term | 0.549 / 0.039 | 0 | 1.162/3.731 m | 0.466 |
| i_anchorpos (+2000) | resume h, global **w2/std0.5** | 0.525 / 0.038 | 0 | 1.057/3.464 m | 0.446 |
| j_adaptive (+2000) | resume i, **adaptive** sampling | 0.516 / 0.036 | 0 | 2.402/9.896 m | 0.458 |

Findings in order: uniform sampling fixed survival (27 -> 0 dones)
and joint (0.794 -> 0.599 -> 0.539) but exposed gait-in-place root
drift (train `error_anchor_pos` 4.455, global-root reward 0.044 in
f). Stock wiring cause: `motion_global_root_pos` w0.5/std0.3
saturates ~1 m and stock `anchor_pos` termination is **z-only**
(`bad_anchor_pos_z_only`), so horizontal drift never terminates.
Levers added (`400a7b9`): `G1_PMT_GLOBAL_ANCHOR_WEIGHT/STD`,
`G1_PMT_ANCHOR_XY_THRESH` (full-position `bad_anchor_pos`).
`g_anchor` FAILED/abandoned: XY-term 1.5 m collapsed training
(ep len 497.5, reward 48.45, joint rewards collapsed) and eval
joint/anchor did not improve. Dense anchor lin-vel reward added
(`99b02cc`, opt-in `G1_PMT_ANCHOR_LINVEL_WEIGHT/STD`): `h` improved
train anchor lin-vel err 0.888 -> 0.555 and eval anchor ~halved
with ep len 1459 (no collapse); `i` tightening gave only marginal
gains (plateau). `j_adaptive` FAILED/abandoned: sampling barely
concentrated (entropy 0.984, top1 prob 0.0156), window anchor
regressed to 2.402/9.896 m.

**Orientation diagnosis (on i_anchorpos, window):** anchor_rot
mean/final **0.3935/0.4464 rad** (~23°), anchor_lin_vel
**0.4901/0.6033 m/s**, anchor_ang_vel **1.0268/1.0240 rad/s**
(joint 0.5229, anchor 1.0173/3.1495, body 0.0373) — heading/velocity
mismatch confirmed as the drift driver. Eval diagnostics +
orientation levers added (`5129a9c`): eval prints `[track]
anchor_rot/lin_vel/ang_vel`; trainer gains
`G1_PMT_GLOBAL_ANCHOR_ORI_WEIGHT/STD` and opt-in
`G1_PMT_ANCHOR_ANGVEL_WEIGHT/STD`.

**Stopped blocks (no final eval; superseded):** `k_orient`
(resume i, ori w2/std1 + ang-vel w1/std1.5) stopped by user during
the run — live performance plateaued like prior blocks.
`l_cleanreset` (k recipe + joint reset range lever `5437f4e`:
`G1_PMT_JOINT_RESET_RANGE`, default ±0.52 stock) stopped at ~497
iters per pre-agreed early-stop rule (train joint err 0.6111,
anchor_rot 1.1154, anchor_lin_vel 0.7354; reward 185.08 inflated
by new ori/ang-vel terms) — **clean-reset hypothesis falsified**
(stock MotionCommand adds uniform ±0.52 rad to every joint at
every reset; eval starts clean).

**Gate deadlock found (decisive):** gate diagnostic on
`i_anchorpos` (~41k cumulative iters): `intent_gate.alpha` mean
**-0.0036** / absmax **0.0575**; `residual_gate.alpha` mean
**-0.0015** / absmax **0.0452**. With GatedResidual, branch grads
scale with `tanh(alpha)` ≈ 0 (ReZero): the residual/vision pathway
never opened in the whole scratch/style line — the policy trained
as a plain proprio MLP, capping tracking at the observed plateau
and voiding any perceptive (terrain) claim. **Hack prepared:**
alphas filled to 0.5 in a copy of the i checkpoint
(`~/PMT/logs/rsl_rl/d4b_vision/hacked_alpha05/model_40985.pt`,
script output confirmed); `style_s2_m_alpha05` launched (+2000,
resume hacked ckpt; uniform, reset ±0.05, joint std1.0, global
w2/std0.5, lin-vel w1/std1, ori w2/std1, ang-vel w1/std1.5) —
**results pending at recording time**. Fallback if alphas collapse
back to ~0 or joint stays >0.8: fresh retrain with gate-init fixed
in the trainer (alpha init ~1.0 from step 0).

**Status:** best checkpoint = `style_s2_i_anchorpos` (window
0.525, opening 0.446, 0 dones; anchor still 1.057/3.464 m). The
d_std1 opening-segment pass (0.290) does **not** generalise to the
full clip — overall s2 acceptance remains open; terrain stage
paused until full-clip tracking + opened gates are demonstrated.
All trainer levers default to stock behaviour; eval defaults
unchanged apart from the added `[track]` anchor lines.

**m_alpha05 result — hack FAILED/abandoned (recorded post-hoc):**
alphas hacked to 0.5 barely moved in 2000 iters (intent mean
0.4995/absmax 0.5026; residual mean 0.4917/absmax 0.5015 — pinned,
not engaged), and the random residual pathway degraded the policy:
window joint **0.9029** (anchor 1.6593/6.2469 m, rot 0.7557 rad,
lin-vel 0.7669 m/s, ang-vel 0.8209 rad/s, dones 0, absmax 5.014);
opening joint **1.334**, **318 dones all `ee_body_pos`** (r_wrist
crossed median step 128, 16/16 envs); train reward 163.43 /
ep len 1398 / joint err 0.8552 / anchor_pos err 4.1297. Post-hoc
alpha hack on a converged gated-off policy does not work (branch
weights are near-init noise; alpha/branch do not co-adapt in
2000 iters). **Fallback implemented:** `G1_PMT_GATE_ALPHA_INIT`
lever in `PmtVisionActor.__init__` (`pmt_vision_models.py`, default
0.0 = stock; fresh construction only — resume/eval loads overwrite
from checkpoint, so old checkpoints/eval stay compatible). Fresh
gated retrain issued as `gated_scratch_a` (alpha init 1.0,
sampling=start stage-1 recipe mirroring the proven scratch line:
joint std 2.0, reset ±0.05, epochs 3, +3000) — gates must now
co-train from step 0; stage-2 (uniform + anchor levers) follows
only after stage-1 opening eval + gate diagnostic confirm engaged
alphas. Best checkpoint remains `style_s2_i_anchorpos` until then;
terrain stage stays paused.

**gated_scratch_a result (fresh, +3000; alpha-init 1.0, start
sampling, joint std 2.0, reset ±0.05, anchor levers on from step 0:
global w1/std1, lin-vel w1/std1, ori w2/std1, ang-vel w1/std1.5):**
train final reward 6.85 / ep len **127.19** / action std 0.81
(terminations: ee_body_pos 3.042 ankles-only, anchor_pos 1.667;
train joint err 1.8618, anchor_pos err 0.7439, anchor_rot 0.7338,
anchor_lin_vel 1.4754, anchor_ang_vel 3.1063). Eval opening:
joint **0.708** / body 0.036 / dones 160 / absmax 5.069; anchor
metrics strong on the loop segment (pos 0.0523 m, rot 0.1392 rad,
lin-vel 0.1021 m/s, ang-vel 0.3287 rad/s). Eval window: joint
1.468 / body 0.076 / dones 2679 (unseen segment at stage 1;
anchor_pos 0.0244 m is reset-masked by constant terminations).
Gate diagnostic: intent alpha mean **1.0083**/absmax 1.0240,
residual mean **0.9988**/absmax 1.0043 — alphas moved only ±0.02
(alpha learning is slow everywhere; engagement is via branch
gradients ∝ tanh(1.0) = 0.76 from step 0, vs ≈0.0 previously).
Read: **ahead of the old scratch trajectory** at equal iters
(old scratch_a @3000: ep len 6.00 death trap pre-curriculum;
scratch_b @6000 cumulative: ep 121.77, eval joint 0.835 / 144
dones) — ankles-only training + clean resets + anchor-from-step-0
avoid the death trap. Continuation: `gated_scratch_b` (+3000,
same recipe) until ep len >>1000 and opening deaths -> 0
(scratch_c analogue), then joint-std polish and uniform stage-2.
Best checkpoint remains `style_s2_i_anchorpos` until gated line
surpasses it; terrain stays paused.

**gated_scratch_b result (+3000, same recipe; 6000 cumulative):**
train final reward **110.48** / ep len **1428.29** / action std
0.66 (all terminations time_out; ee/anchor 0.0); train joint err
**0.7740** (from 1.8618), anchor_pos err 1.4774, anchor_rot
0.8794, anchor_lin_vel 0.4266, anchor_ang_vel 1.9290; rewards:
body_pos 0.9443, joint_pos 1.2150, global lin-vel 0.8313, global
ori 1.2684, global pos 0.4866, ang-vel 0.3413; **action_rate_l2
-2.5469 (jitter watch)**. Eval opening: joint **0.7680** / body
0.0525 / **dones 0** / absmax 6.031, mean|a| 0.841; anchor pos
0.3710/0.4502 m, **rot 1.6730/2.6372 rad** (heading diverges on
the loop segment), lin-vel 0.2144/0.0525 m/s, ang-vel
0.4857/0.2668 rad/s. Read: survival breakthrough at scratch_c
level by 6000 cumulative (old line needed 9000: ep 1423, dones 0,
joint 0.712; gated_b joint 0.768 is comparable/slightly worse),
but deterministic joint did not improve vs gated_a (0.708) —
high action std (0.66, entropy loss 29.2) + jittery actions +
loop-segment heading error are the watch items. Continuation:
`gated_scratch_c` (+3000, same recipe) to consolidate (old ladder
improved c->d 0.712 -> 0.610); if action_rate stays ~-2.5 with
joint plateaued, next levers are entropy-jitter reduction and
joint-std polish (2.0 -> 1.0, cf. d_std1). Best checkpoint
remains `style_s2_i_anchorpos` (opening 0.446) until the gated
line surpasses it; terrain stays paused.

**gated_scratch_c result (+3000, same recipe; 9000 cumulative;
eval only pasted):** opening joint **0.6640** (final 0.5292) /
body 0.0471 / dones 0 / absmax 7.391, mean|a| 0.874; anchor pos
0.2893/0.2186 m, **rot 0.2192/0.3567 rad** (from b's 1.6730 —
loop-segment heading fixed), lin-vel 0.1936/0.0564 m/s, ang-vel
0.3193/0.2289 rad/s. Segments uniform 0.55–0.80 (no blowup block);
worst joints now leg pitch (L ankle_pitch 0.197, R hip_pitch
0.160, L hip_pitch 0.145, R ankle_pitch 0.138); lag negligible
(k=+1 0.6629 ≈ k=0 0.6640). Read: descent resumed (b->c -0.104,
beyond noise; ahead of old scratch_c 0.712 @9000 cumulative) —
not a plateau, so the pre-agreed lever switch does not trigger
yet. Continuation: `gated_scratch_d` (+3000, identical recipe);
joint-std 2.0 -> 1.0 polish after d if joint stalls in the
0.55–0.60 band (cf. d_std1 on the old line). Best checkpoint
remains `style_s2_i_anchorpos` (opening 0.446) until the gated
line surpasses it; terrain stays paused.

**Full evaluation of gated_scratch_c (new protocol: identical
ladder block d cancelled by user; full eval after every run):**
window joint **1.1091** / body 0.0780 / dones 22 / absmax 7.393;
anchor pos 1.9074/2.2885 m, rot 1.2768/0.7948 rad, lin-vel
0.9556/1.0822 m/s, ang-vel 1.3691/1.1719 rad/s — unseen-segment
failure expected at stage 1 (survival vs gated_a window's 2679
dones greatly improved). Gates @c: intent mean 1.0107/absmax
1.0284, residual mean 0.9935/absmax 1.0180 (alpha movement is
always slow; engagement is via branch gradients ∝ tanh(1.0)
from step 0). Next single targeted block `gated_uniform_a`
(+3000, resume c): **uniform sampling + joint std 1.0 polish +
i/k anchor settings** (global w2/std0.5, lin-vel w1/std1, ori
w2/std1, ang-vel w1/std1.5), reset ±0.05 — combined changes
(time-efficient; each lever proven on the old line), with full
evaluation (opening + window + anchor) mandatory after it before
any continuation. Best checkpoint remains
`style_s2_i_anchorpos` until the gated line surpasses it on both
segments; terrain stays paused.

**gated_uniform_a full eval (+3000 resume c; combined changes) —
split result:** window joint **0.7306** / body 0.0543 / **dones 0**
(vs c window 1.1091 / 22 dones: uniform generalisation works);
anchor 1.6493/5.8049 m, rot 0.5946/1.0555 rad, lin-vel
0.7826/0.9826 m/s, ang-vel 0.8252/0.9820 rad/s, absmax 6.217.
Opening joint 0.6782 / body 0.0423 (vs c 0.6640; reset-masked),
anchor 0.1075/0.1659 m, rot 0.2354 rad, lin-vel 0.1654 m/s —
but **dones 1179** (survival collapsed on the opening segment;
user video of uniform_a shows mesh+robot stuttering = repeated
episode resets). Earlier user video of gated_scratch_c: tracks +
survives the opening loop but no sustained forward translation
(expected pre-uniform; opening segment content is a tight loop).
Combined-change shock suspected (std1.0 polish + anchor
w2/std0.5 stacked on uniform). Next: opening terminations-by-type
rerun to confirm the failing term, then a gentle uniform-only
block from gated_scratch_c (stage-1 std2.0/anchor settings kept,
single-variable change) — gated_uniform_a checkpoint not
continued unless the type diagnostic says otherwise. Best
opening-survival gated checkpoint remains gated_scratch_c
(opening dones 0); best overall remains `style_s2_i_anchorpos`;
terrain stays paused.

**uniform_a opening termination type (rerun):** dones 1307, all
`ee_body_pos`; first-death median step 12 (min 11, max 14 — every
env); `l_wrist_yaw` crossed first at median step 35 (12/16 envs),
all other ee never crossed. Left-wrist dip in the opening
transient under the combined-change policy — confirms the shock
diagnosis. Next block `gated_uniform_b` (+2000, resume
gated_scratch_c): **uniform-only** change from stage-1 settings
(joint std 2.0, global anchor w1/std1, lin-vel w1/std1, ori
w2/std1, ang-vel w1/std1.5, reset ±0.05); full evaluation
(opening + window) mandatory after it. gated_uniform_a checkpoint
abandoned.

**gated_uniform_b full eval (+2000 resume c, uniform-only):**
window joint **0.9123** / body 0.0642 / **dones 0** (vs c window
1.1091 / 22 dones); anchor 1.8079/7.2412 m, rot 0.6585/1.6756 rad,
lin-vel 0.9077/1.3071 m/s, ang-vel 0.8002/0.6852 rad/s, absmax
6.811. Opening joint 0.718 / body 0.047 / **dones 82, all
`ee_body_pos`** (first-death median step 12; `l_wrist_yaw`
crossed median step 24 in 5/16 envs; lag k=0 best) — the
left-wrist initial-transient dip persists under uniform training
even with stage-1 settings (c: 0 dones; uniform_a: 1307), though
vastly reduced. Training final block not pasted. Read: uniform
alone fixes window survival and improves window joint -0.197,
but opening wrist holding needs the polish lever. Next single
block `gated_uniform_c` (+2000 resume b): **joint std 2.0 -> 1.0
only** (uniform + stage-1 anchor settings kept; cf. d_std1 held
wrists at dones 0 on the old line); full evaluation mandatory
after it. Best overall remains `style_s2_i_anchorpos` (opening
0.446 / window 0.525, dones 0 both); terrain stays paused.

**gated_uniform_c full eval (+2000 resume b; joint std 1.0 only)
— frontier confirmed:** window joint **0.7359** / body 0.0538 /
dones 0 (vs b 0.9123/0: joint -0.176, survival kept); anchor
1.9485/4.6340 m, rot 1.4525/0.7791 rad, lin-vel 0.9492/0.9008 m/s,
ang-vel 0.8181/0.7764 rad/s, absmax 7.136. Opening joint 0.704 /
body 0.046 (reset-masked, ~b's 0.718) but **dones 1978, all
`ee_body_pos`** (first-death median step 11, range 10–12 — every
env; `l_wrist_yaw` median 48 and `r_wrist_yaw` median 124, both
16/16 envs; ankles never); lag k=0 now strictly best. Training
final block not pasted. Read: std1.0 polish trades window joint
for opening wrist survival (cf. uniform_a 1307 dones); the
opening initial-transient wrist dip (~0.22 s) is the blocker for
the std1.0 line, while std2.0 `gated_uniform_b` (82 dones) is the
safer base. Next single-variable block `gated_uniform_d`
(+2000 resume b): **episode length 30 s -> 15 s only** (uniform,
std2.0, stage-1 anchor settings, reset ±0.05) — more resets/start
diversity per hour = more spawn-transient practice; judged on
unchanged 30 s opening+window evals. gated_uniform_c checkpoint
abandoned as a base (kept as window-joint reference 0.736).
Best overall remains `style_s2_i_anchorpos`; terrain paused.

**gated_uniform_d full eval (+2000 resume b; episode length
30 s -> 15 s only) — hypothesis failed:** opening joint **0.839**
/ body 0.049 / **dones 1396, all `ee_body_pos`** (first-death
median step 11; `l_wrist_yaw` median 131, 16/16 envs;
`r_wrist_yaw` median 213, 4/16; lag k=0 best) — worse than b
(0.718 / 82 dones) on both joint and survival. Window joint
0.8183 / body 0.0569 / dones 0 (vs b 0.9123/0: modest gain, still
behind uniform_c 0.7359); anchor 1.7064/6.7080 m, rot
0.7433/1.3279 rad, lin-vel 0.8638/1.1352 m/s, ang-vel
0.7598/0.5097 rad/s, absmax 7.034. Training final block not
pasted. Read: 15 s episodes hurt opening-transient wrist holding
(more resets did not translate to spawn-transient competence at
frame 0); gated_uniform_d checkpoint abandoned. Frontier across
uniform variants from b: std2.0/30 s (b: opening 82 dones,
window 0.912) is the safest gated base; std1.0 (c) and ep15 (d)
both trade opening wrist survival for window joint. Next:
reference wrist-margin diagnostic (min l/r wrist z over opening
first 150 frames vs window) to decide between adaptive-focus vs
smoothing levers — no new training block until that lands.
Best overall remains `style_s2_i_anchorpos` (opening 0.446 /
window 0.525, dones 0 both); terrain stays paused.

**Reference wrist-margin diagnostic (user-run, decisive):**
opening (full s2 frames 0–150) l_wrist_yaw min **0.735** / mean
1.014 (z0 1.131, z12 1.098), r_wrist min 0.732 / mean 1.048;
window (walkwin frames 0–150) l_wrist min **0.669** / mean 0.722,
r_wrist min 0.693 / mean 0.717. Margins over the 0.25 m ee
threshold are ~0.42–0.49 m — **knife-edge ruled out**; the
step-11 wrist dips under uniform-trained policies are policy
action error (deterministic actions are spiky: absmax ~7,
mean|a| ~0.9, gated-line training action_rate_l2 -2.55 at
gated_scratch_b), not reference geometry. Next single block
`gated_uniform_e` (+2000 resume gated_uniform_b): **entropy
coef 0.005 -> 0.001 only** (uniform, std2.0, stage-1 anchor
settings, ep30, reset ±0.05) to smooth actions / decay action
std; judged on unchanged 30 s opening+window full evals
(targets: opening dones -> 0, first-death >> step 12, window
joint <= 0.912 kept). Best overall remains
`style_s2_i_anchorpos`; terrain stays paused.

**gated_uniform_e full eval (+2000 resume b; entropy 0.001
only) — smoothing hypothesis failed:** opening joint 0.721 /
body 0.042 but **dones 1867, all `ee_body_pos`** (first-death
median step 12, range 9–14, every env; `l_wrist_yaw` crossed
median step 40 in 16/16 envs, r_wrist never; absmax 6.864,
mean|a| 0.985 — deterministic actions got larger, not smoother;
lag k=0 best). Window joint 0.8274 / body 0.0581 / dones 0 (vs b
0.9123/0: modest gain kept); anchor 1.8082/6.5640 m, rot
0.8737/1.3885 rad, lin-vel 0.8940/1.3080 m/s, ang-vel
0.8003/0.5253 rad/s, absmax 6.636. Training final block not
pasted. Read across uniform variants (b: 82 dones, c: 1978,
d/ep15: 1396, e: 1867 — all first-death ~step 11–12): the
opening failure is **frame-0 standing-start forgetting** under
uniform sampling (frame-0 starts ~0.1% of episodes; the
zero-history, arms-high initial transient at ~1.1 m wrist height
is rehearsed every episode only in start mode, cf.
gated_scratch_c opening dones 0), not exploration jitter and not
reference geometry (margins ~0.45 m). Next block
`gated_startpolish_a` (+1500 resume e): **sampling uniform ->
start only** (entropy 0.001, std2.0, stage-1 anchor settings,
ep30, reset ±0.05 kept) to re-specialize the transient in a
short block; full evaluation after it (targets: opening dones
-> 0, window joint kept <0.95 with dones 0). Best overall
remains `style_s2_i_anchorpos`; terrain stays paused.

**Diagnosis (why the gated line feels stuck) — code-verified:**
(1) *Undertraining + recipe churn is the main cause.* Gated line
has ~11k cumulative iterations from scratch vs ~41k for the old
line (s1 prior + s2 blocks); each of the 5 uniform variants
changed one lever and paid a forgetting cost on the other
segment (b: opening 82 dones; c/std1: 1978; d/ep15: 1396;
e/ent: 1867 — all first-death ~step 11-12). The gated line IS
improving with iterations (opening 0.708->0.768->0.664 over
scratch a/b/c); it has never had a long frozen run. (2) *Clip is
harder but trackable:* subject2 is real translating walking
(0.77-0.84 m/s, p95 1.36, net 7.4 m, large arm swing) vs PMT's
gentler stock clip — but the dead-gate proprio line reached
opening 0.446 / window 0.525, dones 0 both, on this exact clip,
so it is a multiplier, not a wall. (3) *Diagnostics partially
misleading:* eval `body_pos err` is root-relative
(`body_pos_relative_w - robot_body_pos_w`), so body 0.05 m
coexists with anchor 1.8 m / marching-in-place — the PHASE gate
cannot detect translation failure; `joint_pos err` is L2 over
29 joints (0.7 L2 ~ 7.5 deg/joint RMS; gate 0.3 ~ 3.2 deg =
teacher-level), and the [joints] worst-8 / [seg] blocks exist
but were cut off by tail/grep in every recent eval — the
joint-level failure distribution on the gated line is still
unseen; deterministic eval (absmax ~7) vs stochastic training
also mismatches; opening eval measures the standing-start loop
segment, not walking. Config notes: joint std2.0 kernel is
near-flat at current errors (precision plateau; std1.0 worked
on old line, 0.290 opening, but sudden switch shocks the
gated transient); gated residual on flat scan is unmeasured
noise the core must fight (old line had gates dead). Decision:
**hold `gated_startpolish_a`** (churn from a degraded base);
next = full untruncated eval of gated_uniform_b (worst joints +
seg blocks), then ONE frozen long run from b (uniform, std2.0,
stage-1 anchors, ep30, ent stock, reset 0.05, +6000), judging
the window first and polishing the standing-start transient
afterward. Best overall remains `style_s2_i_anchorpos`;
terrain stays paused.

**Branch merge (owner request):** this branch (176 commits:
D2-D4 completion, joint-order permutation fix, mjlab trainer/
eval tooling, s1/s2 scratch lines, gated-residual line through
uniform_e + this diagnosis) is being PR'd into `main` and
merged; work resumes from the merged result with the
untruncated gated_uniform_b eval, then the frozen long run.
Best overall remains `style_s2_i_anchorpos` (opening 0.446 /
window 0.525, dones 0 both); terrain stays paused.

**Merge done + b window seg-diagnosis (new branch off
`18e4dcf`):** PR #17 merged to main (merge commit `18e4dcf`);
work resumed on a fresh branch from it. Untruncated window
eval of gated_uniform_b: joint mean 0.9125 / final 0.8427, body
(rel) 0.0646, anchor 1.7842/6.9080 m (gait-in-place confirmed),
rot 0.6506/1.5985, lin-vel 0.8995/1.2283, ang-vel
0.7890/0.6096, dones 0. [seg] joint-L2 blocks: 0-150: 0.7767
(best), 150-300: 0.9545, 300-450: 1.0415 (peak), then 0.80-0.98
plateau to 1350-1500: 0.8544 — **stable plateau, no divergence**
(cf. final < mean): a coarse-gait policy uniformly imprecise,
not a transient or blow-up failure. [joints] worst-8 list was
cut by a bad grep pattern (`rad)` vs `rad`); re-run with
corrected grep requested before freezing the long-run recipe.
Reading: undertraining + flat std2.0 precision kernel fits a
uniform plateau; worst-joint distribution decides whether arm
joints need targeted weight or general iterations suffice.
Best overall remains `style_s2_i_anchorpos`; terrain paused.

**b worst-joints rerun (corrected grep) + long-run decision:**
window joint 0.9150 (rerun variance ~noise); worst mean |dq|:
left_knee 0.252, right_knee 0.216, right_hip_pitch 0.190,
right_ankle_pitch 0.190, left_hip_pitch 0.185, left_hip_yaw
0.181, right_hip_roll 0.155, left_hip_roll 0.154 rad — **legs
dominate, arms absent from worst-8**; lag synchronous (k=+1
0.9136 vs k=0 0.9150, marginal); actions absmax 6.790 /
mean|a| 0.837 still spiky. Read: general gait-phase precision
plateau (knee swing amplitude), not arm targeting, not phase
lag. Decision — ONE frozen long run `gated_long_a` (+6000
resume gated_uniform_b): uniform, **joint std 1.0 set upfront**
(vs std2.0 freeze: uniform_c's +2000 already showed std1.0
window -0.176; at ~0.2 rad/joint the std2.0 kernel gradient is
~4x weaker, matching the plateau; old-line std1.0 also best
opening 0.290), stage-1 anchors, ep30, stock entropy, reset
±0.05, epochs 3. Standing-start transient deliberately deferred
to a short start-polish AFTER walking is learned (curriculum
order). Can stop/eval/resume at saved checkpoints (cumulative
index). Judge: window joint/rot/lin-vel + dones, training
curve; opening eval after polish only. Best overall remains
`style_s2_i_anchorpos`; terrain stays paused.

**Visual confirmation (owner-rendered video of
gated_uniform_b, window clip):** matches the numeric
diagnosis — stiff knees / short stride / treadmill-in-place,
arms comparatively fine. Legs-dominance confirmed visually and
numerically; `gated_long_a` launched from b per recipe above.
Best overall remains `style_s2_i_anchorpos`; terrain paused.

**gated_long_a full eval (+6000 resume b; frozen uniform/
std1.0/stage-1 anchors/ep30) — breakthrough:** opening joint
**0.598** / body 0.041 / **dones 2** (first-death step 13; lag
k=+1 marginal 0.5976; absmax 8.828) — standing-start transient
essentially fixed WITHOUT start-polish (vs b 82 dones, c 1978,
d 1396, e 1867). Window joint **0.6684** / body 0.0461 / dones
0, final-block joint 0.4560 (final < mean: still improving
within rollout); worst-8 now mixed (l_wrist_pitch 0.168,
r_knee 0.155, r_wrist_yaw 0.146, r_ankle_pitch 0.138, l_knee
0.136 — knees -40% from b, legs no longer dominate). Remaining
weakness: translation/rotation — anchor 2.1070/9.3402 m
(final worse than b 7.24), rot 1.0614/1.9772 rad (regressed
like uniform_c), lin-vel 0.9692/1.8421 m/s; pose precision
improved faster than path following; actions spikier (absmax
8.334 window). Training final block not pasted. Read: first
gated model surviving BOTH segments; freeze validated — the
fix was iterations + std1.0 delivered as one long recipe, not
lever churn. Decision: NO start-polish (transient already 2
dones; polish risks window regression). `gated_long_b`
(+4000 resume long_a, identical frozen recipe) next; judge
window joint <0.6, anchor/rot recovery, dones 0 both. Best
overall remains `style_s2_i_anchorpos` (0.446/0.525) — long_a
close behind with gates alive; terrain stays paused.

**gated_long_b full eval (+4000 resume long_a, identical
frozen recipe) — diminishing/negative returns:** window joint
0.6264 / body 0.0418 (final 0.3968/0.0209) / dones 0 — small
joint gain over long_a (0.6684) — but global following degraded
further: anchor 2.6936/11.4488 m (long_a 2.1070/9.3402), rot
1.5377/2.5664 rad (1.0614/1.9772), lin-vel 1.2053/2.0869 m/s
(0.9692/1.8421); worst-8 l_wrist_pitch 0.192 top, knees
0.144/0.124; absmax 9.607. Opening regressed: joint 0.854 /
body 0.064 / **dones 215, all `ee_body_pos`** (first-death
median step 101 — survives the standing start now, dies ~2 s
in; r_wrist crossed median 205, 15/16; phase/tail diag:
k=0 best; mean|a| 1.014). Training final block again not
pasted. Read: identical-recipe continuation trades path
following for local pose precision (translation-invariant
terms win as precision rises) and re-breaks opening survival;
long_b checkpoint abandoned, **gated_long_a restored as gated
base**. Next single-lever block `gated_follow_a` (+3000 resume
long_a): **global anchor term strengthened only**
(weight 1.0->2.0, std 1.0->0.5; uniform/std1.0/stage-1 other
anchors/ep30/reset ±0.05 kept) targeting anchor_pos/rot/
lin-vel recovery; judge global metrics recovering with joint
<=0.67 and dones ~0 both segments. Best overall remains
`style_s2_i_anchorpos`; terrain stays paused.

**PIVOT (owner decision, ~2 weeks without finishing flat):
`gated_follow_a` CANCELLED — do not run.** Root mistake: the
perceptive (gated) architecture was trained from scratch on the
hardest clip with terrain OFF; the proven flat tracker
(i_anchorpos 0.446/0.525) meanwhile cannot see terrain (gates
dead). Inverted approach — **graft**: start from i_anchorpos,
pre-set gate alphas small (0.1 raw via new
`graft_gate_alpha.py`; NOT m_alpha05's failed 0.5+full-LR
recipe), freeze the proprio core (`G1_PMT_FREEZE_CORE=1` in
trainer: only residual_policy/intent_modulator/*_gate*/critic
train; tokens overridable via G1_PMT_FREEZE_TRAINABLE; startup
prints every decision), train residual on generator terrain
(G1_PMT_VISION_TERRAIN=1) + s2 uniform. Baselines first
(i_anchorpos and gated_long_a on --terrain window eval).
Kill criteria for graft_a (+2000): flat opening/window must
stay ~i levels (<=0.50/<=0.58, dones 0) AND terrain eval must
improve over the i_anchorpos terrain baseline; else abandon
graft line and reassess. Sandbox recycled mid-turn; recovered
from pushed tip b519d6b, nothing lost. Best overall remains
`style_s2_i_anchorpos`; terrain stage restarts via graft.

**Re-pivot (owner diagnosis): joint/anchor reward balance is
the blocker; terrain shelved again.** Owner: terrain would
make it worse — G1 cannot walk properly because joint+anchor
terms prevent translation. Evidence agrees: pose terms
saturated (window body-rel final 0.021 m, joint 0.63) while
anchor final err 9.34-11.45 m, rot 1.06-1.54 rad, lin-vel
0.97-1.21 m/s — marching-in-place optimum. Mechanism: joint +
body-relative rewards are translation-invariant and dominant;
the only global terms are exp kernels exp(-err^2/std^2) that
die beyond ~2 m (at 2.1 m/std1.0: 0.012), so a fallen-behind
robot gets no catch-up gradient. Note i_anchorpos (old recipe)
follows path far better (anchor final 3.46 m) — translation is
learnable under right balance. Graft/terrain plan SHELVED
(freeze flag + graft script remain, unused). Fix implemented:
new pseudo-Huber global-anchor position penalty
(`motion_global_anchor_pos_huber`, -sqrt(1+err^2), constant
gradient at range; env G1_PMT_ANCHOR_POS_HUBER_WEIGHT, default
off). Next block `gated_huber_a` (+3000 resume gated_long_a,
FLAT terrain=0): huber w0.3 + linvel w1.0->2.5 only (uniform/
std1.0/global w1std1/ori w2std1/angvel w1std1.5/ep30/reset
±0.05 kept). Targets: anchor final <5 m, lin-vel err <0.6,
rot down, window joint <=0.75 dones 0, opening dones <50.
Kill: if anchor metrics don't move, hypothesis wrong — deeper
issue (cmd/obs/termination), stop reward iterations. Best
overall remains `style_s2_i_anchorpos`; terrain paused.

**Literature check (owner-prompted web search) — our recipe
deviates from the convergent motion-tracking recipe in 5 ways:**
BeyondMimic (arXiv 2508.08241), SuperMimic/RLinf, and "Driving
the Style" (arXiv 2611.20888) use near-identical tables: task-
space rewards ONLY (anchor/root pos w0.5-1.0 sigma0.3, anchor
ori sigma0.4, body pos sigma0.3, body ori sigma0.4, body
linvel sigma1.0, body angvel sigma3.14; errors MEAN over bodies
then exp kernel) — NO dominant joint-position term (ours:
w1.5 sum-over-joints, translation-invariant). Tight sigmas
(0.3-0.4) vs ours loose (1.0-2.0), viable because episodes are
10 s (ours 30 s) with RSI resets so anchor error stays in the
kernel's live zone. BeyondMimic ablation: adaptive (failure-
biased) sampling is decisive — without it 3/4 motions still
failed at 30k iters; with it easy motion halved 4k->2k (we ran
only start/uniform on gated line; old-line adaptive test was
dead-gate context). Standing-start handled by 60-step body-
weight ramp 0.7->1.0 (Driving Style) — our frame-0 transient
problem has a known targeted fix. Footstep-planning literature
names our exact failure (stand/march in place local optimum
under hard initial tasks; curriculum prescribed). BeyondMimic
tracks sprinting (translation!) with this recipe, PPO lr1e-3,
30k-iter cap — translation is solved by recipe, not clip
selection. Decision: huber_a (loose-sigma philosophy) superseded
if barely started; `gated_lit_a` (+3000 resume gated_long_a)
adopts literature package: ep10s, adaptive sampling, anchor
pos w1/sigma0.3, ori w1/sigma0.4, linvel w1/sigma1.0, angvel
w1/sigma3.14, body pos/ori sigma0.3/0.4 explicit, joint term
w1.5->0.3 (new G1_PMT_JOINT_WEIGHT lever; literature=0),
huber kept small w0.15 as far-field safety. New levers:
G1_PMT_JOINT_WEIGHT, G1_PMT_BODY_POS_STD/_ORI_STD (compile
OK). Targets: window anchor final <4 m, joint <=0.65, dones
0; opening dones <100. Best overall remains
`style_s2_i_anchorpos`; terrain paused.

**Workspace verification of literature claims (mjlab source
cloned + numeric check; sandbox has no GPU/torch/PMT/ckpts so
training itself cannot be pre-tested here — tests/test_pmt_policy
fails collection on missing deps, py_compile OK):** (1)
`sampling_mode` Literal[adaptive, uniform, start], default
adaptive — valid. (2) Stock mjlab rewards already ARE the
literature table: global root pos w0.5 sigma0.3, ori w0.5
sigma0.4, body pos w1.0 sigma0.3, body ori sigma0.4, body
linvel sigma1.0, body angvel sigma3.14; kernel form identical
(exp(-mean_sq_err/sigma^2) bodies; exp(-err^2/sigma^2) anchor)
— sigma semantics transfer directly; our trainer's stage-1
overrides (global sigma1.0/w1, ori sigma1.0/w2) were the
deviation, plus added joint term w1.5 (sum over 29 joints,
non-stock). Body-std env levers are no-ops vs stock (explicit). (3)
Stock episode_length_s=10.0 (ours 30). (4) Numeric incentive
audit at long_a window state (~0.13 rad/joint, anchor err
2.1 m): joint term pays 1.5*exp(-29*0.13^2)=0.92/step for
posing in place vs global-pos ours 0.012/step (~75:1);
sigma0.3 at 2.1 m = 5e-22 (dead — package relies on ep10 +
adaptive + RSI keeping err small, huber0.15 far-field).
Confidence honest: literature package is a strong prior (3
labs, sprinting tracked), NOT certainty — PMT obs/arch and
resume-shock from long_a equilibrium unverified. PROCESS FIX:
smoke-first — 100-iteration gated_lit_smoke (verify prints:
adaptive, ep10, body stds, huber; sane rewards; eval runs)
before any +3000 block; mid-run checkpoint eval ~+1500 with
kill criteria. Best overall remains `style_s2_i_anchorpos`;
terrain paused.

**D2 review (owner-prompted) — precedents for current gated
failures:** (1) *History first-token backfill* (teacher
integration): zero-padded fresh history vs IsaacLab CircularBuffer
backfill `[x0 x10]` → 9/10 zero tokens OOD → wild first action →
fall 0.35 s; fixed by replicating first obs. Current mjlab
train/eval share the env reset path, so semantics should match —
but cold-start CONTEXT remains a distinct regime. (2) *[seg]
block-0 cold-start starvation* (jointrw9 acceptance): first
time-block joint 0.765 vs 0.17-0.27 for later blocks; fixed by
eval-matched start-sampling + 30 s episodes → block0 0.209,
anchor final 0.123 m (campaign best), acceptance 0.221. Direct
precedent for gated frame-0 step-11 deaths under uniform
sampling (forgetting) and gated_scratch_c dones-0 under start.
(3) *Joint-vs-anchor balance:* joint-term w2.0 (4:1 vs anchor)
gave precision (final 0.2365) but anchor drift → 30 dones;
w1.0 stable, w1.5 (3:1, sigma0.5 joint vs stock anchor w0.5/
sigma0.3) accepted at 59k iters — anchor sigma was NEVER
loosened in D2; our stage-1 sigma1.0 loosening was the deviation
(effective in-place ratio now ~75:1, far past D2's broken 4:1).
(4) Anchor-lag signature already at D2 walk1_subject1: lag ~1 m
by 3 s → collapse — same drift→termination chain as gated.
(5) Run-1 death loop was undertraining (1k iters; 59k to
acceptance). Implication for gated_lit_a: direction matches D2
lessons (anchor sigma0.3 restored, joint weight down); tension
— D2 cold-start fix used 30 s episodes, lit uses ep10, so
adaptive failure-biased sampling must substitute for block-0
coverage (guardrail: [seg] block-0 in checkpoint evals; if it
dominates failure, add start-sampling share). Best overall
remains `style_s2_i_anchorpos`; terrain paused.

**gated_lit_smoke mechanics PASS (100 iters lit recipe resume
long_a; startup printout not pasted, but training completed +
evals clean):** window joint 0.6595 / body 0.0448 / dones 0
(long_a 0.6684/0.0461/0 — no recipe shock); [seg] block0 0.5219
best, peak 300-450: 0.8192, late blocks 0.56-0.57 (no starvation,
no blow-up); anchor 2.6065/11.7991 m, rot 1.4217/2.7277,
lin-vel 1.1739/2.1407 (still poor, expected at 100 iters);
absmax 8.748. Opening joint 0.6155 / body 0.044 / dones 2
(long_a 0.598/2 — survival held); absmax 8.962. Decision:
launch `gated_lit_a` +3000 resume smoke ckpt, identical lit
recipe; GO/NO-GO checkpoint eval at ~+1500 (save_interval 500;
pause, eval newest, resume or kill): targets anchor final
trending <6 m by +1500 and <4 m at +3000, window joint <=0.65
dones 0, opening dones <100, [seg] block-0 not dominant.
Best overall remains `style_s2_i_anchorpos`; terrain paused.

**[ghost] ghost-vs-real decomposition added to eval
(owner request: video shows real G1 matches ghost pose-by-
pose except walking).** `mjlab_eval_vision.py` now records
ref/robot anchor xy+vel and ankle (idx 3/6) pos+vel per step
and prints: path lengths + ratio, speed during ref motion +
velocity-direction cos, stance slip (robot ankle speed during
ref stance, D3 rule speed<0.25 & z<0.15), touchdown placement
error (median, at ref stance onsets), stride lengths (same-
foot touchdown spacing), double-support fractions. Synthetic
marching-in-place test passes (path ratio 0, stride
0.746->0.334 m). Discriminates: H1 short stride (stride/
touchdown err), H2 slip (slip high), H3 timing (double-
support), H4 heading (cos low, speed ratio ~1). To run on
gated_uniform_b vs gated_long_a (window) — owner judges b
best by video (metrics: b joint 0.912/rot0.66 vs long_a
0.668/rot1.06; ghost speed/path adjudicates). Sandbox
recycled; recovered from pushed tip 6de3b8f, nothing lost.
Best overall remains `style_s2_i_anchorpos`; terrain paused.

**gated_lit_a ABANDONED (owner decision):** killed at ~44 min
(~600/3000 iters) — live training metrics unchanged from
long_a/smoke. Not a full falsification of the literature
package (early, possible resume-shock masking), but flat
curves + opportunity cost justify the kill; ghost comparison
on the newest lit checkpoint will show whether tight-sigma/
adaptive/ep10 changed ANY trajectory signature vs long_a.
GPU freed for [ghost] root-cause analysis (b vs long_a vs
lit_a-partial, window). Next fix targets the MEASURED
mechanism (stride/slip/timing/heading), per ghost rows.
Best overall remains `style_s2_i_anchorpos` (0.446/0.525);
gated best remains gated_long_a (0.598/2 dones, 0.668/0);
terrain paused.

**Per-step ghost-vs-real dump implemented (owner clarified
request: step-by-step movement comparison, not aggregates):**
`mjlab_eval_vision.py --ghost-dump <path>` records env0 per
step (38 cols: anchor xyz+vel ref/robot, anchor err, yaws +
wrapped yaw err, L/R ankle xyz ref/robot, ankle speeds,
stance flags both, joint L2 env0, done) to CSV + prints
[ghost-stride] per-touchdown table (foot, t, ghost xy, robot
xy, placement err, ghost/robot stride lengths, slip during
following stance). Workspace-verified: py_compile, grep-count
audit (each block exactly once), synthetic gait math test;
audit caught that the prior ghost commit (1c2f3da) was missing
list declarations (sandbox edit-sync loss — would have
NameError'd on laptop), now fixed. Run on gated_uniform_b
window first. Best overall remains `style_s2_i_anchorpos`;
terrain paused.

**[ghost] gated_uniform_b window results — stride collapse
is the mechanism:** pathlen ref 29.91 m / robot 9.59 m
(ratio 0.321); speed during ref motion ref 0.993 / robot
0.322 m/s, vel-direction cos 0.264 (confounded: near-
stationary wandering + ghost turning path ~24 s); stance-slip
0.217 m/s (secondary); touchdown err median 1.567 m; **stride
ref 0.941 m / robot 0.270 m (29%)**; **double-support ref
0.028 / robot 0.401 (shuffle)**. Per-stride table (env0): first
strides ~0.7 m at t~1.3-1.8 s then collapse to 0.03-0.35 m
micro-steps; robot touchdown y oscillates ~-4.4+/-0.5 while
ghost covers -6.8..-1.7 then turns +x at ~24 s; placement err
grows 0.3->2.5 m by 3 s, oscillates 0.5-2.4, then diverges
>6 m after ghost turn. Read: NOT slip-dominated, NOT pure
heading — micro-step shuffle local optimum: small safe steps
maximize joint/body pose rewards while anchor/progression
terms pay ~nothing (75:1 incentive ratio). CSV saved laptop
~/g1_pmt/ghost_b.csv (1500 rows env0). Next: ghost on
gated_long_a to check if iterations improved stride signature
before choosing targeted fix (progression/footstep reward vs
more iterations). Best overall remains
`style_s2_i_anchorpos`; terrain paused.

**[ghost] gated_long_a vs b + CSV windowed analysis (owner
video + attached ghost_longa.csv) — root cause = TURN
FOLLOWING:** long_a vs b: stride 0.549 vs 0.270 m (2x, 58% of
ref 0.941), path ratio 0.628 vs 0.321, speed 0.628 vs 0.322
m/s, slip 0.114 vs 0.217, double-support 0.240 vs 0.401,
touchdown err ~same (1.53 vs 1.57, dominated by turn
divergence), cos 0.409 vs 0.264; rot err mean worse (0.965 vs
0.668) because robot now walks wrong-way instead of standing.
CSV 5 s windows: 0-5 s yaw err 0.114 rad, cos 0.925,
progression ratio 0.83 (straight walking essentially solved);
first sustained |yaw err|>0.5 rad at **t=4.86 s** = ghost's
first 180-degree reversal (window clip pacing pattern);
thereafter yaw err grows 0.66->1.64 rad, cos ->-0.257,
progression ->-0.19 (walking away), anchor err 5.87 m in
final window after ghost's ~24 s turn to +x that robot never
follows (late strides 0.9 m, slip ~0.05 — confident wrong-way
walking). Read: stride/slip mechanisms largely fixed by
iterations (long_a resume recipe); heading-through-turns
broken — loose ori kernel (w2 sigma1.0) + uniform sampling
(turns are brief clip fraction) never learned reversals.
Next block `gated_turn_a` (+3000 resume long_a): **anchor ori
sigma 1.0->0.4 (w2.0 kept) + adaptive sampling** (failure-
biased oversampling of turn segments), ep30 and all else
long_a recipe kept (uniform->adaptive is the sampling change;
joint w1.5/std1.0, global w1/std1.0, linvel w1/std1.0, angvel
w1/std1.5, reset ±0.05, huber off). Kill/continue at +1500
checkpoint via [ghost] window eval: continue if first
sustained yaw divergence >10 s (vs 4.86) or 5-10 s cos >0.85
(vs 0.703); else kill. Best gated remains gated_long_a;
best overall `style_s2_i_anchorpos`; terrain paused.

**gated_turn_a full eval (+3000 resume long_a; ori sigma0.4 +
adaptive) — heading hypothesis FAILED, killed as base:**
window joint 0.6589 / body 0.0456 / dones 0 (~long_a), stride
0.590 (up from 0.549), path ratio 0.666 (up), slip 0.129,
double-support 0.186 — but vel-direction **cos -0.010**
(long_a 0.409), rot err 1.5876/2.3602 (long_a 0.9654/1.9772),
anchor final 11.8551 m, lin-vel 1.1884, touchdown err 2.046.
Opening joint 0.609 / body 0.038 but **dones 62 all
ee_body_pos** (long_a 2; first-death median step 13 — adaptive
sampling starved frame-0 rehearsal, cf. D2 eval-matching).
Training final block not pasted; ghost CSV (ghost_turna.csv)
on laptop, not attached. Read: tight ori sigma0.4 kernel is
DEAD beyond ~1 rad — after a missed reversal there is zero
recovery gradient (worse than loose sigma1.0); adaptive
confounded (opening regression). gated_long_a restored as
gated base. Next block `gated_huberori_a` (+2500 resume
long_a): **orientation pseudo-Huber term only**
(-sqrt(1+err^2), constant pull even at pi error; new env
G1_PMT_ANCHOR_ORI_HUBER_WEIGHT=0.3; ori exp w2/sigma1.0 kept
for near-path precision; uniform sampling restored; all else
long_a recipe). Sandbox audit caught + restored sync-lost
trainer pieces (pos-huber func, JOINT_WEIGHT lever — both
verified present by grep + py_compile). Kill/continue at
~+1250 checkpoint via ghost CSV windows (divergence time /
5-10 s cos). Best overall `style_s2_i_anchorpos`; terrain
paused.

**gated_huberori_a full eval (+2500 resume long_a; ori-Huber
w0.3 only) — heading failed again, block killed as base:**
opening joint **0.5804** / body 0.040 / **dones 0** (best gated
opening; uniform restored frame-0 survival). Window joint
0.6433 / body 0.0438 / dones 0; stride 0.593, path ratio
0.672, slip 0.122, double-support 0.187 (all ~long_a or
slightly better) — but vel-direction **cos -0.189** (long_a
+0.409, turn_a -0.010), rot err 1.7571/2.3220, anchor final
12.2790 m, lin-vel 1.2794, touchdown err 2.028. Training
block + ghost CSV not pasted/attached. PATTERN (3 strikes):
every continuation from long_a degrades heading while
improving stride/pose — long_b identical recipe (rot
1.06->1.54), turn_a tight-sigma+adaptive (cos -0.010,
opening dones 62), huberori (cos -0.189). Continued PPO from
long_a optimizes pose terms at heading's expense; long_a is
a local sweet spot, not a base for more of the same.
DECISION: stop heading reward blocks on gated-from-scratch
line. gated_long_a remains gated best (opening 0.598/2,
window 0.668/0, straight-walk cos 0.925 first 5 s). Revive
GRAFT pivot (implemented, shelved): base = i_anchorpos
(best flat tracker 0.446/0.525, anchor final 3.46 m — heading
already good), alpha 0.1 via graft_gate_alpha.py, FREEZE_CORE
(preserves heading by construction), terrain=1 residual
training. Baselines first (i_anchorpos --terrain window).
Best overall remains `style_s2_i_anchorpos`; terrain resumes
via graft only.

**Owner decision: proceed with graft on i_anchorpos +
STANDING EVAL PROTOCOL (owner, this turn): after EACH
training run, evaluate BOTH numerically (full eval:
opening+window [+terrain/ghost as applicable]) AND virtually
(rendered ghost+real video review) before deciding the next
block.** Owner viewed i_anchorpos window video — confirms
metrics (tracks ghost path incl. reversals/turns, unlike
long_a). Graft sequence: (1) i_anchorpos --terrain window
baseline (kill-criteria bar); (2) graft_gate_alpha.py
--alpha 0.1 → grafted_a dir; (3) grafted_a +2000 resume,
FREEZE_CORE=1 (startup [freeze-core] print must show TRAIN =
residual_policy/intent_modulator/*_gate*/critic only),
VISION_TERRAIN=1, uniform/ep30/stage-1 anchors/reset ±0.05;
kill criteria: flat stays ~i (opening <=0.50, window <=0.58,
dones 0) AND terrain eval beats baseline; per protocol,
numerical + video eval after it (flat + terrain renders).
Best overall remains `style_s2_i_anchorpos`; gated_long_a
parked as gated-from-scratch best.

**i_anchorpos terrain baseline (window, --terrain low
<=8 cm): joint 0.5493 / body 0.0459 / dones 7; anchor
1.1666/3.0490 m, rot 0.4610/0.5605, lin-vel 0.5511/0.6593,
ang-vel 1.1160/1.1726 (flat: 0.525/0 dones, anchor
1.057/3.464).** Blind proprio core is ROBUST to <=8 cm
generator terrain (joint +0.024, anchor ~same; only dones
7 + ang-vel degrade) — little headroom for a residual on
this terrain. Graft prep DONE by owner: graft_gate_alpha.py
set 2 alphas (intent_gate, residual_gate) to 0.1 →
grafted_a/model_40985.pt. Trainer terrain knob added:
G1_PMT_TERRAIN_GRID_MAX env (default 0.08; shared train/eval
via make_low_terrain). Plan: re-baseline i at grid 0.15
(headroom check), then grafted_a +2000 freeze-core on
grid-0.15 terrain; kill criteria vs the 0.15 baseline +
flat-preservation. Best overall remains `style_s2_i_anchorpos`.

**i_anchorpos grid-0.15 terrain baseline (window,
GRID_MAX=0.15): joint 0.6412 / body 0.0794 / dones 357**
(mean episode ~67 steps — frequent falls); anchor
0.6753/1.6552 m + rot 0.4088/0.3530 are RESET-MASKED (357
resets re-place robot on reference; do not judge graft by
anchor on this terrain); lin-vel 0.5810/0.5665, ang-vel
1.6930/1.2184 (degraded vs 0.08 terrain: 1.1160). Headroom
CONFIRMED on survival/joint/body/ang-vel axes. Graft launch
criteria (grafted_a +2000, freeze-core, grid0.15): flat
preservation opening <=0.50 / window <=0.58 / dones ~0;
terrain@0.15 improvement = dones 357 -> <100, joint
0.6412 -> <0.60, body down; dual eval (numeric + flat/
terrain video) per protocol. Best overall remains
`style_s2_i_anchorpos`.

**grafted_a (+2000 freeze-core from i, alphas 0.1, grid-0.15
terrain) numeric evals (model_42984; flat-window + videos
PENDING):** flat opening joint 0.6433 / body 0.0358 /
dones 0; anchor 0.3416/0.6482 m, rot 0.3589, lin-vel
0.1499, ang-vel 0.3783; ghost path ratio 0.877, cos 0.616,
stride 0.170 vs ref 0.280 (slow-start segment), touchdown
median 0.322 m, slip 0.037. Flat-preservation criterion
(opening <=0.50) FAILED (i opening 0.446). Terrain@0.15
window: joint 0.7612 / body 0.0452 / dones **0** (baseline
357); anchor 1.2563/4.1238 (unmasked now — drifts off
reference), rot 0.5555, lin-vel 0.6175, ang-vel 0.9598 (vs
1.6930); ghost path ratio 0.689, cos 0.744, speed 0.690 vs
ref 0.993, stride 0.621 vs ref 0.941, touchdown median
1.051 m, slip 0.103, DS 0.118 vs ref 0.028. Provisional
verdict: residual learned survival-caution (never falls)
at the cost of tracking (terrain joint criterion <0.60
FAILED; worse than blind baseline 0.6412) and flat
corruption — consistent with the frozen never-trained
vision encoder (residual reads terrain only via fixed
random projections; no conditional flat-vs-grid behaviour
available). Owner pasted the opening block twice (both
ref pathlen 5.33 m); flat walkwin re-run + flat/terrain
videos pending before next-block decision. Best flat
remains `style_s2_i_anchorpos`; grafted_a holds best
terrain survival. Terrain@0.15 window re-run (same
seed/layout): joint 0.7630 / body 0.0454 / dones 0
confirmed; anchor 1.4588/5.4362, rot 0.7040/0.9274,
lin-vel 0.7091, ang-vel 0.9752 — anchor/rot vary run to
run, survival stable. **Flat window (plane, walkwin):
joint 0.7598 / body 0.0450 / dones 0; anchor 1.2200/4.3661,
rot 0.5666/0.7334, lin-vel 0.6288, ang-vel 0.9695; ghost
path ratio 0.691, cos 0.732, speed 0.692 vs ref 0.993,
stride 0.622 vs 0.941, touchdown median 0.965 m, slip
0.100.** Flat-window criterion (<=0.58) FAILED (i: 0.525);
flat metrics ≈ terrain metrics (0.7598 vs 0.7612) — the
residual's caution is UNCONDITIONAL (frozen random
`map_transformer` encoder → scan uninformative → proprio
caution on every surface). Final grafted_a scorecard:
terrain dones PASS (0 vs 357); flat opening/window +
terrain joint FAIL. Videos rendered
(`~/g1_pmt/grafted_a_window.mp4`,
`grafted_a_terrain.mp4`); owner viewing pending.
Encoder module name from model print: `map_transformer`
(unfreeze token for graft v2). Owner video verdict: flat
looks SAME as i_anchorpos (tracking camera — hides the
path/speed shortfall: ratio 0.691, speed 0.692 vs 0.993;
gait/turns qualitatively intact, precision degraded).
Terrain video INCONCLUSIVE (G1 at terrain-scene edge,
short clip) — terrain evidence rests on numerics/ghost.
Next: alpha-0.05 diagnostic copy evals (flat window +
terrain@0.15) to map survival/tracking tradeoff, then
graft v2 decision (fresh graft + `map_transformer`
unfrozen). Render tool gained `--center-env` (spawn at
scene-center patch via `scene.env_origins`) + `--no-reset`
(end clip at first termination) (`c31e047`). Owner verdict
on centered terrain video: **performance on low terrain
is good**. Alpha-0.05 diagnostic unparked. **Alpha
diagnostic executed** (copy of model_42984, both gates set
raw 0.05): flat window joint 0.6607 / body 0.0426 /
dones 0 (anchor 1.2763/4.4526, rot 0.4813, path ratio
0.735, stride 0.664) — partial recovery from 0.7598, still
FAIL vs <=0.58 (i: 0.525). Terrain@0.15: joint 0.6822
(reset-masked) / body 0.0607 / dones **158** (ee_body_pos
152, anchor_pos 64; first-death median step 31), ang-vel
1.2514 — survival mostly lost (trained-alpha: dones 0).
Verdict: alpha is a single survival↔precision knob with
no passing point; caution is load-bearing. Graft v2 =
FRESH graft from `grafted_a/model_40985.pt` (i + alpha
0.1) with `map_transformer` UNFROZEN
(G1_PMT_FREEZE_TRAINABLE += map_transformer), freeze-core
elsewhere, grid 0.15, +2000; same criteria (flat
opening <=0.50 / window <=0.58 / dones 0; terrain dones
<100, joint <0.60; dual eval). Note: final trained alpha
values unknown (drifted from 0.1 in v1), so the 0.05 step
may be >2x in tanh terms — conclusion unchanged.
**grafted_b (v2: fresh graft + map_transformer unfrozen,
+2000) evals — ALL criteria FAIL:** flat opening joint
0.5930 / body 0.0362 / dones 0 (anchor 0.7459/1.3429, rot
0.3645/0.8200, ghost ratio 1.021, cos 0.490, stride 0.227
vs 0.280); flat window 0.7009 / 0.0435 / dones 0 (anchor
1.8028/6.5353, rot 0.6802, ratio 0.670, cos 0.595, stride
0.601, touchdown 1.418); terrain@0.15 0.7086 / 0.0646 /
dones **380** (ee_body_pos 380, first-death median step
84; ang-vel 1.1059, slip 0.170) — terrain survival LOST
(≈ blind i 357; v1 grafted_a: dones 0). Flat modestly
better than v1 (0.6433/0.7598) but still fails <=0.50/
<=0.58. Videos rendered; owner viewing pending. grafted_a
(v1) remains best terrain policy (dones 0, owner-approved
videos). Next decision pending owner video + gate-alpha
readout of v1 vs v2 checkpoints (mechanism: did trained
alphas collapse in v2?). **Alpha readout done: NO gate
collapse.** Alphas are per-feature vectors (intent_gate
128-d, residual_gate 29-d); means ≈0.09 in both ckpts
(v1 resid range 0.053–0.120, v2 resid 0.057–0.115). v2
failure = residual-weight drift under the moving encoder
(leaned on scan features that did not transfer to the
eval terrain draw), not gate closure. **Graft v3**:
warm-start from v1 `model_42984` (proven dones-0 caution,
files untouched), unfreeze `map_transformer` only-change
(tokens as v2), +2000, grid 0.15; mid-run terrain eval at
~halfway checkpoint as kill check (abort line if encoder
drift again destroys caution). Owner grafted_b video verdict: heading got WORSE on
both flat and terrain (flat ghost cos 0.595 vs v1 0.732).
**grafted_c (v3) MID-RUN kill check** (model_44000,
+1016, terrain@0.15 walkwin): joint 0.8066 / body 0.0798 /
dones **119** (ee_body_pos 117, first-death median step
128); anchor 1.2308/1.7612, rot 0.4918, ang-vel 1.4703,
slip 0.251, stride 0.569, cos 0.720, path ratio 0.714.
Issued kill lines were >150 abort / <50 resume — 119 is
GREY, but all secondary metrics degraded vs v1 (joint
0.7612, body 0.0452, ang-vel 0.9598, slip 0.103, dones 0):
encoder drift eroding caution at halfway, slower than
v2. Decision pending owner: abort v3 (v1 final) vs resume
+1000 with encoder FROZEN at its 1000-iter state
(residual re-learns caution around trained features).
**grafted_c2 (v3 frozen-encoder finish, model_44999)
evals:** flat opening joint 0.5528 / body 0.0339 /
dones 0 (anchor 0.3556/0.6815, rot 0.3826, ghost ratio
0.826, cos 0.601, stride 0.163 vs 0.280); flat window
0.6940 / 0.0450 / dones 0 (anchor 1.7202/4.8151, rot
0.7931, ratio 0.713, cos 0.546, stride 0.639, touchdown
1.407); terrain@0.15 0.7475 / 0.0778 / dones **76**
(ee_body_pos 75, first-death median 100; ang-vel 1.3018,
slip 0.179, stride 0.613). Vs bars: terrain dones PASS
(<100), flat opening FAIL narrow (0.5528 > 0.50), flat
window + terrain joint FAIL. Trend: freezing encoder
stopped drift (terrain dones 119 mid-run -> 76 final);
flat best-of-grafts but still short of i (0.446/0.525).
Videos rendered (center-env verified); owner verdict
pending. v1 grafted_a unchanged (terrain dones 0).
**Owner decision: grafted_a is our best so far** —
graft line closed at v1 (v2/v3/c2 never beat dones-0 +
owner-approved flat/terrain videos); no c3 continuation.
`grafted_a/model_42984` = current terrain-capable
policy; `style_s2_i_anchorpos` remains best flat-only.
**Owner direction: keep tuning grafted_a on gradually
complex terrain** (curriculum by `G1_PMT_TERRAIN_GRID_MAX`
stages 0.15 -> 0.20 -> 0.25...; v1 recipe unchanged:
freeze-core, encoder frozen, residual/intent/gates/critic
train). Per stage: baseline eval of current best at the
new cap, +2000 train, dual eval (flat preservation +
terrain dones/joint at new cap + previous cap regression),
raise cap only when stage passes. Later stages may add
sub-terrain types (needs make_low_terrain extension).
**T1 baseline (grafted_a @ GRID_MAX=0.20, terrain
window): joint 0.8061 / body 0.0655 / dones 67**
(ee_body_pos 63, anchor_pos 7; first-death median step
137); anchor 1.1461/3.1209, rot 0.5234, ang-vel 1.3345,
slip 0.244, stride 0.603 vs ref 0.982, cos 0.705, path
ratio 0.668. Headroom confirmed (0.15: dones 0). T1 =
+2000 @0.20 resume model_42984, v1 tokens.
**grafted_t1 (+2000 @0.20, model_44983) evals —
PARTIAL:** flat opening 0.6489 / body 0.0346 / dones 0
(≈v1 0.6433, preserved); flat window 0.7339 / 0.0430 /
dones 0 (v1 0.7598; anchor 1.4492/5.6299, rot 0.5801,
cos 0.740); terrain@0.20 0.7663 / 0.0588 / dones **36**
(baseline 67; ee 34, first-death median 398 vs 137;
ang-vel 1.1289, slip 0.169); terrain@0.15 regression
0.7565 / 0.0485 / dones **14** (v1: 0 — mild forgetting;
ee 10, anchor_pos 6). Centered terrain render env0 fell
at step 33 (single-draw unrepresentative vs eval median
398) — re-render advised. Verdict: dones halved @0.20
but not near-0; cap raise to 0.25 premature. Owner video
pending. Proposed T1b: +2000 more @0.20 resume
model_44983. **Owner verdict: grafted_t1 virtual
(video) performance is BAD — numeric improvement
misleading; T1 line NOT accepted, T1b NOT launched.**
Next: test grafted_a videos @0.15 then @0.20 (centered
renders) before further tuning decisions. Owner then
spotted G1 NOT at scene center in the centered clip:
`--center-env` picked the patch nearest the centroid,
which on the 3x2 grid (patch centers x{-16,0,16},
y{-8,+8}) ties and lands at (0,-8) — 8 m off-center —
and placement was never verified. Renderer fixed:
spawn = exact centroid xy (z from nearest patch),
write via terrain-entity env_origins tensor, post-reset
robot-root VERIFIED print + fail-loud exit on >0.25 m
mismatch. Re-render grafted_a @0.15/@0.20 after pull.
**Verification caught layer 2 immediately:** with origin
at (0,0) the robot root measured (-7.28,-3.59) — the
tracking command spawns the robot at motion-start
body_pos + env_origin (play sampling=start, pose ranges
empty, deterministic), and walkwin starts ~8 m from its
own clip origin. `--center-env` v2 now measures the
spawned root, shifts env_origin by the measured offset,
re-resets, and verifies root ≈ scene center fail-loud.
**v2 verified on laptop (grafted_a renders):** both caps
printed measured-offset correction [7.2822,3.5919] and
VERIFIED root [0.0,0.0,z]. @0.15: full 1600-step render
completed (800 f / 32 s, NO termination).
@0.20: terminated at step 110 (55 f / 2.2 s) — early fall
in this single-env draw (terrain layout re-randomized per
run; consistent with baseline median first-death step 137
@0.20). Owner video verdicts pending: centering, gait
@0.15, survival @0.20. **OWNER VERDICT: current
performance NOT approved — the model must excel at
complex terrains. X-terrain program adopted** (grafted_x
line resumes grafted_a, best-so-far). Diagnosis of why
v1@0.15 + t1@0.20 cannot get there: (1) perception frozen
— in the grafted_a lineage map_cnn last trained at ≤0.08 m
cap (i_anchorpos) and was frozen through every graft;
(2) layout overfit — only 6 patches (3x2x16 m) per run;
(3) fixed-cap training forgets lower bands (t1: @0.15
dones 0->14); (4) evidence noise — fresh random layout
per eval/run made t1 numerics misleading. Trainer fixes
(defaults unchanged): make_low_terrain levers GRID_MIN,
FLAT/GRID/GRIDHI proportions+bands, PATCH_SIZE/ROWS/COLS,
SEED for paired fixed-layout evals, [terrain] spec printed
every run; G1_PMT_MAPCNN_STEP_SCALE snapshot->step->
interpolate displacement scaling for actor map_cnn
(Adam-safe: grad scaling is Adam-invariant and param-
group LR splits are overwritten by rsl_rl 5.5.2's adaptive
schedule — both verified in pinned source). Stages
(advance only on paired-seed dual eval + owner video):
S1 bands ≤0.22 — flat .25 / low (0,.15) .35 / hi
(.15,.22) .40, train-only 6x6x8 m patches (36 layouts),
tokens v1+map_cnn, step-scale 0.1, +2000 from grafted_a
(grafted_x1). Gates: paired-seed @0.22 dones ≤5 and
joint < paired grafted_a baseline; @0.15 dones ≤5; flat
opening ≤0.67 / window ≤0.76; terrain stride ratio ≥0.70;
video gait approved. S2 hi band →0.28, S3 →0.35, same
gates. Frequent checkpoints (save_interval 50): eval
mid+final, pick VIDEO-best, not final-by-default.
**Elevation-map audit (owner question 2027-01-01):** the
model DOES receive a heightmap — torso-yaw-aligned raycast
scan 1.6x1.0 m @0.1 (17x11=187 rays, vision 374 =
rel-heights+validity, heights relative torso frame_z,
memoryless per-step). No persistent/larger elevation map
was ever inserted because (a) D4b founding constraint =
exact PMT feed contract: the lineage descends from PMT's
pretrained ViTAC (~/PMT) consuming exactly (…,374) reshaped
2x17x11 — strict-load parity was the D4 gate; (b) mjlab
has no persistent-map sensor (custom stateful term needed).
Owner hypothesis assessed LARGELY RIGHT for complex
terrain: window sees only ±0.8 m (≈0.7 s, 2 grid cells
ahead at walk speed) and ee-trip dones dominate @0.20
(63/67 baseline, 34/36 t1) — the policy trips on cells it
barely sees. Fixes wired: G1_PMT_SCAN_OFFSET_X shifts the
window forward (contract-safe, ray count unchanged;
S1 carries +0.5 -> sees 1.3 m ahead); G1_PMT_SCAN_SIZE_X/Y
+ RES enlarge the window (3.2x2.0 -> vision 1386) —
BLOCKED on PMT ViTAC reshape tolerating N≠187 (~/PMT grep
pending); pmt_vision assert now dynamic. Persistent
accumulated map = later stage if window enlargement
insufficient. NOTE scan-offset policies must be evaluated
with the SAME offset (train/eval contract per policy).
**CORRECTION (owner): the required elevation map is the
Layer-0 output** — roadmap Layer 0: "local elevation/
occupancy map centered on the robot"; D4: "produce a
torso-centered elevation grid from our LiDAR/GLIM stack";
Ch.3: GLIM = "the future source". It was never inserted:
D4b substituted PMT's instantaneous raycast scan for
checkpoint parity, and the GLIM-sourced persistent grid
was deferred with no deliverable — g1_sim's pmt_policy
still raycasts sim terrain directly; GLIM never feeds
the policy. Now inserted in the mjlab path:
G1_PMT_VISION_SOURCE=elevmap (default scan unchanged) —
wide accumulator scan (4 m @0.2) integrated into a
torso-yaw grid (4 m @0.1, 41x41), ego-warped per step,
reset-cleared, policy window sampled from accumulated
heights (same 374 semantics). Smoke-first (100 iters)
before S1 switches source. Deployment GLIM->grid wiring
in g1_sim remains the open D4 item. **PMT STAGED PIPELINE
ADOPTED (owner-supplied canonical description):** our graft
line skipped stages 1-3 for new terrain heights and PPO'd
directly against the RAW reference — whose footholds are
terrain-invalid, so tracking rewards fight the deviations
terrain requires (t1 bad-video mechanism). Stage status:
(1) TCRS-lite implemented (tcrs_adapt_clip.py: seeded-layout
heightfield, stance-weighted root lift, ankle clearance
profiles, leg IK + root-lowering, full FK rewrite;
synthetic-biped verified: clearance p5 -0.187->+0.006 m,
IK mean 1.3 mm, FK-consistent output). Needs
G1_PMT_FORCE_ORIGIN (trainer+eval wired) with identical
seed/spec vars at generation and training. (2) Blind
teacher = alpha=0 grafted_a (graft_gate_alpha), existing
trainer vs TCRS clip, core trains. (3) Distill = new mjlab
BC tool next (D2 tools are g1_sim flat-only): teacher drives
seeded terrain; student (elevmap) BCs on teacher actions.
(4) PPO FT = graft recipe from distilled ckpt on raw clip.
Direct-PPO S1 demoted to stage-4-after-distill; elev_smoke
retained as elevmap input-path validation.

### 2026-12-09 note (visual training + GLIM/RViz path)

Owner request: see training visually together with the GLIM map (RViz).
Implemented the PMT-playback wiring for the g1_sim GLIM stack
(`src/g1_sim/launch/glim_slam.launch.py`, `docker/run-pmt-glim-viz.sh`):
the launch now takes a `locomotion` argument (default `true`; `false`
when the env-driven PMT tracker is on, since locomotion and PMT are
mutually exclusive in `simulation.py`), and the new Mars runner mounts
a trained-checkpoint ONNX + BFS-order clip as `G1_PMT_POLICY` /
`G1_PMT_CLIP` with `locomotion:=false`. Two gotchas encoded: our
mjlab clips are in model order while the g1_sim adapter expects PMT
BFS order (shape-check only, would silently scramble) —
`convert_clip_to_bfs.py` reorders by name with fail-loud checks,
constants extracted verbatim from `pmt_policy.py`; and the trainer
has no live viewer, so progress visuals during mjlab blocks come from
`watch_training_render.py` (CPU-only renders of each new checkpoint,
GPU-safe default). Caveats unchanged: GLIM/RViz shows the g1_sim Mars
world (not the mjlab training terrain), and the policy vision there
still raycasts the sim terrain — feeding it the GLIM map remains the
open Layer-0 deployment item (D4).

### 2026-12-09 note (PMT stage 1, real-clip attempt 1: IK fail -> solver rebuild)

Real-clip TCRS run (seed 20270101 spec, 1600 frames): clearance fixed
(before p5 -0.0017/+0.0063 -> after +0.0394/+0.0350; root raise
0..0.0935; terrain top 0.213) but IK residuals failed the gate:
mean 53.8 mm, max 1104 mm (synthetic biped was 1.3 mm). Causes in the
v1 solver: fixed 10 iterations, single warm-start seed (bad-branch
lock-in across frames), root adjustment that could only move DOWN.
Rebuilt (`1644390`+ follows): dual seeds per leg (prev-frame + raw
clip pose, best wins), bidirectional bounded root-z reconstruction
([-0.18, +0.30] rel. raw pelvis) with re-solve, adaptive iterations
(default 40, early-stop), median-3 root-z smoothing + final re-solve,
distribution diagnostics (p50/p95, frac>20mm, bad-frame count).
Verified locally on the real G1 model (vendored mjlab xml, synthetic
gait clip): flat identity mean 0.018 mm; step terrain (+0.15 / pit
-0.12) mean 0.116 mm, p95 0.096 mm, max 13.5 mm, 0 bad frames,
clearance p5 -0.068 -> +0.059. Synthetic biped regression also passes
(mean 0.62 mm, max 13.3 mm). Stage 1 gate for the rerun: mean <5 mm,
p95 <20 mm, frac>20mm <2%, clearance-after p5 ≳0. (Also fixed en
route: `ELEV_SCAN_NAME` used-before-defined NameError at import,
`1644390`.)

### 2026-12-09 note (PMT stage 1 PASS; stage 2 blind teacher issued)

Stage 1 attempt 2 (rebuilt solver `b860dea`): ALL gates pass by wide
margins — ik mean 0.0632 mm / p50 0.0258 / p95 0.0863 / max 4.55 mm /
frac>20mm 0.0 / bad frames 0; clearance-after p5 +0.0394/+0.0347;
root raise -0.0015..0.0935. Output `~/g1_pmt/walkwin_tcrs_s1.npz`
(1600 frames) is the terrain-valid reference for the seed-20270101
layout. STAGE 1 DONE.

Stage 2 (blind teacher): seed = grafted_a model_42984 with gate
alphas set 0.0 (`teacher_seed/`); PPO +3000 resume on the TCRS clip,
identical terrain env vars, `G1_PMT_FORCE_ORIGIN=0,0,0`. New
`G1_PMT_FREEZE_EXCLUDE` knob force-freezes `_gate.,map_cnn,
map_transformer,residual_policy,intent_modulator` (actor+critic) so
alpha=0 cannot drift open under PPO (gradient at alpha=0 is
upstream x branch output, nonzero) — teacher stays truly blind while
core+critic train. Mirror-verified (stub-module exec of the real
function). Startup checks: [terrain] line, [freeze-exclude] list
contains gate alphas, [force-origin] line. After training: numeric
eval AND video eval (same terrain vars + TCRS clip + force-origin)
before any stage-3 work.

### 2026-12-09 note (stage 2 attempt 1 crash: GridPatternCfg.offset)

Stage-2 training crashed at startup on the laptop:
`GridPatternCfg.__init__() got an unexpected keyword argument
'offset'` — the scan-lever code (scan audit) passed `offset=` which
exists in newer mjlab but not the laptop's pinned version. Never
caught earlier because no run had launched since the scan levers
landed (compile-only checks). Fix: pattern built centered (no
offset kwarg); `G1_PMT_SCAN_OFFSET_X` now applied in `pmt_vision`
by shifting the (ny, nx) y-major grid along x (miss semantics for
shifted-in cells, snapped to whole cells, default 0 = identical
behavior). Elevmap sensor/window unaffected (offset already handled
in its sampling coords). Numpy mirror of the slicing verified
(k=+5/-3/0/+99-cap). Seed step (2A) unaffected; rerun 2B only.

### 2026-12-09 note (stage 2 teacher training launched, startup verified)

After cwd fixes (launch from `~/PMT`, full trainer path — mjlab
`log_root` is cwd-relative `logs/rsl_rl`), training started clean:
`[freeze-exclude]` froze 34 params incl. `actor.inner.intent_gate.
alpha` + `actor.inner.residual_gate.alpha` (both exactly 0 — teacher
provably blind), full `map_transformer`/`map_cnn`/`residual_policy`/
`intent_modulator` pathway; `[force-origin] all env origins ->
[0.0, 0.0, 0.0]`. `[terrain]` banner pending user scrollback confirm
(seed 20270101 spec). Run: resume `teacher_seed/model_42984`, +3000
iters -> ~model_45984, run-name `teacher_s1` under
`~/PMT/logs/rsl_rl/d4b_vision/`. On completion: numeric eval AND
video eval on TCRS clip (same terrain vars + force-origin) before
stage 3.

### 2026-12-09 note (stage 2 attempt 1 stopped: nefc overflow)

teacher_s1 launched correctly (startup verified) and ran at
5.99 s/iter (ETA ~4 h 44 m), but printed repeated mujoco_warp
`nefc overflow - please increase njmax to ~270` warnings: stock
tracking `sim.njmax=250` is exceeded by feet-on-box-edge contacts
on the 6x8 grid terrain, so constraints get dropped — the teacher
would learn footholds from corrupted contact physics. Stopped
~12 min in (cheap) rather than after ~5 h. Fix:
`apply_sim_contact_budget` sets `env.sim.njmax=1024`
(`G1_PMT_NJMAX` override), guarded if the field is absent; wired in
trainer + eval + render, prints `[sim] njmax 250 -> 1024` at
startup. Rerun 2B unchanged after pull.

### 2026-12-09 note (stage 2 training done; force-origin readback hardening)

teacher_s1 training completed (~3000 iters from model_42984). Before
eval, force-origin was hardened in trainer/eval/render
(`apply_force_origin`): the old trainer/eval hook wrote
`scene.env_origins[:]` with no readback, and the renderer's
center-env code documents that on some mjlab versions that write
silently no-ops (copy-view) — so teacher alignment was unproven.
New hook writes via the terrain entity AND scene, then
readback-verifies all envs and fails loud. Renderer gains the hook
(was missing; mutually exclusive with --center-env). Decision rule:
if eval (now guaranteed-aligned) performs well, the teacher trained
aligned and stage 2 passes on video judgment; if eval is poor,
teacher training may have been misaligned and stage 2 reruns with
the hardened trainer before stage 3.

### 2026-12-09 note (stage 2 teacher eval FAIL — diagnosis open)

teacher_s1 final ckpt `2027-01-01_23-44-41_teacher_s1/model_45983.pt`,
numeric eval on TCRS clip + seeded terrain + force-origin (hardened,
readback-verified — eval completed so alignment held in eval):
joint err mean 0.9441 rad (final 0.546), body_pos 0.0675 m,
anchor_pos mean 2.08 m / anchor_rot 1.095 rad, ghost pathlen ratio
0.210 (robot 7.53 m vs ref 35.81 m; speed 0.225 vs 0.977 m/s),
stride 0.146 vs 0.987 m, double-support 0.638 vs 0.020, dones 7/16
(ee_body_pos 7, anchor_pos 1; first-death median step 1281),
seg joint L2 grows 0.67 -> 1.25 across blocks. Verdict printed by
eval: DOES NOT TRACK. The blind teacher learned survival shuffling,
not the adapted gait. Teacher video skipped (numeric decisive).
Prime suspect: training-time force-origin silently no-oped (old
unverified scene.env_origins write) -> per-env translated terrain
under an identical reference -> blind tracking impossible -> caution
collapse (matches stride/path/drift signature). Alternative suspect:
TCRS clip joint-trajectory jitter from the rebuilt IK (dual-seed
switching). Discriminators issued (minutes each): (1) eval known-good
grafted_a on the same TCRS setup — tracks well => clip+eval fine,
teacher training was broken -> retrain stage 2 hardened; shuffles
too => clip suspect; (2) clip smoothness stats (per-frame joint
delta p50/p95/p99/max + joint_vel p99, TCRS vs raw).

### 2026-12-09 note (stage 2 discriminators: clip mostly exonerated; 300-iter hardened probe next)

(1) Clip smoothness: TCRS vs raw joint-step p50/p95/p99 = 
0.0105/0.0562/0.1047 vs 0.0145/0.0635/0.1111 rad (TCRS slightly
smoother), joint_vel p99 5.21 vs 5.41 — BUT max single-frame step
2.58 rad vs raw 0.30: rare IK branch-flip frames (dual-seed pick by
residual alone). Fixed: final pass now scores candidates with a
continuity penalty (resid + 0.25*max(0, jump-0.30 rad)) and diag
gains joint_step_max_rad / joint_step_frames_gt035. Mirror-tested
(flip candidate loses despite 20x lower resid); laptop regen of
walkwin_tcrs_s1_v2.npz is the verification (expect max step ~0.3,
zero >0.35 frames, IK resid still sub-mm).
(2) grafted_a on the identical TCRS setup (force-origin readback
verified in its banner): joint 0.8811 but WALKING — pathlen ratio
0.636, stride 0.629 m, double-support 0.077, anchor_rot 0.305 rad,
segment errors flat 0.86-0.89 — while dying early (186 ee dones,
first-death median step 117) on terrain above its <=0.15 m training
band (0.22 m layout; wrist sag crosses eval ee set). So clip+eval
alignment are fine; the teacher's shuffle-collapse (ratio 0.21,
DS 0.638, drift-growing segments) is specific to its training.
Remaining hypotheses: (a) training-time force-origin silently
no-oped (per-env translated terrain -> impossible blind task ->
caution); (b) full-core PPO gait collapse (anchor kernel std 0.3
dead beyond ~1 m lag + ankles-only training ee termination make
shuffling a stable optimum; grafted_a was protected by its frozen
core). Discriminator: 300-iter probe retrain from teacher_seed on
the v2 clip with the hardened (readback-verified) trainer, same
recipe otherwise (~30 min) + numeric eval. Probe walks (ratio
>=~0.5, flat segments) => (a): full 3000-iter retrain hardened.
Probe shuffles => (b): retrain with wider anchor kernel
(G1_PMT_GLOBAL_ANCHOR_STD) and/or anchor XY-drift termination
(G1_PMT_ANCHOR_XY_THRESH), both existing trainer levers.

### 2026-12-09 note (D4: GLIM-sourced elevation grid wired into g1_sim policy; staged pipeline parked)

Owner parked the staged-PMT setup (teacher probe unlaunched; TCRS
v2 clip + hardened trainer remain ready) and directed D4. Landed
the open D4 item — deployment GLIM->grid wiring:

- `src/g1_sim/g1_sim/glim_elevation.py` (new, pure numpy):
  `vision_from_points` builds the exact 374 scan-semantics feed
  (y-major 17x11, rel=clip(torso_z-ground_z,+-3), miss fill
  clip(torso_z-30)/mask 0) from GLIM points, ground = 20th
  percentile of in-cell z (wall-robust); `PlanarAlignment`
  (yaw+translation sim-world<->GLIM frame from one paired pose);
  `decode_pointcloud2_xyz` (duck-typed, fail-soft); `GlimVisionCache`
  (FIFO accumulation of aligned scans, alignment set once).
- `pmt_policy.py`: `G1_PMT_VISION_SOURCE=scan|blind|glim`
  (legacy G1_PMT_VISION_BLIND forces blind). glim mode calls a
  duck-typed provider(torso_pos_sim, torso_yaw_sim); None (no GLIM
  data/alignment yet) -> blind scan + counted fallback frames
  (`_glim_fallback_frames`, one-time notice). Default scan path
  unchanged (helper refactor only).
- `node.py`: when source=glim and a PMT policy is active, subscribes
  /glim_ros/aligned_points + /glim_ros/odom|/glim_ros/pose (keyed by
  aligned cloud frame_id) + GT imu_pose; alignment set from first
  pair with <=50 ms stamp skew (same physical imu frame both sides);
  provider closure assigned to sim.pmt.
- `docker/run-pmt-glim-viz.sh`: --glim-vision / --blind flags
  (blind wins), env forwarded, glim_elevation.py mounted into image
  alongside the other repo modules.
- Tests: tests/test_glim_elevation.py 10/10 (flat/step/unknown/
  wall-robust/yaw-equivalence/alignment/decode/cache); existing
  test_pmt_policy + test_pmt_teacher 41/41 green; glim_adapter +
  gt_display_anchor green.

Laptop verification (next): export grafted_a ONNX + BFS clip (viz
runbook), run `run-pmt-glim-viz.sh --glim-vision`, confirm
"GLIM vision alignment set" log + walking on Mars fixture terrain
fed by the accumulating aligned-points grid; comparison run with
--blind. Known v1 limits: planar alignment (roll/pitch ignored),
aligned_points accumulation instead of the throttled global
/glim_ros/map, Mars fixture as the terrain scene (stepping-stone
scene is a follow-up), blind fallback until first aligned pair.

### 2026-12-09 note (D4 laptop run: exporter rsl_rl unwrap fix)

First D4 laptop attempt: BFS clip conversion OK; ONNX export failed
strict load — exporter unwrapped only upstream PMT formats
(model_state_dict/state_dict) but grafted_a is an rsl_rl mjlab ckpt
(actor_state_dict/iter/...), so the whole ckpt dict was fed as the
state dict. Fix: recognize actor_state_dict (PmtVisionActor.
state_dict() delegates to inner, keys unprefixed). Also corrected
runbook flag: exporter CLI is --checkpoint/--out (not --ckpt).
Docker runner's missing-file guard worked as designed meanwhile.

### 2026-12-09 note (D4 laptop run 1: RobotVisuals geom-group crash)

First --glim-vision docker run: export + BFS clip OK, D4 wiring
activated (`D4 GLIM vision enabled` log), then g1_sim died in
RobotVisuals init: `No visual mesh geoms in G1 model`.
robot_visual.py selects mesh geoms at geom_group==2 (Menagerie
visuals); PmtTrackingPolicy's vision init overwrote ALL geom groups
(robot->0, else->1), clobbering them. Fix: preserve groups >=2
(visual/render-only; raycast mask admits only group 1 so exclusion
semantics unchanged), reassign only collision geoms (robot->0,
terrain/scenery->1). Regression test added (source contract);
test_pmt_policy+teacher green. Rerun unchanged after pull.

### 2026-12-09 note (D4 laptop runs 2-3: instant collapse in BOTH vision modes = spawn overwrite)

GLIM-vision and scan-control docker runs both collapsed instantly
(scan log otherwise clean) -> D4 grid exonerated. Root cause:
G1Simulation spawns via stand keyframe + Mars pad-top raise
(`_mars_pad_top`), THEN PmtTrackingPolicy._apply_clip_pose(0)
overwrote the root with the clip's absolute frame-0 pelvis pose
(flat-ground heights) - discarding the raise/terrain alignment, so
the robot spawned buried/floating in Mars terrain at t=0.
Fix: rigid spawn anchoring - capture spawn root pos/yaw at policy
construction (post-keyframe, post-raise), apply every clip root
pose as spawn + R_yaw(clip0->spawn)@(clip_pos-clip0) with quat
R_yaw@clip_R and world velocities rotated by the same yaw.
Frame 0 lands exactly on the sim spawn. Unit-tested
(test_anchor_root_pose_preserves_spawn); PMT suites green.
Rerun --glim-vision after pull; expect stand-then-walk, alignment
log line, then the blind comparison.

### 2026-12-09 note (D4 laptop rerun after 3597167: STILL instant collapse -- qpos-only anchor insufficient; observation anchoring completed)

Owner: "nothing fixed" -- the 3597167 rerun still fell instantly.
Errata on the previous note: install_mars_scene RETURNS None, so
there never was a _mars_pad_top raise to preserve; the qpos anchor
was near-cosmetic. The missing half: every REF_ANCHOR pos/quat fed
to the policy (build_obs in teacher/vision/flat update paths,
_future_ref, tracking_errors) still used ABSOLUTE clip coordinates
while the robot sits at the sim spawn. build_obs's ref_a_pos is
robot-relative, so spawn-vs-clip-origin offset reads as phantom
tracking error -> saturated first action -> instant fall, both
vision sources. Fix: _anchored_ref() applies the same rigid spawn
transform T to all reference anchors; root dz now from FEET
clearance (FK-measured stance-foot bottom, spawn vs clip frame 0)
instead of pelvis-height matching; teacher/vision initial ctrl =
q_ref(0) not stand default; ctor prints `[pmt] spawn anchor:`
(spawn_root, clip_root0, yaw_off, dz, foot mins) so the laptop log
shows the actual offset sizes. Teacher windows (cmd/delta/sonic)
are rigid-transform invariant and unchanged. Tests: feet-dz,
anchored-ref zero phantom error (vs >1 m unanchored), source
contract over all ref sites; PMT suites 56 passed. Sandbox cannot
run the laptop docker stack (no model/clip/ONNX here) -- laptop
rerun is the verification; paste the spawn-anchor line either way.

### 2026-12-09 note (D4 full diagnosis, sandbox half: Mars plant falls even for stock passive stand; policy plumbing exact)

Owner rerun after f054ef7: still instant collapse. Sandbox
reproduction with Menagerie G1 + repo Mars heightfield (mujoco
4.2.0), passive keyframe-ctrl holds (no policy):
- flat + stock gains: stands 5 s. flat + PMT port gains: falls
  ~2.0 s (known D2 E2/E3 soft-PD sag; policy must balance actively).
- Mars hfield + stock: falls ~1.4 s BACKWARD (pitch-back grows
  steadily; only ONE foot in contact after 0.2 s, 3-4 contacts vs 8
  flat) -- invariant to spawn dz (9 cm drop vs feet planted), dt
  (1/2/5 ms identical), and flattest 1 m patch. Stand COM x=+0.003
  vs heel spheres x=-0.05: ~5 cm backward margin, so asymmetric
  toe/heel contact tips it back. mars-g1-glim-current-image.md
  already recorded locomotion "stationary falls" on this scene.
- Eliminated: hfield orientation (collision rest heights match
  row=y analytic + mesh raycast to ~1 cm at origin; origin patch
  gentle 3-6%); scan geometry (mj_ray cannot hit hfields, but hits
  the visual mesh accurately, 1 ms/scan; mesh-as-collision invalid
  -- convex hull, falls through); dt/integrator; qpos anchoring and
  obs anchoring (stub-ONNX + synthetic stand clip on real model:
  _anchored_ref(0) == FK torso to 3e-8 m, vision update executes,
  tracking ~0; PMT ctor forces dt=0.005/implicitfast/10 iters,
  period_steps=4).
- Remaining split (laptop-only): real policy on FLAT vs Mars.
  New headless diag: tools/whole_body_control/diag_pmt_spawn.py +
  docker/run-pmt-diag.sh (policy|hold x mars 0|1; logs spawn foot
  clearances, action0 absmax, root trajectory, fall time). Flat
  policy walks => Mars plant/contact is the blocker (fix spawn
  handling/contact/spawn-spot, not D4 grid). Flat policy falls =>
  policy/plumbing (action0/tracking lines discriminate).

### 2026-12-09 note (D4 laptop diag decisive: FLAT policy falls 0.30 s -- vision action mapping was residual, training is absolute)

Laptop diag (14f1c14): clip_root0=[-7.282,-3.592,0.742] (8.1 m
phantom offset existed pre-anchor; anchoring verified live:
trk_anchor=trk_joint=0.000 at t0, scan0 flat heights +0.78 mask
1.00, feet dz-planted). But DIAG_ACTION0 absmax=3.877 (joint 25 =
left_wrist_pitch), rms 1.101; step5 absmax 9.78, trk_joint 4.8,
fall 0.30 s flat / 0.50 s Mars. Root cause: _update_vision applied
the PMT-Isaac teacher RESIDUAL mapping q_ref+a (scale 1.0) to
grafted_a, which was finetuned in mjlab's stock G1 tracking env.
mjlab source (tasks/tracking/config/g1/env_cfgs.py:37 +
g1_constants.py:280-288): joint_pos_action.scale = G1_ACTION_SCALE
(0.25*effort/stiffness per joint; wrist pitch 0.075, legs
0.35-0.55), use_default_offset=True => target = default +
G1_ACTION_SCALE*a. Residual mapping amplified wrists x13, legs
x2-3 and dropped the default offset. Fix: vision_action_target()
(default+scale*a) in _update_vision, initial ctrl back to default
for vision; teacher path keeps residual (PMT Isaac contract,
D2-verified). Unit test pins the mapping + source contract; suites
57 passed. Mars hold on laptop scene.xml also falls (2.0 s,
pitch-back) matching sandbox -- Mars plant remains a separate,
known-hostile issue to retest after the mapping fix. Rerun flat
diag first: expect survival >>0.3 s.

### 2026-12-09 note (D4 after mapping fix: still falls flat 0.8 s / Mars 3.3 s -- feed statically verified vs mjlab; ref-tracking control added)

Laptop diag after 3044212: flat trk_joint@0.1s 4.82->0.73 (mapping
fix confirmed), survival 0.3->0.8 s flat, 0.5->3.3 s Mars, but
act_absmax stays ~4-5.4 every step and roll diverges <1 s. Static
audit vs mjlab source + train_vision terms: term order/layout,
sonic (per-frame jp|jv interleaved both sides), command/delta
windows, proprio, history (mjlab CircularBuffer oldest->newest +
reset backfill = runtime), KNEES_BENT defaults, actuator groups/
efforts/armatures, G1_ACTION_SCALE, sim dt=0.005/iter10/ls20, no
action clipping (clip_actions=None), clip conversion chain
(assembler MJCF FK + name-based converter; TCRS IK coherence).
All match. Remaining split: plant/PD vs policy feed/export.
Diag gains --ref-track: ONNX output replaced by exact feedforward
(q_ref-default)/scale (targets == q_ref). Walks => policy path;
falls => plant/PD/contact. Plus clip joint-range + full action0
vector prints.

### 2026-12-09 note (D4 ref-track falls 0.6 s flat too -- plant-vs-policy split needs mjlab-side controls)

Laptop --ref-track (targets == q_ref exactly, flat): pitch grows
monotonically +15->+63 deg, fall 0.6 s; clip ranges sane (knees
0.19..1.52, joint_vel absmax 13.25). Feedforward walking may pitch
over even in a correct plant (no balance feedback), so this does
not convict the plant -- but policy (0.8 s) barely beats feedforward
(0.6 s), unlike D2 flat MLP (4.5 s same plant). Static audit now
complete incl. PMT inner (infer_student_outputs applies normalizers
internally; exporter wrapper faithful), POLICY_CFG identical
training vs export, clip chain coherent. Remaining decisive tests
(laptop, tools/whole_body_control/diag_mjlab_parity.py + diag
--dump-feed0): (a) mjlab reset obs (permuted BFS) vs runtime feed0
slice diffs; (b) mjlab feedforward ref-track fall time.

### 2026-12-09 note (D4 parity: proprio exact, command/SONIC one frame behind mjlab reset semantics)

Laptop parity result: `proprio`/`proprio_history` match to
7.6e-08 and policy ang/jp/jv/act match to ~3e-08, but policy
command max|diff|=2.627, SONIC=2.945, command_window=0.191,
delta=0.0077. mjlab source explains the pattern: at reset the
robot is written at sampled frame s, then
`CommandManager.compute(dt=0)` increments `time_steps` to s+1
before observations are computed (laptop printed
`time_steps=[1]`). The runtime dump used frame 0 for reference
terms. Fix: vision policy now starts `_frame=1` while the robot
remains spawned at frame 0; diag gains `--dump-feed-frame` for a
frame-1 parity proof. mjlab feedforward ref-track also
terminated at 0.4 s, so feedforward failure in both plants is not
evidence of a plant mismatch.

### 2026-12-09 note (D4 frame-1 parity exact; flat rollout still falls at 1.2 s -- export-vs-plant discriminator next)

Frame-1 dump parity: policy max|diff|=2.98e-08 (cmd and SONIC
exactly 0.0), proprio/history <=7.64e-08, command_window
1.19e-07, delta 1.49e-08; only vision differs, by 5.03e-03 (the
runtime spawn is ~5 mm lower). With the frame+1 patch the flat
real-policy diag improves 0.8 s -> 1.2 s (pitch initially
regularizes, then roll diverges; `act_absmax` still ~5). Feed is
now proven aligned at reset, so the remaining split is
torch->ONNX export parity on the identical feed vs g1_sim
rollout plant dynamics. Added `diag_torch_onnx_parity.py`
(checkpoint vs exported ONNX on the frame-1 dump) and a mjlab
`--mode onnx` rollout of the exported ONNX in the training plant.

### 2026-12-09 note (D4 same ONNX survives 12 s in mjlab -- g1_sim plant convicted; collision-geometry port added)

Laptop mjlab `--mode onnx`: the exported ONNX survived the full
600 steps / 12 s with no termination, step-0 action vector
identical to g1_sim's (absmax 3.87 @ joint25). Same feed, same
ONNX, same action mapping -- only the plant differs, so the
g1_sim rollout plant is the remaining fault. (The torch-parity
script's assumed checkpoint path did not exist on the laptop;
basename search fallback added.) Plant diff vs mjlab G1: Menagerie
`g1.xml` collides whole-body convex meshes + four 5 mm foot
spheres per foot; mjlab `g1.xml` uses simplified capsules --
seven 1 cm-radius foot capsules per foot plus body capsules
(FULL_COLLISION condim/priority/friction). Added gated spec-level
port `G1_PMT_COLLISION_PORT=1` in simulation.py (disable group-3
robot geoms, add the 33 mjlab collision geoms + contact excludes;
33 active geoms, stand contacts feet-only locally) and diag
runner flag `--collision-port`. Next: flat diag with the port.

### 2026-12-09 note (D4 diag pitch/roll extraction was not yaw-invariant -- false DIAG_FALL)

First collision-port flat run stopped at 1.0 s on
`|roll|>50` while root z=0.801 m, up_z=0.90, ncon=7: the diag
(and mjlab parity script) pitch/roll formulas used
`atan2(R13,R33)` / `atan2(R32,R22)`, which are not ZYX Euler
angles and blow up at yawed headings (also behind mjlab ONNX
rollout's spurious +/-170 deg "roll" prints with up_z~1). Fixed
to pitch=`asin(-R31)`, roll=`atan2(R32,R33)` (verified on known
yaw/pitch/roll quaternions). The 1.0 s stop was a detector
artifact, not a fall; rerun with corrected angles.

### 2026-12-09 note (D4 collision port: flat walks ~2 s then rolls over at 2.3 s -- ankle tendons added)

Corrected-angle flat run with the port: the robot genuinely
walks (root progresses ~1.8 m, corrected pitch/roll stay within
~+/-15 deg through 1.9 s, trk_joint ~0.75-1.0 like mjlab eval),
then pitch/roll diverge and it falls at 2.3 s (up_z 0.54).
trk_anchor grows steadily (heading/speed drift vs reference).
Solver audit: mjlab defaults are Newton+implicitfast 10/20 --
already matched. Remaining XML plant diff: mjlab's eight ankle
fixed tendons (pitch/roll limit coupling) absent in Menagerie.
Added them to the gated port (verified ntendon=8, ranges match);
rerun flat diag with the port.

### 2026-12-09 note (D4 tendons are not the cause -- mj_forward freshness + synchronized trajectory dumps next)

With tendons the flat run is step-identical to ~1.9 s and falls
at 2.4 s (roll divergence after 2.0 s; trk_anchor grows
steadily). Tendons excluded as the main cause. Next suspects:
(1) g1_sim read xpos/xquat lagging one physics substep behind
qpos (mjlab calls sim.forward() before observations) -- fixed by
mj_forward at the top of _robot_state; (2) residual contact/
solver drift -- localized by synchronized per-step trajectory
dumps from both plants (diag --dump-traj, mjlab onnx
--dump-traj, diag_compare_traj.py).

### 2026-12-09 note (D4 root cause found: MuJoCo free-joint qvel convention was inverted)

Trajectory compare: root xy diverges in opposite directions
from step 1 (g1 (-0.004,-0.004) vs mjlab anchored
(+0.008,+0.006)) while joint RMS is still 0.004 -- initial root
velocity, not contact drift. Minimal-model experiments (mujoco
3.3.7 and 4.2.0) prove MuJoCo free-joint qvel is
[linear velocity in WORLD frame (0:3), angular velocity in BODY
frame (3:6)] -- locomotion.py already read angular from +3:+6.
pmt_policy assumed [ang, lin] both body-local (decision 5):
_apply_clip_pose wrote intended angular into the world-linear
slots and intended linear into the body-angular slots, and
_robot_state fed the policy world linear velocity as
"base_ang_vel_b". Step-0 parity passed only because write/read
slots cancelled. Fixed both sides (world lin straight into
0:3; R.T@ang into 3:6; read ang from +3:+6, lin = R.T@qvel[0:3]);
verified with a synthetic-instance _robot_state test at yaw90.

### 2026-12-09 note (D4 flat rollout SURVIVES 12.00 s with qvel fix + collision port)

Laptop flat diag at 143c1d9 (--collision-port --dump-traj, scan
vision): `DIAG_DONE fall_t=None final_t=12.00
root=[2.603,-0.313,0.759]`, 601 traj steps. Root moves +x/+y from
step 5 ((+0.042,+0.020) at t=0.10) -- sign-aligned with the anchored
reference, opposite of the pre-fix (-0.018,-0.031). Pitch/roll stay
bounded (spawn pitch +15.2 deg from the clip pose; thereafter
|pitch| <= ~13 deg, |roll| <= ~9 deg, up_z >= 0.97) -- no fall in
12 s, matching the mjlab-plant ONNX survival. trk_anchor grows to
4.13 m at 9.4 s then falls back to 1.68 m by 12 s: the robot deviates
from the reference path but stays upright. Collision port is now
default-on for PMT (diag + glim-viz runners; node setdefault when
G1_PMT_POLICY is set; explicit =0/--no-collision-port opts out).
Next: Mars scan-control diag, then --glim-vision, then blind
comparison; numeric + video evidence required before D4 is complete.

### 2026-12-09 note (D4 comparator parity + Mars fall + GLIM alignment never set)

Comparator (g1 601 steps vs mjlab 201): steps 0-130 xy_err <= 0.024 m,
joint_rms <= 0.009, step 1 identical ((+0.008,+0.006) both). Divergence
onset ~step 140 (jv_rms 1.47), xy_err 0.78 by step 200 -- residual slow
drift after ~2.8 s, but g1_sim stays upright the full 12 s. Plants are
now initially equivalent; the qvel fix closed the step-1 fault.

Mars scan-control diag (port on): walked ~2.4 m then pitch-over fall
at 2.70 s. t=0 ncon=0 (flat: 5) -- spawn airborne: the stand-keyframe
feet anchor (~z 0) sits ~9 cm above Mars terrain at the origin (scan0
mean height 0.87 vs flat 0.78; root z settles 0.63-0.70 vs flat
0.73-0.79). Fix: terrain-aware spawn dz in pmt_policy (raycast below
the lowest foot in the constructor; correction only when terrain
deviates >1 cm from stand foot level, so the proven flat anchor is
unchanged -- verified: flat terrain=0.0 no correction, synthetic
lowered floor -0.09 exact). ncon spikes to 35-50 on Mars (flat <=22)
remain noted; watch after the spawn fix.

GLIM viz run: no "GLIM vision alignment set" line -- the policy ran
on blind fallback the whole run. Two wiring bugs in node.py's D4
setup (glim_ros2 rviz_viewer at pinned dc567a1): (1) /glim_ros/odom
is nav_msgs/Odometry, but the node subscribed PoseStamped -- never
fires, and GLIM skips publishing odom with no matching-type
subscription; (2) alignment compared latest-GT vs latest-GLIM stamps,
but GLIM pose stamps are scan times published after estimation lag,
so skew exceeds 50 ms permanently. Fixes: Odometry subscription;
buffered GT history (30 s stamp window) with nearest-stamp matching
(nearest_stamp_index in glim_elevation.py, unit-tested); first-cloud
log + rate-limited pending diagnostics (counts + best skew).
aligned_points frame_id is "map"; /glim_ros/pose is PoseStamped in
"map" -- that path's types were correct. Next: rerun Mars diag
(expect dz ~-0.09, ncon>0 at t=0), then GLIM viz (expect
"alignment set" + walking), then blind comparison.

### 2026-12-09 note (Mars diag fall 10.10 s; GLIM starved by PMT geom-group split -- swapped)

Mars scan-control after the terrain-dz fix (dz=-0.089,
terrain_spawn=-0.086): walks ~4 s / ~3.2 m, stalls near (3.17, 1.50)
around 4-6 s, tracking error grows (trk_anchor peak 1.8 m at 8.5 s),
pitch/roll excursions grow after 8 s, falls at 10.10 s. Spawn fix
confirmed (was 2.70 s); the late Mars divergence stays open
(heightfield contact quality / terrain following; ncon spikes 35-65
vs flat <=22 persist). Next Mars step after GLIM: --dump-traj diag
and compare root z vs terrain height along the path.

GLIM viz still received no aligned_points (new first-cloud log
absent; adapter empty-skip count climbed steadily; "waiting for
odometry estimation" at exit is benign GlimROS::wait() logging).
Root cause: the PMT constructor's geom-group split put terrain in
group 1, but the simulated LiDAR raycasts with mask {0, 2}
(lidar.py) -- every scan came back empty and GLIM starved; the
topic-type/stamp fixes never got data to work with. Sandbox raycast
check (menagerie stand, downward rays): lidar hits 0/50 under the
terrain=1 split, 50/50 after swapping (terrain=0, robot=1);
vision_scan mask follows the terrain group (now {0}) and stays
50/50. Fix: swapped split assignment in pmt_policy + vision_scan
and spawn-terrain-raycast masks to group 0; source-contract test
added (test_geom_group_split_keeps_lidar_mask_working); terrain
helper + vision_scan re-validated under the swapped split (flat
terrain 0.0, lowered floor -0.09 exact). Diag's own _foot_clearances
flip/restore is independent and unaffected. Next: GLIM viz rerun
(expect "aligned_points flowing" + "alignment set" + walking),
then blind comparison.

### 2026-12-09 note (GLIM flowing + alignment set; RTF collapse from cache growth; multi-pair alignment + pruning)

GLIM viz after the group-swap: `aligned_points flowing (frame='map',
first cloud 2090 points)`, alignment set at skew 0.0 ms
(yaw_off=-0.401, t=(-0.187, 0.035, -0.806) from the single first
pair), global map publishing, RViz map rendering. Two problems in
that run: (1) real-time factor collapsed 0.64 -> 0.39 over ~90 s
wall (physics_and_policy stage 17 -> 53 ms/tick) -- the unpruned
250k-point cache made every 374-grid build and every cloud
concatenation scan the full buffer; (2) the robot was down in the
closing screenshot (fall time unknown -- sim_seconds total ~46 s;
the Mars scan diag falls at 10.1 s, so this may be the same late
Mars divergence rather than a GLIM-grid fault). Fixes: cache
prune_around(torso, 2.5 m) every 100 vision calls (grid window is
1.6x1.0 m, semantics unchanged); alignment now estimated from a
matched pair SET (>=8 pairs spanning >=0.3 m, else >=40 pairs;
circular-mean yaw + median translation, PlanarAlignment.
from_pair_sets) instead of the single first pair. Next: GLIM viz
rerun -- confirm RTF holds, alignment line shows pairs/span, and
note the sim-time and gait quality around any fall; then blind
A/B, then the Mars --dump-traj divergence diag.

### 2026-12-09 note (RViz robot floated off terrain: display-anchor latch was spawn pose, now stamp-matched to GLIM's first frame)

Laptop GLIM-viz screenshot: G1 hangs in mid-air above the GLIM
cloud with no ground contact (physics itself is fine -- MuJoCo
viewer and diag show contact; display-only). Cause: gt_display_
anchor latched `first_gt` from the first GT tracking_pose message
it received. That worked for the locomotion policy (robot stands
still while GLIM initializes) but PMT plays the clip from t=0, so
the latch captured the spawn/clip frame-0 pose while GLIM's odom
origin is the robot pose ~1-2 s later, already ~1 m along the path
-- the rendered robot is displaced by exactly that motion (sandbox
numeric check: 1.12 m error with first-GT latch, 0 with stamp
match). Fix: buffer GT tracking poses (30 s window) and latch on
the first /glim_ros/pose, nearest-stamp matched (nearest_pose);
fallback latch + warning if GLIM pose never arrives. New log line
"GT display anchor latched at first GLIM pose stamp (skew=...)".
Relay math unchanged. Next viz rerun: robot should sit ON the
cloud surface; still need RTF trend + fall sim-time from the log.

### 2026-12-09 note (RViz anchor replaced: continuous stamp-matched IMU-pair anchor, latch approach abandoned)

The stamp-matched latch (7e0a368) did not hold on the laptop:
owner still sees the robot unanchored/floating in RViz. The relay
chain (map->odom TF lookup composed with a one-time latched GT
pose) proved too timing/frame fragile to debug blind. Replaced
gt_display_anchor's anchoring entirely: on every /glim_ros/pose,
compute map<-ground_truth_world directly as
T_map_imu o inv(T_gtworld_imu) from the nearest-stamped buffered
/g1/ground_truth/imu_pose (same physical IMU frame both sides --
no TF lookup, no latch, no torso/IMU mixing), broadcast at 200 Hz.
Rendered robot = anchor o GT tracking pose o articulation, i.e.
exactly GLIM's own torso pose in map at the matched instant plus
zero-lag GT motion between GLIM poses. New log: "GT display anchor
set (skew=..., map<-gt_world t=...)". Unit-tested with a synthetic
rigid-transform recovery (77 tests pass). Next viz rerun: robot
must sit on the cloud; if the anchor-set line repeats with jumps,
paste it -- it localizes any remaining frame error numerically.

### 2026-12-09 note (recovery decision: SEPARATE get-up policy trained on dataset clip segments)

Decision (owner-approved): train a separate get-up policy rather than
fine-tuning grafted_a. Rationale: grafted_a is the proven walker and
get-up data is a very different state distribution (forgetting risk +
full walk re-validation); a separate proprio-only policy fits the
existing Stage-1 teacher -> Stage-2 RL pipeline unchanged, trains at
nominal gains, and one
policy trained from randomized fallen inits covers prone/supine/side.
grafted_a stays untouched; handover = fall detection in pmt_policy ->
get-up policy -> standing-stable -> walk policy (history reset).

Clip sourcing: the PMT/TCRS mocap dataset our walking clip was picked
from (terrain_mocaphouse/walk_dance1sub2start: public repo subset is
ONE walk+dance performance x99 placement transforms, raw+optimized;
owner holds the full local set). New tool
tools/whole_body_control/scan_getup_segments.py scans clips for
floor->stand segments (pelvis z sustained <0.35 then >0.65 upright)
and extracts TCRS-schema clips recentered/yaw-normalized; unit-tested
on synthetic clips (tests/test_scan_getup_segments.py). Sandbox could
not fetch clip CONTENTS (LFS media host blocked by proxy) -- owner
runs the scan on the full local dataset:
  python tools/whole_body_control/scan_getup_segments.py scan <dataset-root>
  python tools/whole_body_control/scan_getup_segments.py auto <dataset-root> --out getup_clips/
Prefer raw (flat) clips for detection (optimized clips are
terrain-offset). If the dataset has no floor->stand segments, fallback
clip synthesis from a separately captured/optimized get-up performance.

Training plan (next steps, laptop/mjlab): TCRS-lite adapt extracted
clip(s) -> Stage-1 teacher -> Stage-2 RL with fallen-init distribution
(prone/supine/side x yaw x joint jitter, matching diag spawns) ->
export ONNX. Validation: fallen spawns all classes stand + hand back
to grafted_a; non-fall disturbances do NOT trigger handover (no
walking regression); GLIM-vision walking unchanged (grafted_a path
untouched).

### 2026-12-09 note (D4 anchor v2: TF-sourced, frame-aware, smoothed)

Owner: RViz anchoring still bad after ce62cb7 (continuous stamp-matched
IMU-pair anchor). Audit: pose math exact (unit tests), GT/GLIM frames
consistent on paper (MuJoCo imu site is axis-aligned with torso; GLIM
T_lidar_imu matches site pos; glim_ros master publishes /glim_ros/pose
as map-frame IMU pose at scan stamp). Suspect: pinned image's pose-topic
frame semantics differ (odom vs map) -- poisons latch and continuous
versions identically -- plus per-frame GLIM pose jitter passed straight
through. Fix in gt_display_anchor: source the GLIM side from the TF
tree (map->imu_link at pose stamp: GLIM map->odom->tracking + sim's
exact tracking->imu edge; publish_imu2lidar=false so no edge conflict),
fall back to pose-topic-through-TF then pose-as-is; exponential anchor
smoothing with snap-on-frame-correction; >2 s stamp-skew guard keeps
last anchor; log line now carries src=/skew=/jump=/snapped= for laptop
diagnosis. Tests: 21 anchor tests pass. Laptop verification pending:
expect src=tf-imu, small jumps after settle, robot grounded on cloud.

### 2026-12-09 note (D4 anchor v3: log-verdict -- single pose source + heavy smoothing)

Laptop log (725c433 run) verdicts: /glim_ros/pose IS map-frame
(src=pose:map alternating with tf-imu, skew=0.0 ms throughout,
vision alignment frame=map yaw_off=-0.401) -- frame-semantics
hypothesis dead. The two sources disagreed 10-30 cm per update and
anchor t drifted meters over the run (GLIM map-frame motion) with
10-35 cm raw jumps; alpha=0.35 smoothing still passed ~10 cm steps
at pose rate = visible swimming ("fallen elsewhere" in RViz).
v3: pose topic as the ONLY source (TF-compose fallback only if its
frame is ever not map; keep-last-anchor if unresolvable), alpha
0.35->0.05 (~2 s const, tracks drift, rejects jitter), snap only
>1 m/0.5 rad. Log spam collapses (no src flapping). Separate,
unchanged: MuJoCo obstacle-collision fall (known Mars issue) and
RTF decay 0.64->0.31 in the same log (physics_and_policy stage
16->70 ms/tick after the fall -- wedged-contact cost suspected).
Laptop verification of v3 pending.

### 2026-12-09 note (D4: anchor v3 improved on laptop; GLIM scan fall-gate added)

Owner: RViz anchoring improved with v3, but map quality degraded at
the fallen area. Cause: GLIM keeps consuming scans while the robot
lies fallen/tumbling (ground-level lidar, wild motion) and inserts
them at badly estimated poses, smearing the map around the fall
site (the display anchor cannot affect the map -- display only).
Fix: glim_cloud adapter gates its GLIM feed on ground-truth torso
up_z with hysteresis (enter <0.45, exit >0.65); while gated GLIM
coasts on IMU and the map keeps pre-fall quality; scans resume when
upright (future get-up). KISS/recording consumers of
/g1/fusion/lidar_geometry untouched. Adapter mounted in both docker
scripts. Tests: gate hysteresis/unit tests pass. Laptop verification
pending (expect 'GLIM scans gated: torso fallen' at the fall and a
clean map at the fall site).

## Appendix — Training-policy metrics registry (compiled 2026-12-09)

owner request: one consolidated record of every training policy's
metrics (previously scattered across narrative sections). Compiled
verbatim from the sections above + commit messages; nothing
re-measured. Conventions: **joint** = joint_pos err L2 (rad, mean
over envs/steps unless noted), **body** = body_pos err (m), **dones**
= terminations in the eval rollout. mjlab evals are 1500 steps x 16
envs on the stated clip unless noted. "—" = not recorded anywhere in
the repo (laptop logs only); gaps are listed explicitly at the end
rather than filled by inference.

### A. Container PPO / ES line (g1_sim, closed 2026-12-16)

| run | metrics recorded | verdict |
|---|---|---|
| ES x3 (BC peak) | — (noise-limited; no numbers retained) | exhausted |
| PPO runs 1-4 | episode-reward declines 24->19, 29.5->12.8, 20.2->14 under a corrupt +-6 action clamp (post-clip collector vs pre-clip LP) | structurally corrupted, superseded |
| PPO run 5 (honest) | clipfrac 0.5->0.25-0.4; policy moved 0.6% (dmu 0.006); flat at 115k steps: je ~0.78, ep_len ~15.5, best_ep 20.2 (= theta0) | in-container PPO closed -> mjlab pivot |

### B. mjlab D2 fine-tune line (stock512 -> jointrw9; walk1_subject1)

| ckpt | cumulative iters | joint mean (final) | body | dones | anchor | verdict |
|---|---|---|---|---|---|---|
| stock512 run-1 model_999 | 1k | 1.122 | 0.060 | 2936 (timeouts 0) | 0.023 (reset-masked) | undertrained death loop |
| run-2 model_8998 | 9k | 0.888 (0.789) | 0.050 | 12 (range 6-12) | — | no-joint-term plateau; worse than PMT baseline 0.687 |
| jointrw model_12997 | 13k | 0.602 (0.449) | 0.039 | 0 | — | joint lever works |
| jointrw2 model_16996 | 17k | 0.501 (0.342) | 0.035 | 0 | — | descending |
| jointrw3 model_22995 | 23k | 0.425 (0.294) | 0.033 | 0 | — | descending |
| jointrw4 model_28994 (entropy 0.001) | 29k | 0.391 (0.315) | 0.029 | 0 | — | descending, mean decaying |
| jointrw5 model_34993 (joint w2.0) | 35k | 0.463 (0.2365) | 0.035 | 30 | 0.61 | precision yes, stability no |
| jointrw6 model_40992 (w1.0) | 41k | 0.356 (0.280) | 0.028 | 0 | 0.286 | stable again |
| jointrw7 (w1.5) | — (between 41k and 59k) | 0.322 | — | — | — | from campaign-path line only |
| jointrw8 | — | — | — | — | — | **NOT RECORDED** (no doc/commit mention) |
| **jointrw9 model_58989** (w1.5, ent 0.001, eval-matched start sampling + 30 s eps) | 59k | **0.2207** | **0.0206** | **0** | 0.123 | **PHASE D ACCEPTANCE PASS** |

D3 re-measure of jointrw9 (JSON recorded above): joint 0.2218,
body 0.0205, anchor 0.1218, heading 0.0356 rad, foot slide
0.0601 m/s, contact mismatch 0.0683 @ lag 0, terminations 0.

### C. D4b warm-start terrain line (closed: fine-tuned worse than base)

| ckpt/run | joint | body | dones | notes |
|---|---|---|---|---|
| base ppoft model_99 (pre-permutation-fix) | 1.239 | — | 6040 | beat every fine-tune at the time |
| model_99 (post permutation fix `0c84a6c`) | 0.900 | — | 3511 | correct base number |
| terrain_a M5 model_2098 | 1.574 flat / 1.579 terr | 0.084 | 1896 | train: reward -0.39->0.58, ep 3.8->12.1 s |
| terrain_b M5 model_5097 | 2.153 flat / 2.142 terr | 0.110 | 494 | train reward ->1.81, ep ->37.5 s; gates still ~closed (intent 1.01e-2 / resid 3.18e-2) |
| flat_a (resume 5097, flat +3000) | 2.24 | — | — | FAILED |
| warm block1 (joint std0.5) | 1.23 | — | 1480 | absmax 4.76 |
| warm block2 (std1.0) | 2.68 | — | 195 | survival up, tracking diverged -> warm-start line CLOSED |

### D. Scratch+vision line on walk1_subject1 (a-g)

| run | eval joint | eval body | dones | train notes |
|---|---|---|---|---|
| scratch_a (+3000, std2.0) | 0.603 | 0.041 | — (ep len pinned 6.00) | death trap: ee kills at step 5-6; reward 0.06 |
| scratch_b (+3000, ankles-only curriculum) | 0.835 | 0.050 | 144 | train ep 6.00->121.77, reward 3.31 |
| scratch_c (+3000; 9000 cum) | 0.712 | 0.052 | 0 | train ep 1423/1500, reward 60.55, all time_out |
| scratch_d | 0.610 | 0.040 | 0 | train reward 95.4, train joint err 0.799 |
| scratch_e | 0.492 | 0.032 | 0 | train reward 117.4, train joint err 0.620 |
| scratch_f | **0.443** | **0.030** | 0 | push: kick 0.5 m/s -> 0 terminations; 1.5 -> 30 (7 falls); 2.0 -> 79 (16 falls) per 1500x16; push-eval joint 0.439 |
| scratch_g (s1, parked at s2 re-anchor) | 0.416 | 0.029 | 0 | s1 line final; zero-shot on s2: joint 0.980, 32 wrist dones, 0 falls |

### E. style_s2 line (resume scratch_g on walk1_subject2)

Opening segment (first 1500 steps from frame 0):

| run | joint/body | dones | absmax | train final (reward / ep len / joint err) |
|---|---|---|---|---|
| style_s2_a (+3000 std2.0) | 0.457 / 0.027 | 0 | 5.118 | 142.25 / 1460 / 0.5780 |
| style_s2_b | 0.390 / 0.024 | 0 | 5.580 | 149.89 / 1490.5 / 0.3372 |
| style_s2_c | 0.371 / 0.024 | 0 | 6.172 | 154.50 / 1500 / 0.3392 |
| style_s2_d_std1 (std->1.0) | **0.290 / 0.022** | 0 | 6.606 | 152.14 / 1492.4 / 0.2863 — opening gate PASS (margin 0.010); window diag: 0.794 / 0.060 / 27 dones |

Window segment (walkwin; full-clip generalisation):

| run | window joint/body | dones | anchor mean/final | opening joint |
|---|---|---|---|---|
| e_uniform (+2000 uniform) | 0.599 / 0.044 | 0 | 2.415 / 10.136 | — |
| f_uniform | 0.539 / 0.040 | 0 | 2.189 / 8.090 | 0.449 |
| g_anchor (global w2/std1 + XY-term) | 0.671 / 0.047 | 0 | 2.259 / 7.436 | 0.540 (1 done) — FAILED/abandoned (train ep 497.5, reward 48.45 collapse) |
| h_anchorvel (+anchor lin-vel reward) | 0.549 / 0.039 | 0 | 1.162 / 3.731 | 0.466 |
| **i_anchorpos (global w2/std0.5)** | **0.525 / 0.038** | **0** | **1.057 / 3.464** | **0.446** — best flat tracker of the phase |
| j_adaptive | 0.516 / 0.036 | 0 | 2.402 / 9.896 | 0.458 — FAILED/abandoned (anchor regressed) |
| k_orient | — | — | — | stopped mid-run by user (live plateau), no final eval |
| l_cleanreset | — | — | — | stopped ~497 iters (train joint err 0.6111, anchor_rot 1.1154, lin-vel 0.7354, reward 185.08) — hypothesis falsified, no eval |
| m_alpha05 (alphas hacked to 0.5 post-hoc) | 0.9029 | 0 window / 318 opening (all ee) | 1.6593 / 6.2469 | 1.334 — FAILED/abandoned |

Orientation diagnostic on i_anchorpos (window): anchor_rot
0.3935/0.4464 rad, lin-vel 0.4901/0.6033 m/s, ang-vel
1.0268/1.0240 rad/s. Gate diagnostic on i: intent alpha mean
-0.0036/absmax 0.0575, residual -0.0015/0.0452 — gates dead
throughout the scratch/style lines (plain proprio MLP).

### F. Gated-residual line (alpha-init 1.0, fresh)

| run | opening joint/body/dones | window joint/body/dones | notes |
|---|---|---|---|
| gated_scratch_a (+3000) | 0.708 / 0.036 / 160 | 1.468 / 0.076 / 2679 | train ep 127.19; alphas intent 1.0083 / resid 0.9988 (engaged via tanh(1.0) grads) |
| gated_scratch_b (6000 cum) | 0.7680 / 0.0525 / 0 | — | train ep 1428.29, reward 110.48, joint err 0.7740, action_rate_l2 -2.5469; anchor rot 1.6730/2.6372 opening |
| gated_scratch_c (9000 cum) | 0.6640 (final 0.5292) / 0.0471 / 0 | 1.1091 / 0.0780 / 22 | heading on loop fixed (rot 0.2192/0.3567) |
| gated_uniform_a (+3000 combined: uniform+std1.0+anchor w2/std0.5) | 0.6782 / 0.0423 / 1179 (rerun 1307, all ee, l_wrist_yaw) | 0.7306 / 0.0543 / 0 | abandoned (combined-change shock) |
| gated_uniform_b (+2000 uniform-only) | 0.718 / 0.047 / 82 (all ee) | 0.9123 (rerun 0.9150) / 0.0642 / 0 | safest gated base; seg plateau 0.78-1.04, worst joints legs (l_knee 0.252); ghost: stride 0.270 (29%), path ratio 0.321, DS 0.401 (shuffle collapse) |
| gated_uniform_c (+2000 joint std1.0) | 0.704 / 0.046 / 1978 (all ee) | 0.7359 / 0.0538 / 0 | abandoned as base |
| gated_uniform_d (+2000 ep 15 s) | 0.839 / 0.049 / 1396 (all ee) | 0.8183 / 0.0569 / 0 | hypothesis failed |
| gated_uniform_e (+2000 entropy 0.001) | 0.721 / 0.042 / 1867 (all ee) | 0.8274 / 0.0581 / 0 | smoothing hypothesis failed |
| gated_startpolish_a | — | — | **HELD by decision, never run** |
| gated_long_a (+6000 resume b, frozen uniform/std1.0) | 0.598 / 0.041 / 2 | 0.6684 / 0.0461 / 0 (final joint 0.4560) | anchor 2.1070/9.3402, rot 1.0614; ghost stride 0.549, path 0.628, cos 0.409; straight-walk solved (0-5 s cos 0.925), turn-following broken (yaw divergence t=4.86 s) |
| gated_long_b (+4000 identical) | 0.854 / 0.064 / 215 (all ee) | 0.6264 / 0.0418 / 0 | anchor/rot degraded (2.6936/11.4488, 1.5377) — abandoned, long_a restored |
| gated_follow_a | — | — | **CANCELLED by owner pivot, not run** |
| gated_huber_a | — | — | superseded by gated_lit_a before a meaningful run; no eval recorded |
| gated_lit_smoke (100 iters, lit recipe) | 0.6155 / 0.044 / 2 | 0.6595 / 0.0448 / 0 | mechanics PASS (no recipe shock) |
| gated_lit_a (+3000 lit recipe) | — | — | killed ~600/3000 (~44 min), live metrics unchanged from long_a; no final eval — ABANDONED |
| gated_turn_a (+3000 resume long_a; ori sigma0.4 + adaptive) | 0.609 / 0.038 / 62 (all ee) | 0.6589 / 0.0456 / 0 | cos -0.010 (long_a 0.409), rot 1.5876/2.3602 — FAILED |
| gated_huberori_a (+2500; ori-Huber w0.3) | 0.5804 / 0.040 / **0** (best gated opening) | 0.6433 / 0.0438 / 0 | cos -0.189, rot 1.7571/2.3220 — heading 3-strikes, killed as base |

### G. Graft line (freeze-core residual on terrain; base i_anchorpos)

Baselines (i_anchorpos evals, for criteria): flat opening 0.446 /
window 0.525, dones 0, anchor 1.057/3.464; terrain <=0.08:
0.5493 / 0.0459 / 7; terrain@0.15: 0.6412 / 0.0794 / 357.

| ckpt | flat opening | flat window | terrain@0.15 | verdict |
|---|---|---|---|---|
| **grafted_a** (v1 +2000, model_42984) | 0.6433 / 0.0358 / 0 | 0.7598 / 0.0450 / 0 | **0.7612 / 0.0452 / 0** (rerun 0.7630 / 0.0454 / 0) | terrain dones PASS (0 vs 357); joint/flat FAIL; owner: flat video = i, terrain video good. **Best terrain policy; retained** |
| alpha-0.05 diagnostic (eval-only copy of 42984) | — | 0.6607 / 0.0426 / 0 | 0.6822 / 0.0607 / 158 | alpha = single survival<->precision knob, no passing point |
| grafted_b (v2 +map_transformer unfrozen) | 0.5930 / 0.0362 / 0 | 0.7009 / 0.0435 / 0 | 0.7086 / 0.0646 / 380 | ALL criteria FAIL (terrain survival lost); owner video: heading worse both |
| grafted_c mid-run (model_44000, +1016) | — | — | 0.8066 / 0.0798 / 119 | grey vs kill lines, secondaries degraded |
| grafted_c2 (model_44999, frozen-encoder finish) | 0.5528 / 0.0339 / 0 | 0.6940 / 0.0450 / 0 | 0.7475 / 0.0778 / 76 | terrain dones PASS (<100); flat best-of-grafts, still < i |
| grafted_t1 (+2000 @0.20, model_44983) | 0.6489 / 0.0346 / 0 | 0.7339 / 0.0430 / 0 | @0.20: 0.7663 / 0.0588 / 36 (grafted_a baseline @0.20: 0.8061 / 0.0655 / 67); @0.15 regression: 0.7565 / 0.0485 / 14 | numerics partial, **owner video BAD -> line not accepted, T1b not launched** |
| grafted_x1 (X-terrain S1) | — | — | — | program adopted + gates issued; **no outcome recorded** |

### H. TCRS staged pipeline (parked)

| run | metrics | verdict |
|---|---|---|
| teacher_s1 (model_45983; blind teacher +3000 from grafted_a alpha=0 on TCRS clip) | joint mean 0.9441 (final 0.546), body 0.0675, anchor_pos 2.08 m, rot 1.095 rad, dones 7/16, ghost path ratio 0.210, stride 0.146 vs 0.987, DS 0.638, segs grow 0.67->1.25 | FAIL — survival shuffling, does not track |
| grafted_a on identical TCRS setup (discriminator eval, not a training run) | joint 0.8811, path ratio 0.636, stride 0.629, DS 0.077, rot 0.305, dones 186 (ee; terrain above its <=0.15 band) | clip+eval alignment exonerated |
| stage-2 hardened 300-iter probe | — | issued, **not run** (pipeline parked) |
| elev_smoke (elevmap input-path validation) | — | **no outcome recorded** |

### I. Released PMT baselines (NOT trained here; headline rows, see D1/D2/D4 sections)

| ckpt x clip (engine) | joint | body | survival/dones |
|---|---|---|---|
| multimotionv2_flat x dance (mjlab M3) | 1.0253 | 0.0598 | 30 s, anchor 0.5178 |
| multimotionv2_flat x walk1 (mjlab) | 0.6869 | 0.0376 | 30 s, anchor 0.4155 |
| uniform_flat x walk1 (mjlab / g1_sim) | 0.787 / — | — | mjlab 30 s (anchor 1.42/1.11); g1_sim FELL 1.60 s |
| PMT flat ckpt x walk_dance raw (g1_sim D2) | ~0.75-0.78 | 0.051 | FELL 2.85 s |
| PMT flat ckpt x walk1 (g1_sim) | ~0.8 | — | FELL 4.15 s |
| walkdance_bigmap_teacher (g1_sim, pre-backfill-fix) | worst elbow 0.96 | — | FELL 0.35 s |
| released perceptive ckpts x4 + demo ONNX (all) | vision-dead: max dAction = 0.0 for vision perturbations (perceptive == blind to 4 decimals) | | g1_sim: walk1 FELL 0.60 s, walk_dance_raw FELL 1.25 s |

### J. Explicit gaps (no metrics anywhere in repo)

1. jointrw8 — no mention in doc or commit messages.
2. elev_smoke outcome; grafted_x1 (X-terrain S1) outcome;
   gated_huber_a evals (superseded pre-run).
3. Container ES x3 numbers (runs kept no logs).
4. flat_a body/dones; jointrw7 body/dones (campaign line only).
5. Several "training final block not pasted" runs (uniform_b-e,
   long_a/b, turn_a, huberori_a): eval metrics recorded, train
   curves not — laptop tensorboard only.
6. gated_startpolish_a + gated_follow_a: decided/held/cancelled,
   never launched (recorded here so they are not mistaken for
   missing results).

### 2026-12-09 note (get-up policy kickoff; standing metrics rule)

Owner standing rule (reaffirmed at registry compilation): recording
metrics/results is as important as the work itself, to the end of
the phase. Applied to every run from here: train-final block +
full numeric eval + video verdict recorded in this doc at run time
(not reconstructed later); anything not captured is flagged as a
gap in the registry style (Appendix J pattern), never inferred.

Get-up policy (separate policy, grafted_a untouched — decision
recorded earlier): owner confirms required checkpoints and clips
are on the laptop. Step 1 = dataset scan for floor->stand segments
(`tools/whole_body_control/scan_getup_segments.py scan <root>`,
recursive; raw/flat clips preferred, terrain-optimized clips are
z-offset). Outcomes: candidates found -> `auto` extract ->
validate playable -> Stage-1 teacher -> Stage-2 RL from randomized
fallen spawns (prone/supine/side x yaw x jitter) -> fall-detect +
handover in pmt_policy, walking regression checked. No candidates
-> decision point on synthesizing a reference clip from a captured/
optimized get-up performance. Scan output to be pasted by owner.

### 2026-12-09 note (get-up dataset scan RESULT: 99 floor->stand candidates)

Owner ran `scan_getup_segments.py scan` on the local LAFAN1/G1 set
(`~/g1_pmt/qingxin_bfm/lafan1_g1_npz`, 24 clips): schema-compatible
(no adaptation needed). **TOTAL: 99 get-up candidates.** All in the
fallAndGetUp clips plus 7 in walk3:

| clip | get-up candidates | classes present |
|---|---|---|
| fallAndGetUp1_subject1 | 18 | supine, prone |
| fallAndGetUp1_subject4 | 17 | prone, supine, sit/kneel (median-z WARN = mostly-floor clip, standing z_max 0.80) |
| fallAndGetUp1_subject5 | 20 | supine, prone, sit/kneel |
| fallAndGetUp2_subject2 | 15 | supine, prone, **side**, sit/kneel |
| fallAndGetUp2_subject3 | 15 | supine, prone, sit/kneel |
| fallAndGetUp3_subject1 | 7 | prone, sit/kneel, side |
| walk3_subject1 | 5 | sit/kneel |
| walk3_subject3 / subject4 | 1 + 1 | sit/kneel / supine (edge/long-sit, likely unusable) |
| run/sprint/walk1/walk2/walk4 clips | 0 | — (negative control: scanner does not fire on walking) |

Segment durations 2.5-16 s (most 4-7 s); down-segment counterparts
also reported. Some overlapping duplicate detections of the same
rise (pool needs curation). Data-sourcing question CLOSED: real
mocap floor->stand segments exist for every fall class; no clip
synthesis needed.

Next (M1 probe): extract curated pool (`auto --max-per-clip 25`),
pick clean short segments (supine: fallAndGetUp1_subject1
5.46-10.84 s; prone: same clip 21.56-26.50 s; side:
fallAndGetUp2_subject2 47.28-53.12 s), convert via
pmt_npz_to_mjlab (FK check catches joint-order mismatch), then
probe-train: warm-start jointrw9 (stock tracking env) + joint
reward (mjlab_train_joint recipe), sampling=start on a get-up
segment; eval = stand-up from fallen spawn + cross-class spawns.
Metrics recorded per standing rule.

Extraction run 1 (owner laptop): subject1's 18 segments written,
then crashed — down-class label `sit/kneel` contains `/`, which
became a path separator in the output filename
(FileNotFoundError, remaining clips unextracted). Fixed: filename
slug (`sit-kneel`) + per-segment error isolation in the auto loop;
regression tests (slug unit + auto sit/kneel integration) added,
7/7 scanner tests pass. Rerun extraction after pull.

Extraction complete + conversion gate (2026-12-09, owner laptop):
`auto --max-per-clip 25` rerun after the slug fix wrote 99/99 clips
to `~/g1_pmt/getup_clips` (incl. one 27 s outlier,
walk3_subject4 194.8-221.7 s supine - curation reject). Probe
segments converted via `pmt_npz_to_mjlab.py` (supine1, prone1).
IMPORTANT: the converter is a pure permutation with NO runtime FK
check ("FK-verified" in its docstring = Phase A dev-time), so a
clean conversion does not prove the LAFAN source order is PMT BFS.
New gate: `tools/whole_body_control/fk_check_clip.py` replays
joint_pos + root pose through MuJoCo FK vs clip body_pos_w
(tol 1 mm). Sandbox-validated: synthetic mini-model tests 2/2
(`tests/test_fk_check_clip.py`) and real menagerie g1_mjlab.xml
(consistent clip max 0.000000 m PASS; two swapped joint columns
max 0.81 m FAIL). Owner runs it on both converted clips pre-M1
(if FAIL, also run on unconverted source - pass there means the
source was already MJCF-order). M1 probe next: baseline zero-shot
eval of jointrw9 on supine1, then `mjlab_train_joint.py`
warm-start jointrw9 model_58989 (exp d2_walk) on supine1,
~3000 iters; probe evals supine1 (in-class) + prone1
(cross-class). Metrics recorded here at run time (standing rule).

FK gate result (owner laptop, 2026-12-09): **PASS both clips** -
supine1: 269/269 frames, max 1e-6 m, mean 0, p95 0 (worst:
right_wrist_pitch_link frames 255/267); prone1: 247/247 frames,
max 1e-6 m, mean 0, p95 0. LAFAN source order = PMT BFS confirmed;
conversion chain sound. M1 probe unblocked: jointrw9 zero-shot
baseline eval on supine1, then warm-start probe train (~3000 iters,
jointrw9 model_58989), then probe evals supine1 + prone1
(cross-class). Results to be recorded here at run time.

M1 baseline (owner laptop, 2026-12-09): jointrw9 zero-shot eval on
getup_supine1_mjlab (play, 600 steps x 16 envs): joint mean
1.3755 / final 1.4205 rad; anchor 0.0682 / 0.0786 m; body
0.0818 / 0.0873 m; dones 823 = terminations 823, timeouts 0
(~51/env, mean episode ~12 steps); [seg] joint L2 flat ~1.37 in
all 10 blocks (no acquisition). Verdict DOES NOT TRACK - expected
zero-shot. Caveat: body/anchor errors are deceptively small
(respawn-at-reference each termination + floor contact pins the
root while joints diverge instantly); terminations + joint L2 are
the honest zero-shot signals. Probe train next: warm-start
jointrw9 model_58989 on supine1, 3000 iters, exp d2_walk run
getup_probe1. Success = eval joint << 1.38, terminations -> ~0,
final joint err small (standing at end).

M1 probe train DONE (owner laptop): run
`2027-01-02_19-29-17_getup_probe1` (exp d2_walk), warm-start
jointrw9 model_58989 on supine1, 512 envs, 3000 iters -> final
step 61988. Train finals (tensorboard events @61988):
mean_reward 12.8442; mean_episode_length 192.21 steps (vs
zero-shot ~12 in eval - large survival gain); error_joint_pos
2.0547 rad; error_anchor_pos 0.2861 m; error_body_pos 0.2355 m;
Episode_Reward/motion_joint_pos 0.0068 (saturated ~0 - exp kernel
with std 0.5 is gradient-dead at get-up error scales; std was
tuned for walking L2~0.9); Episode_Termination anchor_pos 0.25,
ee_body_pos 2.5417 (dominant), anchor_ori 0.0, time_out 0.0;
LR -> 0.0000 at end (schedule exhausted), policy mean_std 0.2141,
total_fps ~13061. Eval verdict pending: supine (in-class) + prone
(cross-class) vs baseline joint 1.3755 / 823 terminations.
Hypothesis if eval confirms weak joints: next iteration raises
joint-pos std for get-up scale and/or extends iterations.

M1 probe verdict (owner laptop, 2026-12-09): eval of
`getup_probe1/model_61988` (600 steps x 16 envs) - SUPINE
(trained class): joint 1.2708 mean / 0.9292 final (zero-shot
baseline 1.3755 / 1.4205); anchor 0.0945 / 0.0907 m; body
0.0839 / 0.0325 m; terminations 48 (baseline 823 - survival and
root-following learned, ends standing near reference); [seg]
joint L2 noisy 0.86-1.95 (spike at steps 120-180 = mid-rise);
worst mean |dq| spread across wrists/hip_roll/knee/elbow
0.24-0.37 rad. PRONE (held-out): joint 1.7603 / 1.5417;
anchor 0.0974 / 0.0792; body 0.0947 / 0.0936; terminations 304;
[seg] flat ~1.75 all blocks - NO cross-class transfer.
Verdict: PARTIAL. Warm-start fine-tuning learns get-up survival
fast, but joint-level reference tracking did not converge -
consistent with the saturated joint-reward term (std 0.5 kernel
gradient-dead at L2 ~1.3; train-final motion_joint_pos 0.0068).
Probe2: continue warm-start from probe1 model_61988, joint std
1.0 via new GETUP_JOINT_STD env override in
`mjlab_train_joint.py` (defaults unchanged), 6000 iters,
supine1; re-eval supine + prone. Multi-clip Stage-1 remains the
transfer fix once joint tracking is proven learnable.

M1 probe2 verdict (owner laptop, 2026-12-09): continued from
probe1 `model_61988`, GETUP_JOINT_STD=1.0, 6000 iters ->
`model_67987` (run `2027-01-02_20-32-33_getup_probe2`). Train
finals @67987: mean_episode_length 235.92; motion_joint_pos
reward 0.0864 (alive again vs probe1 saturated 0.0068);
error_joint_pos 2.0996 (training metric, inflated by exploration
noise - eval is ground truth); LR -> 0.0 (rounded) at end.
Evals (600 steps x 16 envs): SUPINE joint 0.6484 mean / 0.4187
final (probe1 1.2708/0.9292; baseline 1.3755/1.4205); anchor
0.0947/0.0957 m; body 0.0655/0.0759 m; terminations 32; [seg]
mostly 0.38-0.52 with spikes 1.5562 (steps 180-240) and 1.5198
(420-480) - consistent with a few envs terminating/respawning
desynced mid-rollout inflating the mean; worst joints now
0.11-0.16 rad, no weak joint. PRONE joint 1.7059/1.7348;
anchor 0.1039/0.0938; body 0.1233/0.1164; terminations 298;
[seg] flat ~1.71 - still NO cross-class transfer. Verdict:
joint tracking IS learnable with the std fix (warm-start
validated end-to-end); single-clip training memorizes its fall
class. Stage-1 = multi-class teacher via supercip:
`build_supercip.py` padded-concat + offsets sidecar;
`mjlab_train_joint.py` supercip patch (sampling override ->
_random segment offset per reset; GETUP_EPISODE_LENGTH_S =
seg_frames/50 so episodes never cross segments). Tests:
supercip builder 2/2 (+fk 2/2, scanner 7/7). Next: curate
~16 clips (4 per class supine/prone/side/sit-kneel), convert +
FK-check, build supercip, offset-reset smoke test, train
~8000 iters warm-start probe2 model_67987, eval per class.

Stage-1 curation (2026-12-09, from owner `ls` of getup_clips,
99 files): 16 segments picked - supine x5 (incl. probe supine1
`fallAndGetUp1_subject1 5.5-10.8`), prone x4 (incl. probe prone1
`21.6-26.5`), side x3 (only 3 clean side segments exist:
fallAndGetUp2_subject2 47.3-53.1 + 77.2-90.1 (12.9 s, longest -
sets supercip seg_frames), fallAndGetUp3_subject1 80.8-84.8),
sit-kneel x4. Subjects s1-s5 and all three fallAndGetUp clips
represented. Rejected: >10 s segments (except the side 12.9 s
for class coverage), <3 s edges, overlapping duplicate
detections (subject4 sit-kneel 32.5-40.2/34.3-40.2; subject2
123.7-136.5-prone/130.1-136.5-supine; subject3 supine
81.4-87.1/84.4-87.1; subject5 sit-kneel 45.2-53.0/48.4-53.0),
walk3 incidental segments (incl. 27 s outlier). Supercip:
seg_frames 675 (13.5 s), GETUP_EPISODE_LENGTH_S=13.5. Gate
order: convert + FK (16 PASS expected) -> build supercip ->
reset-offset smoke test -> train 8000 iters warm-start probe2
model_67987. Exact curated filenames issued to owner
2026-12-09 (chat log).

Stage-1 prep (owner laptop, 2026-12-09): supercip built -
16 clips x 675 frames = 10800 frames, offsets sidecar
[0,675,...,10125] written. Reset-offset smoke: `_SuperClipMotionCommand`
active in env manager table; across 6 resets of 16 envs every
observed time_steps == segment_offset+1 (the +1 is one
_update_command increment during reset completion; snippet's
exact-equality assert did not allow it - cosmetic FAIL label,
mechanism verified); random segments hit (0,1,3,5,6,7,10,12,13,15
seen); anchor_z 0.417-0.622 (fallen spawns + stock
joint_position_range jitter). SMOKE PASS by inspection. FK
batch lines for the 14 newly converted clips requested before
train launch (conversion count + supercip build confirmed;
FK paste pending at time of writing).

Stage-1 FK batch (owner laptop, 2026-12-09): **16/16 PASS**
fk_check_clip on converted curated clips (max err 1e-6 m, one
2e-6; frames 189-642; longest = side fallAndGetUp2_subject2
77.2-90.1 @642f < seg 675). Gate chain complete: convert -> FK
-> supercip build -> offset smoke. Stage-1 train: warm-start
probe2 model_67987 on getup_supercip.npz (sidecar offsets
auto-detected), GETUP_JOINT_STD=1.0, GETUP_EPISODE_LENGTH_S=13.5,
8000 iters, run getup_stage1. Results pending (train finals +
per-class evals vs probe2 supine 0.6484 / prone 1.7059).

Stage-1 verdict (owner laptop, 2026-12-09): run
`2027-01-02_22-04-58_getup_stage1`, warm-start probe2
model_67987 on supercip (16 segs), std 1.0, ep 13.5 s, 8000
iters -> model_75986 (6302 s wall). Train finals @75986:
mean_reward 11.5344; mean_episode_length 182.5 (of 675 max -
training episodes still cut early; Episode_Termination
ee_body_pos 2.0909 dominant, anchor_pos 1.2727, anchor_ori 0,
time_out 0); motion_joint_pos reward 0.1271; error_joint_pos
1.8529 (exploration-inflated training metric); error_anchor_pos
0.4001 m; error_body_pos 0.2270 m; policy mean_std 0.3027; LR
-> 0.0 (rounded); fps ~15516. Evals (600 steps x 16 envs,
model_75986): supine joint 0.8308 mean / 0.7231 final, anchor
0.1176, body 0.0748, terminations 32 (probe2 specialised
supine was 0.6484/0.4187/32 - REGRESSED, capacity split across
16 clips); prone 1.3404/1.5095, anchor 0.1675, body 0.0868,
term 48 (probe2 prone 1.7059/298 - improved); side 0.8542/
0.5131, anchor 0.1070, body 0.0641, term 32; sit-kneel
1.4627/2.3500, anchor 0.1467, body 0.0954, term 64 (weakest);
HELD-OUT prone subject3 (never trained; FK PASS 431f)
1.3281/1.3823, anchor 0.2298, body 0.1146, term 24 - same level
as in-set prone => no memorization gap; limiting factor is
optimization, not generalization. All classes: robot completes
rises (body err 0.064-0.115, terminations collapsed from 823
zero-shot baseline). Verdict PARTIAL: multi-class survival +
root following achieved; joint-level reference tracking not
converged on any class (all > 0.3 acceptance, walking bar).
Stage-1b: continue +8000 iters from model_75986, same settings
(supercip, std 1.0, ep 13.5), re-eval same 5 clips. If joints
plateau, next lever = relax stock ee_body_pos termination for
get-up dynamics (training episodes cut ~182/675 steps).
