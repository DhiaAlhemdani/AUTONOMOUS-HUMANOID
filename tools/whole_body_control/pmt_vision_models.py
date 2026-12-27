"""rsl_rl 5.x model wrappers around PMT's VisionTransformerActorCritic (D4b).

mjlab/rsl-rl-lib 5.4.2 constructs models as::

    actor_class(obs, obs_groups, "actor", num_actions, **actor_cfg)
    critic_class(obs, obs_groups, "critic", 1, **critic_cfg)

while PMT's class is ``(obs, obs_groups, num_actions, **POLICY_CFG)`` and only
implements part of the rsl_rl PPO surface. These wrappers bridge both gaps:

* ctor signature + kwargs filtering (mjlab's hidden_dims/distribution_cfg are
  ignored; the network is built from the exact POLICY_CFG that strict-loaded
  ``ppoft_vision_bigmap_walkdance.pt`` in export_pmt_vision_onnx.py);
* distribution surface: ``output_distribution_params`` / ``get_output_log_prob``
  / ``output_entropy`` / ``get_kl_divergence`` with rsl_rl's Gaussian
  reductions (log_prob/entropy/KL all ``sum(-1)``, rsl_rl modules/distribution);
* one SHARED inner module: mjlab constructs actor then critic separately, so
  the critic wrapper reuses the actor's instance (value loss backprops through
  the shared history/map encoder exactly like PMT's single-module training);
* parameter/state splits: ``chain(actor.parameters(), critic.parameters())``
  must cover every inner parameter exactly once (critic.* + critic_obs_normalizer
  go to the critic; everything else to the actor), while ``state_dict`` round
  trips stay in PMT's flat key format so mjlab's stock checkpoint load works.

Warm start (``warm_start_pmt``): loads the flat PMT state dict, then reinitializes
the four all-zero head tensors (``residual_policy.4.*``, ``intent_modulator.4.*``)
with standard Linear init - the paper's own recipe ("gates alpha=0 while the
residual MLPs retain standard initialization"). alpha stays 0 so the start is
still identity, but the ReZero gradient deadlock is broken.

Run ``mjlab_train_vision.py`` for training; this module must stay importable
standalone because rsl_rl resolves it via the dotted path
``pmt_vision_models:PmtVisionActor``.
"""

from __future__ import annotations

import math
import os
import sys

import torch
from torch import nn

# PMT checkout (VisionTransformerActorCritic lives there).
_PMT_ROOT = os.environ.get("G1_PMT_ROOT", os.path.expanduser("~/PMT"))
if os.path.isdir(os.path.join(_PMT_ROOT, "motion_tracking_rl")):
    if _PMT_ROOT not in sys.path:
        sys.path.insert(0, _PMT_ROOT)

from motion_tracking_rl.networks.vision_transformer_actor_critic import (  # noqa: E402
    VisionTransformerActorCritic,
)

# Group -> obs-key mapping consumed by the class (export_pmt_vision_onnx.py,
# verbatim minus vel_gt/anchor_gt: those exist only to supervise PMT's
# estimator heads under losses rsl_rl PPO does not run, and the forward pass
# never reads them; dropping them keeps update_normalization() from requiring
# obs keys the mjlab env does not produce).
PMT_OBS_GROUPS: dict[str, list[str]] = {
    "policy": ["policy", "proprio"],
    "policy_history": ["proprio_history"],
    "command_window": ["command_window", "motion_anchor_delta_window"],
    "critic": ["critic"],
    "vision": ["vision"],
}

# Verified values of G1SteppingStoneVisionTeacherFinetuneRunnerCfg.policy
# (pmt_tasks/agent_cfgs/finetune.py; strict-load proven by the D4 export).
POLICY_CFG: dict = dict(
    actor_obs_normalization=True,
    critic_obs_normalization=True,
    history_obs_normalization=True,
    command_obs_normalization=True,
    actor_hidden_dims=[512, 256, 128],
    critic_hidden_dims=[512, 256, 128],
    activation="elu",
    n_embd=128,
    n_heads=4,
    history_len=10,
    cmd_len=21,
    mlp_ratio=4,
    state_dependent_std=False,
    noise_std_type="scalar",
    log_std_bounds=(-5.0, 2.0),
    min_std=1e-6,
    validate_args=True,
    use_vel_estimator=True,
    vel_estimator_detach=False,
    vel_estimator_hidden_dims=(256, 128),
    vel_estimator_output_dim=3,
    vel_gt_normalization=True,
    use_anchor_estimator=True,
    anchor_estimator_detach=True,
    anchor_estimator_hidden_dims=(256, 128),
    anchor_estimator_output_dim=3,
    anchor_gt_normalization=True,
    anchor_estimator_latent_inputs=("h_last", "u_t"),
    use_foot_traj_head=True,
    foot_traj_output_dim=30,
    foot_traj_target_obs_key=None,
    foot_traj_hidden_dims=(256, 128),
    foot_traj_use_vision=True,
    map_height=17,
    map_width=11,
    map_resolution=0.1,
    dim_map_embed=64,
    num_attn_heads=4,
    z_clip=3.0,
    normalize_height=True,
    critic_use_vision=True,
    use_action_residual=True,
    use_identity_gates=True,
    init_noise_std=1.0,
    training_stage="finetune_all",
    base_policy_ckpt=None,
    allow_partial_base_policy_transfer=True,
)

_CRITIC_KEY_PREFIXES = ("critic.", "critic_obs_normalizer.")


def _is_critic_key(key: str) -> bool:
    return key.startswith(_CRITIC_KEY_PREFIXES)


# --- joint-order bridge: mjlab (MJCF) <-> PMT checkpoint (Isaac-Lab BFS) ----
# The checkpoint was trained in Isaac-Lab BFS joint order; mjlab indexes its
# obs/actions in menagerie MJCF order (pmt_npz_to_mjlab.py proves the orders
# differ: "clips load and step but track garbage unless remapped"). Every
# joint-indexed slice is mapped name-wise at this boundary; the 14 tracked
# bodies need NO mapping (PMT TRACKED_BODY_NAMES == mjlab body_names list).
_BFS_JOINTS = [
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint",
    "left_knee_joint", "right_knee_joint", "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint", "left_ankle_pitch_joint",
    "right_ankle_pitch_joint", "left_shoulder_roll_joint",
    "right_shoulder_roll_joint", "left_ankle_roll_joint",
    "right_ankle_roll_joint", "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint", "left_elbow_joint", "right_elbow_joint",
    "left_wrist_roll_joint", "right_wrist_roll_joint",
    "left_wrist_pitch_joint", "right_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_wrist_yaw_joint",
]
_MJ_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
    "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
assert len(_BFS_JOINTS) == len(_MJ_JOINTS) == 29 and set(_BFS_JOINTS) == set(_MJ_JOINTS)

# obs: x_bfs = x_mj[_OBS_IDX]; actions: a_mj = a_bfs[_ACT_IDX] (converter perm).
_OBS_IDX = [_MJ_JOINTS.index(n) for n in _BFS_JOINTS]
_ACT_IDX = [_BFS_JOINTS.index(n) for n in _MJ_JOINTS]
assert [_ACT_IDX[i] for i in _OBS_IDX] == list(range(29))  # inverses

# policy layout: cmd580 | sonic580 | ang30 | jp290 | jv290 | act290
# proprio 93: grav3 | ang3 | jp29 | jv29 | act29;  command_window: v3 w3 g3 jp29
# critic 866: cmd58 | sonic580 | apos3 | aori6 | bpos42 | bori84 | lin3 |
#             ang3 | jp29 | jv29 | act29


def _j(x: torch.Tensor, idx: list[int]) -> torch.Tensor:
    """Permute the last dimension of a joint-indexed tensor."""
    return x[..., idx]


def _permute_obs(obs: dict) -> dict:
    """Map every joint-indexed slice from mjlab (MJCF) order to the
    checkpoint's Isaac-Lab BFS order. Body/root/velocity/vision slices are
    order-identical on both sides and pass through."""
    out = dict(obs)

    def frames(x: torch.Tensor, n: int) -> torch.Tensor:
        return x.reshape(*x.shape[:-1], n, 29)

    if "policy" in out:
        p = out["policy"]
        cmd = frames(p[..., 0:580], 20).reshape(*p.shape[:-1], 10, 2, 29)
        sonic = frames(p[..., 580:1160], 20).reshape(*p.shape[:-1], 10, 2, 29)
        parts = [
            _j(cmd, _OBS_IDX).reshape(*p.shape[:-1], 580),
            _j(sonic, _OBS_IDX).reshape(*p.shape[:-1], 580),
            p[..., 1160:1190],
        ]
        for lo in (1190, 1480, 1770):  # joint_pos / joint_vel / actions history
            parts.append(_j(frames(p[..., lo:lo + 290], 10), _OBS_IDX)
                         .reshape(*p.shape[:-1], 290))
        out["policy"] = torch.cat(parts, dim=-1)

    if "proprio" in out:
        pr = out["proprio"]
        out["proprio"] = torch.cat(
            [pr[..., 0:6],
             _j(pr[..., 6:93].reshape(*pr.shape[:-1], 3, 29), _OBS_IDX)
             .reshape(*pr.shape[:-1], 87)], dim=-1)

    if "proprio_history" in out:
        ph = out["proprio_history"]
        out["proprio_history"] = torch.cat(
            [ph[..., 0:6],
             _j(ph[..., 6:93].reshape(*ph.shape[:-1], 3, 29), _OBS_IDX)
             .reshape(*ph.shape[:-1], 87)], dim=-1)

    if "command_window" in out:
        cw = out["command_window"]  # (B, 21, 38): v3 w3 g3 jp29
        out["command_window"] = torch.cat(
            [cw[..., 0:9], _j(cw[..., 9:38], _OBS_IDX)], dim=-1)

    if "critic" in out:
        c = out["critic"]
        cparts = [
            _j(c[..., 0:58].reshape(*c.shape[:-1], 2, 29), _OBS_IDX)
            .reshape(*c.shape[:-1], 58),
        ]
        csonic = frames(c[..., 58:638], 20).reshape(*c.shape[:-1], 10, 2, 29)
        cparts.append(_j(csonic, _OBS_IDX).reshape(*c.shape[:-1], 580))
        cparts.append(c[..., 638:779])  # anchors, body_pos/ori, lin, ang
        for lo in (779, 808, 837):  # jp / jv / actions
            cparts.append(_j(c[..., lo:lo + 29], _OBS_IDX))
        out["critic"] = torch.cat(cparts, dim=-1)
    return out


def _build_inner(obs, num_actions: int) -> VisionTransformerActorCritic:
    return VisionTransformerActorCritic(
        obs=obs, obs_groups=PMT_OBS_GROUPS, num_actions=num_actions, **POLICY_CFG
    )


class PmtVisionActor(nn.Module):
    """Actor-side wrapper: full inner module, critic params filtered out."""

    is_recurrent = False

    def __init__(
        self,
        obs,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        num_actions: int,
        **kwargs,
    ) -> None:
        super().__init__()
        del obs_groups, obs_set, kwargs  # PMT groups/cfg are authoritative.
        self.inner = _build_inner(obs, num_actions)
        # Gate-init lever (fresh runs): stock alpha=0 deadlocks the
        # residual/vision branches from scratch (branch grads scale
        # with tanh(alpha) ~ 0; measured absmax <= 0.06 after ~41k
        # iters on the s2 style line). G1_PMT_GATE_ALPHA_INIT fills
        # every gate alpha at construction so branches train from
        # step 0; resume/eval loads overwrite from the checkpoint.
        _gate_alpha_init = float(os.environ.get("G1_PMT_GATE_ALPHA_INIT", "0.0"))
        if _gate_alpha_init != 0.0:
            with torch.no_grad():
                for _name, _mod in self.inner.named_modules():
                    if _name.endswith(
                        ("intent_gate", "residual_gate", "map_proprio_gate")
                    ) and hasattr(_mod, "alpha"):
                        _mod.alpha.fill_(_gate_alpha_init)
            print(f"[pmt] gate alpha init={_gate_alpha_init} (fresh construction)")
        self._export_args = (obs, num_actions)
        self._params: tuple[torch.Tensor, torch.Tensor] | None = None
        # Registered for PmtVisionCritic (construct_algorithm builds actor first).
        global _ACTIVE_ACTOR_INNER
        _ACTIVE_ACTOR_INNER = self.inner

    # --- rsl_rl PPO surface --------------------------------------------
    def forward(
        self,
        obs,
        masks: torch.Tensor | None = None,
        hidden_state=None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        del masks, hidden_state  # non-recurrent
        obs = _permute_obs(obs)
        self.inner.infer_student_outputs(obs)  # updates inner.distribution
        dist = self.inner.distribution
        # Network outputs are BFS-ordered; rsl_rl/env actions are MJCF-ordered.
        # Keep _params MJCF so log_prob/entropy/KL match the stored actions.
        mean_mj = _j(dist.mean, _ACT_IDX)
        std_mj = _j(dist.scale, _ACT_IDX) if dist.scale.shape == dist.mean.shape \
            else dist.scale
        self._params = (mean_mj, std_mj)
        if stochastic_output:
            return _j(dist.sample(), _ACT_IDX)
        return mean_mj

    @property
    def output_distribution_params(self) -> tuple[torch.Tensor, torch.Tensor]:
        assert self._params is not None, "forward() must run before reading params"
        return self._params

    @property
    def output_mean(self) -> torch.Tensor:
        assert self._params is not None, "forward() must run before reading params"
        return self._params[0]

    @property
    def output_std(self) -> torch.Tensor:
        # Runner logging may read this before the first forward; derive the
        # scalar std exactly like VisionTransformerActorCritic._update_distribution.
        if self._params is not None:
            return self._params[1]
        inner = self.inner
        std = torch.nn.functional.softplus(inner.raw_std_param) + inner.min_std
        return torch.clamp(std, inner.min_std, getattr(inner, "_max_std", float("inf")))

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        del dones  # non-recurrent

    def get_output_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        mean, std = self.output_distribution_params
        return torch.distributions.Normal(mean, std).log_prob(actions).sum(dim=-1)

    @property
    def output_entropy(self) -> torch.Tensor:
        mean, std = self.output_distribution_params
        return torch.distributions.Normal(mean, std).entropy().sum(dim=-1)

    def get_kl_divergence(
        self,
        old_params: tuple[torch.Tensor, ...],
        new_params: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        old_mean, old_std = old_params[0], old_params[1]
        new_mean, new_std = new_params[0], new_params[1]
        return torch.distributions.kl_divergence(
            torch.distributions.Normal(old_mean, old_std),
            torch.distributions.Normal(new_mean, new_std),
        ).sum(dim=-1)

    def get_hidden_state(self):
        return None

    def reset(self, dones: torch.Tensor | None = None, hidden_state=None) -> None:
        del hidden_state
        if hasattr(self.inner, "reset"):
            self.inner.reset(dones)

    def update_normalization(self, obs) -> None:
        # Actor owns the shared running stats; the critic wrapper no-ops so
        # PPO's double call (actor+critic) does not count each batch twice.
        self.inner.update_normalization(obs)

    # --- parameter / state_dict splits ----------------------------------
    def parameters(self, recurse: bool = True):
        return (
            p
            for n, p in self.inner.named_parameters(recurse=recurse)
            if not _is_critic_key(n)
        )

    def state_dict(self, *args, **kwargs):
        return self.inner.state_dict(*args, **kwargs)

    def load_state_dict(self, state_dict, strict: bool = True):
        # VisionTransformerActorCritic.load_state_dict returns bool (strips
        # 'student.' prefixes) - never unpack (missing, unexpected).
        return self.inner.load_state_dict(state_dict, strict=strict)

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        # mjlab's MotionTrackingOnPolicyRunner wraps this in _OnnxMotionModel:
        # flat obs (obs_set concat order) -> deterministic mean action.
        return _PmtVisionOnnxModel(self.inner, *self._export_args, verbose)


class _PmtVisionOnnxModel(nn.Module):
    """Deterministic ONNX-exportable actor: flat obs -> mean action.

    Flat layout = obs_set ('policy', 'proprio', 'proprio_history',
    'command_window', 'motion_anchor_delta_window', 'vision') concatenated:
    2060 + 93 + 930 + 798 + 63 + 374 = 4318. History/window groups are
    reshaped back to their structured forms before the forward.
    """

    is_recurrent: bool = False
    _SPLIT = (2060, 93, 930, 798, 63, 374)

    def __init__(
        self,
        inner: VisionTransformerActorCritic,
        obs,
        num_actions: int,
        verbose: bool,
    ) -> None:
        super().__init__()
        self.verbose = verbose
        # Fresh module + state_dict copy: deepcopy() fails on the vision
        # stack's non-leaf tensors (weight-norm style params) on torch>=2.6.
        self.inner = _build_inner(obs, num_actions)
        self.inner.load_state_dict(inner.state_dict())
        self.input_size = sum(self._SPLIT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        policy, proprio, proprio_hist, cmd_win, delta_win, vision = torch.split(
            x, list(self._SPLIT), dim=-1
        )
        obs = {
            "policy": policy,
            "proprio": proprio,
            "proprio_history": proprio_hist.reshape(-1, 10, 93),
            "command_window": cmd_win.reshape(-1, 21, 38),
            "motion_anchor_delta_window": delta_win.reshape(-1, 21, 3),
            "vision": vision,
        }
        # infer + read the mean: no rsample noise in the exported graph.
        self.inner.infer_student_outputs(_permute_obs(obs))
        return _j(self.inner.distribution.mean, _ACT_IDX)

    def get_dummy_inputs(self) -> tuple[torch.Tensor]:
        return (torch.zeros(1, self.input_size),)

    @property
    def input_names(self) -> list[str]:
        return ["obs"]

    @property
    def output_names(self) -> list[str]:
        return ["actions"]


class PmtVisionCritic(nn.Module):
    """Critic-side wrapper: shares the actor's inner module, exposes only
    critic parameters/state so PPO's optimizer split stays disjoint."""

    is_recurrent = False

    def __init__(
        self,
        obs,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        num_actions: int,
        **kwargs,
    ) -> None:
        super().__init__()
        del obs_groups, obs_set, num_actions, kwargs
        # construct_algorithm builds the actor first; reuse its module.
        if _ACTIVE_ACTOR_INNER is None:
            raise RuntimeError(
                "PmtVisionCritic constructed before PmtVisionActor - shared "
                "inner module not available"
            )
        self.inner = _ACTIVE_ACTOR_INNER

    def forward(
        self,
        obs,
        masks: torch.Tensor | None = None,
        hidden_state=None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        del masks, hidden_state, stochastic_output
        return self.inner.evaluate(_permute_obs(obs))

    def get_hidden_state(self):
        return None

    def reset(self, dones: torch.Tensor | None = None, hidden_state=None) -> None:
        del dones, hidden_state

    def update_normalization(self, obs) -> None:
        del obs  # no-op: the actor wrapper updates the shared normalizers.

    def parameters(self, recurse: bool = True):
        return (
            p
            for n, p in self.inner.named_parameters(recurse=recurse)
            if _is_critic_key(n)
        )

    def state_dict(self, *args, **kwargs):
        full = self.inner.state_dict(*args, **kwargs)
        return {k: v for k, v in full.items() if _is_critic_key(k)}

    def load_state_dict(self, state_dict, strict: bool = True):
        del strict  # subset load into the shared module; actor loads the rest.
        subset = {k: v for k, v in state_dict.items() if _is_critic_key(k)}
        if not subset:
            raise RuntimeError("critic checkpoint contains no critic.* tensors")
        return self.inner.load_state_dict(subset, strict=False)


# Set by PmtVisionActor.__init__ for PmtVisionCritic to pick up
# (rsl_rl constructs the actor first).
_ACTIVE_ACTOR_INNER: VisionTransformerActorCritic | None = None

# The four tensors whose all-zero init caused the ReZero deadlock (D4
# evidence: demo ONNX vision daction = 0.0). Standard Linear init =
# kaiming_uniform_(a=sqrt(5)) + zeros bias, i.e. nn.Linear.reset_parameters.
_DEAD_HEAD_KEYS = (
    "residual_policy.4.weight",
    "residual_policy.4.bias",
    "intent_modulator.4.weight",
    "intent_modulator.4.bias",
)


def warm_start_pmt(actor: PmtVisionActor, path: str) -> None:
    """Load a flat PMT checkpoint into the shared module and revive zero heads.

    alpha (gate logits) stay 0 - identity start preserved per the paper; only
    the dead branch weights are reinitialized so alpha's gradient becomes
    nonzero. Tensors that are already nonzero (a previously trained run) are
    left untouched, so this is also safe as a no-op check.
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "model_state_dict" in ck:
        sd = ck["model_state_dict"]
    elif isinstance(ck, dict) and "state_dict" in ck:
        sd = ck["state_dict"]
    else:
        sd = ck
    actor.load_state_dict(sd, strict=True)  # bool return - do not unpack

    named = dict(actor.inner.named_parameters())
    revived: list[str] = []
    for key in _DEAD_HEAD_KEYS:
        p = named.get(key)
        if p is None:
            continue
        if torch.count_nonzero(p.detach()) == 0:
            if key.endswith(".weight"):
                nn.init.kaiming_uniform_(p, a=math.sqrt(5))
            else:
                nn.init.zeros_(p)
            revived.append(key)
    print(
        f"[pmt-warm-start] loaded {path} (strict); revived "
        f"{len(revived)}/{len(_DEAD_HEAD_KEYS)} zero head tensors: "
        f"{', '.join(revived) if revived else 'none (already trained)'}; "
        "gates alpha remain 0 (identity start)"
    )
