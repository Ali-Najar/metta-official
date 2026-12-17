
"""Native PyTorch meta-RL baselines implemented in the style of this repo.

These files intentionally do not import reference implementation.  The reference implementation/ECET archive was used
only as an algorithmic reference for model structure and trainer defaults.

Implemented here:
  * RL^2: recurrent policy over (obs, prev_action, prev_reward, prev_done)
  * TrMRL: causal Transformer over the flattened trial sequence
  * ECET: intra-episode Transformer + cross-episode Transformer
  * VariBAD: recurrent variational task encoder + PPO + decoder losses

PEARL, AMAGO, and MAML-PPO are in separate native modules because they use
different training loops.
"""

from __future__ import annotations
# ---- quiet third-party startup noise (must run before JAX/Brax imports) ----
import os
_pointmaze_jax_platform = os.environ.get("POINTMAZE_JAX_PLATFORM")
if _pointmaze_jax_platform:
    os.environ["JAX_PLATFORMS"] = _pointmaze_jax_platform
else:
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
# -------------------------------------------------------------------------

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import gymnasium as gym
import metaworld
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from utils import (
    make_task_vector_env,
    sample_vector_env_tasks,
    reset_vector_env_indices,
    make_single_task_sampler_env,
    MetaWorldTaskSamplerEnv,
    RunningMeanStd,
    RewardNormalizer,
    ClassRewardNormalizer,
    compute_gae,
    get_agent_input,
    get_success_array,
    sample_tanh_squashed_action,
    PointMazeTaskSamplerEnv,
    build_pointmaze_suite,
    is_pointmaze_task_set,
    get_episode_done_array,
)
from metatest_utils import append_eval_rows, finalize_eval_args, make_eval_assignment, summarize_adaptation_curve


def add_pointmaze_args(parser):
    """PointMaze options shared by native/reference baselines."""
    if hasattr(argparse, "BooleanOptionalAction"):
        parser.add_argument(
            "--pointmaze_include_goal",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="For custom PointMaze, keep the goal position in observations. Use --no-pointmaze_include_goal to hide it.",
        )
    else:
        parser.add_argument("--pointmaze_include_goal", dest="pointmaze_include_goal", action="store_true", default=True)
        parser.add_argument("--no-pointmaze_include_goal", dest="pointmaze_include_goal", action="store_false")
    parser.add_argument("--pointmaze_train_tasks", type=int, default=50)
    parser.add_argument("--pointmaze_test_tasks", type=int, default=50)
    parser.add_argument("--pointmaze_task_seed", type=int, default=0)
    parser.add_argument("--pointmaze_pos_layout", type=str, default="rooms9", choices=["rooms9", "open9", "cross9"])
    parser.add_argument("--pointmaze_wall_train_layouts", type=str, default="four_rooms_a,four_rooms_b,bottleneck_a,ladder_a,umaze_a")
    parser.add_argument("--pointmaze_wall_test_layouts", type=str, default="pillars_a")
    parser.add_argument("--pointmaze_plusplus", action="store_true")
    parser.add_argument("--pointmaze_min_path_len", type=int, default=5)
    parser.add_argument("--pointmaze_goals_per_start", type=int, default=5)
    parser.add_argument("--pointmaze_reward_type", type=str, default="sparse", choices=["sparse", "dense"])
    parser.add_argument("--pointmaze_success_mode", type=str, default="terminate", choices=["terminate", "continue"])
    parser.add_argument("--pointmaze_success_threshold", type=float, default=0.5)
    parser.add_argument("--pointmaze_start_goal_noise", type=float, default=0.25)
    parser.add_argument("--pointmaze_action_scale", type=float, default=1.0)
    parser.add_argument("--pointmaze_backend", type=str, default="numpy", choices=["numpy", "mjx"],
                        help="PointMaze backend. Default 'numpy' avoids JAX/Brax/MJX compilation and warp warnings; use 'mjx' for the Brax/MJX physics backend.")
    return parser



def parse_hidden_sizes(value):
    if value is None:
        return ()
    if isinstance(value, (tuple, list)):
        return tuple(int(x) for x in value)
    value = str(value).strip().lower()
    if value in ["", "0", "none", "linear", "[]", "()"]:
        return ()
    return tuple(int(x.strip()) for x in value.split(",") if x.strip())


def parse_int_list(value):
    if value is None:
        return None
    value = str(value).strip().lower()
    if value in ["", "none", "0"]:
        return None
    return tuple(int(x.strip()) for x in value.split(",") if x.strip())


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _json_safe(value):
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def make_run_dir(args, prefix: str):
    if args.run_name:
        base_name = args.run_name
    else:
        base_name = f"{prefix}_{args.task_set}_{args.env_name}_tl{args.trial_length}_seed{args.seed}"
    os.makedirs(args.run_root, exist_ok=True)
    run_idx = 0
    while True:
        run_dir = os.path.join(args.run_root, f"{base_name}_run{run_idx:03d}")
        if not os.path.exists(run_dir):
            os.makedirs(run_dir, exist_ok=False)
            break
        run_idx += 1
    config = {k: _json_safe(v) for k, v in vars(args).items()}
    config["run_index"] = run_idx
    config["run_dir"] = run_dir
    config["created_at"] = datetime.now().isoformat(timespec="seconds")
    config["command"] = " ".join(sys.argv)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2, sort_keys=True)
    return run_dir


def should_mask_goal(args_or_task_set):
    task_set = args_or_task_set if isinstance(args_or_task_set, str) else args_or_task_set.task_set
    return task_set == "ML1"


def build_metaworld(args):
    if is_pointmaze_task_set(args.task_set):
        return build_pointmaze_suite(args)
    if args.task_set == "ML10":
        return metaworld.ML10()
    if args.task_set == "ML45":
        return metaworld.ML45()
    if args.task_set == "ML1":
        return metaworld.ML1(args.env_name)
    raise ValueError(
        f"Expected ML1/ML10/ML45/POINTMAZE/POINTMAZE_POS/POINTMAZE_WALLS, got {args.task_set!r}"
    )


def make_sampler_env(
    classes,
    tasks,
    seed,
    mask_goal=True,
    max_episode_steps=None,
    pointmaze_include_goal=True,
    pointmaze_success_threshold=0.5,
    pointmaze_start_goal_noise=0.25,
    pointmaze_reward_type="sparse",
    pointmaze_success_mode="terminate",
):
    def thunk():
        if tasks is not None and len(tasks) > 0 and getattr(tasks[0], "is_pointmaze_task", False):
            return PointMazeTaskSamplerEnv(
                classes=classes,
                tasks=tasks,
                seed=seed,
                max_episode_steps=max_episode_steps,
                include_goal=pointmaze_include_goal,
                success_threshold=pointmaze_success_threshold,
                start_goal_noise=pointmaze_start_goal_noise,
                reward_type=pointmaze_reward_type,
                success_mode=pointmaze_success_mode,
            )
        return MetaWorldTaskSamplerEnv(classes, tasks, seed=seed, mask_goal=mask_goal)
    return thunk


def make_balanced_class_assignment(class_names, num_envs, rng):
    class_names = list(class_names)
    base = num_envs // len(class_names)
    rem = num_envs % len(class_names)
    assigned = []
    for name in class_names:
        assigned.extend([name] * base)
    if rem > 0:
        assigned.extend(rng.choice(class_names, size=rem, replace=False).tolist())
    rng.shuffle(assigned)
    return assigned


def maybe_update_rms_masked(obs_normalizer, x, valid_mask=None):
    if valid_mask is None:
        obs_normalizer.update(x)
        return
    valid_mask = np.asarray(valid_mask, dtype=bool)
    if valid_mask.any():
        obs_normalizer.update(x[valid_mask])


def compute_input_dim(obs_dim, action_dim, agent_mode):
    if agent_mode == "agent_v1":
        return obs_dim
    if agent_mode == "agent_v2":
        return obs_dim + action_dim + 1
    if agent_mode == "agent_rl2":
        return obs_dim + action_dim + 2
    raise ValueError(agent_mode)


class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_sizes=(64, 64), activation=nn.Tanh):
        super().__init__()
        layers = []
        last = input_dim
        for h in hidden_sizes:
            linear = nn.Linear(last, h)
            nn.init.orthogonal_(linear.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(linear.bias)
            layers += [linear, activation()]
            last = h
        out = nn.Linear(last, output_dim)
        nn.init.orthogonal_(out.weight, gain=1.0)
        nn.init.zeros_(out.bias)
        layers.append(out)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class GaussianHead(nn.Module):
    def __init__(self, input_dim, action_dim, hidden_sizes=(64, 64), init_std=1.0, min_std=1e-6, max_std=None):
        super().__init__()
        self.mean = MLP(input_dim, action_dim, hidden_sizes)
        self.log_std = nn.Parameter(torch.ones(action_dim) * math.log(init_std))
        self.min_std = min_std
        self.max_std = max_std
        # PPO-style final mean init.
        for layer in reversed(self.mean.net):
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=0.01)
                nn.init.zeros_(layer.bias)
                break

    def forward(self, x):
        mean = self.mean(x)
        std = torch.exp(self.log_std)
        if self.min_std is not None:
            std = torch.clamp(std, min=self.min_std)
        if self.max_std is not None:
            std = torch.clamp(std, max=self.max_std)
        log_std = torch.log(std).expand_as(mean)
        return mean, log_std

    def std(self):
        std = torch.exp(self.log_std)
        if self.min_std is not None:
            std = torch.clamp(std, min=self.min_std)
        if self.max_std is not None:
            std = torch.clamp(std, max=self.max_std)
        return std


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=10000, dropout=0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        # x: (B,T,H)
        return self.dropout(x + self.pe[:, : x.shape[1], :])


def causal_mask(T, device):
    return torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)


def log_prob_from_raw_action(mean, log_std, raw_action, squash_actions=False, eps=1e-6, action_scale=1.0):
    std = log_std.exp()
    normal = torch.distributions.Normal(mean, std)
    if squash_actions:
        squashed = torch.tanh(raw_action)
        lp = normal.log_prob(raw_action) - torch.log(action_scale * (1.0 - squashed.pow(2)) + eps)
        return lp.sum(dim=-1)
    return normal.log_prob(raw_action).sum(dim=-1)


@dataclass
class PolicyBatchOutput:
    mean: torch.Tensor
    log_std: torch.Tensor
    value: torch.Tensor
    aux_loss: torch.Tensor | float = 0.0
    latent_mean: Optional[torch.Tensor] = None
    latent_logvar: Optional[torch.Tensor] = None


class NativeActorCritic(nn.Module):
    """Interface for native on-policy meta-RL actor critics."""
    def policy_std(self):
        return self.actor.std()


class RL2ActorCritic(NativeActorCritic):
    def __init__(self, input_dim, obs_dim, action_dim, hidden_size=128, policy_hidden_sizes=(64, 64), value_hidden_sizes=(64, 64), use_state_proj=True, init_std=1.0, min_std=0.1, max_std=1.5):
        super().__init__()
        self.input_dim = input_dim
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_size = hidden_size
        self.use_state_proj = use_state_proj
        self.input_proj = nn.Linear(input_dim, hidden_size)
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.state_proj = nn.Linear(obs_dim, hidden_size, bias=False) if use_state_proj else None
        head_in = hidden_size * 2 if use_state_proj else hidden_size
        self.actor = GaussianHead(head_in, action_dim, policy_hidden_sizes, init_std, min_std, max_std)
        self.critic = MLP(head_in, 1, value_hidden_sizes)
        for m in [self.input_proj, self.state_proj] if self.state_proj is not None else [self.input_proj]:
            nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def _head_input(self, h, obs):
        if self.use_state_proj:
            return torch.cat([h, self.state_proj(obs)], dim=-1)
        return h

    def init_rollout_state(self, B, device):
        return torch.zeros(1, B, self.hidden_size, device=device)

    def act_step(self, token, obs, state, **kwargs):
        x = torch.tanh(self.input_proj(token[:, None, :]))
        out, new_state = self.gru(x, state)
        h = out[:, -1, :]
        head = self._head_input(h, obs)
        mean, log_std = self.actor(head)
        value = self.critic(head).squeeze(-1)
        return mean, log_std, value, new_state

    def forward_trial(self, tokens, obs, **kwargs):
        B, E, T, D = tokens.shape
        x = torch.tanh(self.input_proj(tokens.reshape(B, E * T, D)))
        out, _ = self.gru(x)
        h = out.reshape(B, E, T, self.hidden_size)
        head = self._head_input(h, obs)
        mean, log_std = self.actor(head)
        value = self.critic(head).squeeze(-1)
        return PolicyBatchOutput(mean, log_std, value)


class TrMRLActorCritic(NativeActorCritic):
    """Causal Transformer over the flattened trial sequence."""
    def __init__(self, input_dim, obs_dim, action_dim, hidden_size=128, num_layers=4, nhead=4, dropout=0.0, policy_hidden_sizes=(64, 64), value_hidden_sizes=(64, 64), use_state_proj=True, init_std=1.0, min_std=0.1, max_std=1.5):
        super().__init__()
        self.input_dim = input_dim
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_size = hidden_size
        self.use_state_proj = use_state_proj
        self.input_proj = nn.Linear(input_dim, hidden_size, bias=False)
        self.pos = SinusoidalPositionalEncoding(hidden_size, max_len=20000, dropout=dropout)
        layer = nn.TransformerEncoderLayer(d_model=hidden_size, nhead=nhead, dim_feedforward=hidden_size * 4, dropout=dropout, activation="relu", batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.state_proj = nn.Linear(obs_dim, hidden_size, bias=False) if use_state_proj else None
        head_in = hidden_size * 2 if use_state_proj else hidden_size
        self.actor = GaussianHead(head_in, action_dim, policy_hidden_sizes, init_std, min_std, max_std)
        self.critic = MLP(head_in, 1, value_hidden_sizes)

    def _head_input(self, h, obs):
        if self.use_state_proj:
            return torch.cat([h, self.state_proj(obs)], dim=-1)
        return h

    def init_rollout_state(self, B, device):
        return {"tokens": [], "obs": []}

    def act_step(self, token, obs, state, **kwargs):
        state["tokens"].append(token)
        state["obs"].append(obs)
        seq = torch.stack(state["tokens"], dim=1)
        x = self.pos(torch.tanh(self.input_proj(seq)))
        mask = causal_mask(x.shape[1], x.device)
        h_all = self.transformer(x, mask=mask)
        h = h_all[:, -1, :]
        head = self._head_input(h, obs)
        mean, log_std = self.actor(head)
        value = self.critic(head).squeeze(-1)
        return mean, log_std, value, state

    def forward_trial(self, tokens, obs, **kwargs):
        B, E, T, D = tokens.shape
        L = E * T
        x = torch.tanh(self.input_proj(tokens.reshape(B, L, D)))
        x = self.pos(x)
        h = self.transformer(x, mask=causal_mask(L, x.device)).reshape(B, E, T, self.hidden_size)
        head = self._head_input(h, obs)
        mean, log_std = self.actor(head)
        value = self.critic(head).squeeze(-1)
        return PolicyBatchOutput(mean, log_std, value)


class ECETActorCritic(NativeActorCritic):
    """Native ECET-style policy: IET per episode, CET over episode embeddings.

    This mirrors the reference implementation ECET policy structure: an intra-episode Transformer
    encodes each episode/working-memory sequence, and a cross-episode
    Transformer attends over previous episode summaries plus the current token.
    """
    def __init__(self, input_dim, obs_dim, action_dim, hidden_size=128, iet_layers=2, cet_layers=2, nhead=4, dropout=0.0, policy_hidden_sizes=(64, 64), value_hidden_sizes=(64, 64), use_state_proj=True, init_std=1.0, min_std=0.1, max_std=1.5):
        super().__init__()
        self.input_dim = input_dim
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_size = hidden_size
        self.use_state_proj = use_state_proj
        self.phi = nn.Linear(input_dim, hidden_size, bias=False)
        self.phi_state = nn.Linear(obs_dim, hidden_size, bias=False) if use_state_proj else None
        self.episode_pos = SinusoidalPositionalEncoding(hidden_size, max_len=20000, dropout=dropout)
        iet_layer = nn.TransformerEncoderLayer(d_model=hidden_size, nhead=nhead, dim_feedforward=hidden_size * 4, dropout=dropout, activation="relu", batch_first=True)
        cet_layer = nn.TransformerEncoderLayer(d_model=hidden_size, nhead=nhead, dim_feedforward=hidden_size * 4, dropout=dropout, activation="relu", batch_first=True)
        self.iet = nn.TransformerEncoder(iet_layer, num_layers=iet_layers)
        self.cet = nn.TransformerEncoder(cet_layer, num_layers=cet_layers)
        head_in = hidden_size * 2 if use_state_proj else hidden_size
        self.actor = GaussianHead(head_in, action_dim, policy_hidden_sizes, init_std, min_std, max_std)
        self.critic = MLP(head_in, 1, value_hidden_sizes)

    def _head_input(self, z, obs):
        if self.use_state_proj:
            return torch.cat([z, self.phi_state(obs)], dim=-1)
        return z

    def _iet(self, episode_tokens):
        B, T, D = episode_tokens.shape
        x = self.episode_pos(torch.tanh(self.phi(episode_tokens)))
        return self.iet(x, mask=causal_mask(T, x.device))

    def _cross_episode(self, h_ep):
        # h_ep: (B,E,T,H) from IET
        B, E, T, H = h_ep.shape
        finals = h_ep[:, :, -1, :]
        outputs = []
        for ep in range(E):
            cur = h_ep[:, ep, :, :]
            if ep == 0:
                outputs.append(cur)
                continue
            prev = finals[:, :ep, :]
            prev_flat = prev[:, None, :, :].expand(B, T, ep, H).reshape(B * T, ep, H)
            cur_flat = cur.reshape(B * T, 1, H)
            seq = torch.cat([prev_flat, cur_flat], dim=1)
            # No causal mask: future episode tokens are not present.
            out = self.cet(seq)[:, -1, :].reshape(B, T, H)
            outputs.append(out)
        return torch.stack(outputs, dim=1)

    def init_rollout_state(self, B, device):
        return {"tokens_by_episode": [], "current_tokens": []}

    def act_step(self, token, obs, state, episode_idx=None, **kwargs):
        # Close/open episodes are handled by the trainer through episode_idx.
        if episode_idx is None:
            episode_idx = 0
        while len(state["tokens_by_episode"]) < episode_idx:
            state["tokens_by_episode"].append(torch.stack(state["current_tokens"], dim=1) if state["current_tokens"] else None)
            state["current_tokens"] = []
        state["current_tokens"].append(token)
        episodes = []
        for ep_tokens in state["tokens_by_episode"]:
            if ep_tokens is not None:
                episodes.append(ep_tokens)
        episodes.append(torch.stack(state["current_tokens"], dim=1))
        # Encode previous episodes and current prefix. Previous episodes may have
        # full length, current prefix shorter; run IET separately and take finals.
        finals = []
        for ep_tokens in episodes[:-1]:
            finals.append(self._iet(ep_tokens)[:, -1, :])
        h_cur_all = self._iet(episodes[-1])
        h_cur = h_cur_all[:, -1, :]
        if finals:
            prev = torch.stack(finals, dim=1)
            seq = torch.cat([prev, h_cur[:, None, :]], dim=1)
            z = self.cet(seq)[:, -1, :]
        else:
            z = h_cur
        head = self._head_input(z, obs)
        mean, log_std = self.actor(head)
        value = self.critic(head).squeeze(-1)
        return mean, log_std, value, state

    def end_episode(self, state):
        if state["current_tokens"]:
            state["tokens_by_episode"].append(torch.stack(state["current_tokens"], dim=1))
            state["current_tokens"] = []

    def forward_trial(self, tokens, obs, **kwargs):
        B, E, T, D = tokens.shape
        x = tokens.reshape(B * E, T, D)
        h = self._iet(x).reshape(B, E, T, self.hidden_size)
        z = self._cross_episode(h)
        head = self._head_input(z, obs)
        mean, log_std = self.actor(head)
        value = self.critic(head).squeeze(-1)
        return PolicyBatchOutput(mean, log_std, value)


class VariBADActorCritic(NativeActorCritic):
    """VariBAD-style PPO agent with a sequential variational belief state.

    This version follows the core VariBAD factorization more closely than the
    first compact baseline: q_phi(z_t | c_{<=t}) is produced by a recurrent
    encoder, the KL is taken against a learned prior p_phi(z_t | c_{<t}), and
    reward / transition / termination decoders are trained from
    (s_t, a_t, z_t) -> (r_t, s_{t+1}, d_t).  The policy and value function are
    conditioned on the sampled task belief z_t.
    """
    def __init__(self, input_dim, obs_dim, action_dim, hidden_size=128, latent_dim=16, encoder_layers=1, policy_hidden_sizes=(64, 64), value_hidden_sizes=(64, 64), init_std=1.0, min_std=0.1, max_std=1.5, decoder_coef=1.0, kl_coef=0.01):
        super().__init__()
        self.input_dim = input_dim
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_size = hidden_size
        self.latent_dim = latent_dim
        self.decoder_coef = decoder_coef
        self.kl_coef = kl_coef

        self.encoder_in = nn.Linear(input_dim, hidden_size)
        self.encoder = nn.GRU(hidden_size, hidden_size, encoder_layers, batch_first=True)
        self.post_mean = nn.Linear(hidden_size, latent_dim)
        self.post_logvar = nn.Linear(hidden_size, latent_dim)
        self.prior_mean = nn.Linear(hidden_size, latent_dim)
        self.prior_logvar = nn.Linear(hidden_size, latent_dim)

        actor_in = obs_dim + latent_dim
        self.actor = GaussianHead(actor_in, action_dim, policy_hidden_sizes, init_std, min_std, max_std)
        self.critic = MLP(actor_in, 1, value_hidden_sizes)

        dec_in = obs_dim + action_dim + latent_dim
        self.reward_decoder = MLP(dec_in, 1, (hidden_size, hidden_size), activation=nn.ReLU)
        self.obs_decoder = MLP(dec_in, obs_dim, (hidden_size, hidden_size), activation=nn.ReLU)
        self.done_decoder = MLP(dec_in, 1, (hidden_size, hidden_size), activation=nn.ReLU)

    def _posterior(self, h, sample=False):
        mu = self.post_mean(h)
        logvar = torch.clamp(self.post_logvar(h), -10.0, 4.0)
        if sample and self.training:
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        else:
            z = mu
        return z, mu, logvar

    def _prior_from_prev_h(self, h):
        # Prior for t=0 is standard normal.  For t>0, condition on previous
        # encoder hidden state, p(z_t | c_{<t}).
        B, L, H = h.shape
        zero_h = torch.zeros(B, 1, H, device=h.device, dtype=h.dtype)
        prev_h = torch.cat([zero_h, h[:, :-1, :]], dim=1)
        mu = self.prior_mean(prev_h)
        logvar = torch.clamp(self.prior_logvar(prev_h), -10.0, 4.0)
        mu[:, 0, :] = 0.0
        logvar[:, 0, :] = 0.0
        return mu, logvar

    @staticmethod
    def _kl_diag_gaussians(q_mu, q_logvar, p_mu, p_logvar):
        # KL(q||p) for diagonal Gaussians, summed over latent dimension.
        return 0.5 * (
            p_logvar - q_logvar
            + (q_logvar.exp() + (q_mu - p_mu).pow(2)) / (p_logvar.exp() + 1e-8)
            - 1.0
        ).sum(dim=-1)

    def init_rollout_state(self, B, device):
        return torch.zeros(1, B, self.hidden_size, device=device)

    def act_step(self, token, obs, state, **kwargs):
        x = torch.tanh(self.encoder_in(token[:, None, :]))
        out, new_state = self.encoder(x, state)
        z, _, _ = self._posterior(out[:, -1, :], sample=False)
        head = torch.cat([obs, z], dim=-1)
        mean, log_std = self.actor(head)
        value = self.critic(head).squeeze(-1)
        return mean, log_std, value, new_state

    def forward_trial(self, tokens, obs, **kwargs):
        B, E, T, D = tokens.shape
        L = E * T
        tokens_flat = tokens.reshape(B, L, D)
        obs_flat = obs.reshape(B, L, self.obs_dim)
        x = torch.tanh(self.encoder_in(tokens_flat))
        h, _ = self.encoder(x)
        # Use the posterior mean for PPO log-prob/value recomputation so
        # the policy distribution matches rollout-time act_step(), which also
        # uses the deterministic belief.  The KL/decoder losses still train
        # the variational posterior parameters.
        z, q_mu, q_logvar = self._posterior(h, sample=False)
        p_mu, p_logvar = self._prior_from_prev_h(h)
        head = torch.cat([obs_flat, z], dim=-1)
        mean, log_std = self.actor(head)
        value = self.critic(head).squeeze(-1)
        aux = self._aux_loss(obs_flat, z, q_mu, q_logvar, p_mu, p_logvar, **kwargs)
        return PolicyBatchOutput(
            mean.reshape(B, E, T, -1),
            log_std.reshape(B, E, T, -1),
            value.reshape(B, E, T),
            aux_loss=aux,
            latent_mean=q_mu,
            latent_logvar=q_logvar,
        )

    def _aux_loss(self, obs_flat, z, q_mu, q_logvar, p_mu, p_logvar, **kwargs):
        B, L, _ = obs_flat.shape
        device = obs_flat.device
        actions = kwargs.get("env_actions", None)
        if actions is None:
            actions = kwargs.get("actions", None)
        rewards = kwargs.get("rewards", None)
        next_obs = kwargs.get("next_obs", None)
        dones = kwargs.get("dones", None)
        valid = kwargs.get("valid", None)

        if actions is None:
            actions_flat = torch.zeros(B, L, self.action_dim, device=device)
        else:
            actions_flat = actions.reshape(B, L, self.action_dim)
        if rewards is None:
            rewards_flat = torch.zeros(B, L, device=device)
        else:
            rewards_flat = rewards.reshape(B, L)
        if next_obs is None:
            next_obs_flat = torch.roll(obs_flat, shifts=-1, dims=1)
        else:
            next_obs_flat = next_obs.reshape(B, L, self.obs_dim)
        if dones is None:
            dones_flat = torch.zeros(B, L, device=device)
        else:
            dones_flat = dones.reshape(B, L)
        if valid is None:
            valid_flat = torch.ones(B, L, dtype=torch.bool, device=device)
        else:
            valid_flat = valid.reshape(B, L).bool()

        dec_in = torch.cat([obs_flat, actions_flat, z], dim=-1)
        rew_pred = self.reward_decoder(dec_in).squeeze(-1)
        obs_pred = self.obs_decoder(dec_in)
        done_logits = self.done_decoder(dec_in).squeeze(-1)

        if valid_flat.any():
            rew_loss = F.mse_loss(rew_pred[valid_flat], rewards_flat[valid_flat])
            obs_loss = F.mse_loss(obs_pred[valid_flat], next_obs_flat[valid_flat])
            done_loss = F.binary_cross_entropy_with_logits(done_logits[valid_flat], dones_flat[valid_flat])
            kl_per_t = self._kl_diag_gaussians(q_mu, q_logvar, p_mu, p_logvar)
            kl = kl_per_t[valid_flat].mean()
        else:
            rew_loss = obs_loss = done_loss = kl = torch.zeros((), device=device)
        return self.decoder_coef * (rew_loss + obs_loss + 0.1 * done_loss) + self.kl_coef * kl


def make_native_policy(algo, args, obs_dim, action_dim, input_dim, device):
    common = dict(
        input_dim=input_dim,
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_size=args.hidden_size,
        policy_hidden_sizes=args.policy_hidden_sizes,
        value_hidden_sizes=args.value_hidden_sizes,
        init_std=args.init_std,
        min_std=args.min_std,
        max_std=args.max_std,
    )
    if algo == "rl2":
        model = RL2ActorCritic(use_state_proj=args.use_state_proj, **common)
    elif algo == "trmrl":
        model = TrMRLActorCritic(num_layers=args.transformer_layers, nhead=args.transformer_heads, dropout=args.dropout, use_state_proj=args.use_state_proj, **common)
    elif algo == "ecet":
        model = ECETActorCritic(iet_layers=args.iet_layers, cet_layers=args.cet_layers, nhead=args.transformer_heads, dropout=args.dropout, use_state_proj=args.use_state_proj, **common)
    elif algo == "varibad":
        model = VariBADActorCritic(latent_dim=args.latent_dim, decoder_coef=args.decoder_coef, kl_coef=args.kl_coef, **common)
    else:
        raise ValueError(algo)
    return model.to(device)


def add_native_onpolicy_args(parser=None, default_algo="rl2"):
    if parser is None:
        parser = argparse.ArgumentParser()
    parser.add_argument("--algo", default=default_algo, choices=["rl2", "trmrl", "ecet", "varibad"])
    parser.add_argument("--task_set", type=str, default="ML10", choices=["ML1", "ML10", "ML45", "POINTMAZE", "POINTMAZE_POS", "POINTMAZE_WALLS"])
    parser.add_argument("--env_name", type=str, default="push-v3")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--num_envs", type=int, default=50)
    parser.add_argument("--num_env_workers", type=int, default=0, help="Use N subprocess workers for training env stepping; 0/1 keeps SyncVectorEnv, -1 auto.")
    parser.add_argument("--eval_num_env_workers", type=int, default=0, help="Use N subprocess workers for evaluation env stepping; 0/1 keeps SyncVectorEnv, -1 auto.")
    parser.add_argument("--env_start_method", type=str, default="fork", choices=["fork", "spawn", "forkserver"], help="Multiprocessing start method for subprocess vector envs.")
    parser.add_argument("--trial_length", type=int, default=5)
    parser.add_argument("--rollout_steps", type=int, default=500)
    parser.add_argument("--random_task_sample", action="store_true")
    parser.add_argument("--agent_mode", type=str, default="agent_rl2", choices=["agent_v1", "agent_v2", "agent_rl2"])
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--policy_hidden_sizes", type=parse_hidden_sizes, default=(64, 64))
    parser.add_argument("--value_hidden_sizes", type=parse_hidden_sizes, default=(64, 64))
    parser.add_argument("--no_state_proj", action="store_false", dest="use_state_proj")
    parser.set_defaults(use_state_proj=True)
    parser.add_argument("--transformer_layers", type=int, default=4)
    parser.add_argument("--transformer_heads", type=int, default=4)
    parser.add_argument("--iet_layers", type=int, default=2)
    parser.add_argument("--cet_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--latent_dim", type=int, default=16)
    parser.add_argument("--decoder_coef", type=float, default=1.0)
    parser.add_argument("--kl_coef", type=float, default=0.01)
    parser.add_argument("--num_updates", type=int, default=400)
    parser.add_argument("--ppo_epochs", type=int, default=10)
    parser.add_argument("--ppo_minibatch_envs", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--clip_epsilon", type=float, default=0.2)
    parser.add_argument("--ent_coef", type=float, default=0.0)
    parser.add_argument("--vf_coef", type=float, default=0.5)
    parser.add_argument("--max_grad_norm", type=float, default=10.0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--normalize_advantage_by_class", action="store_true")
    parser.add_argument("--normalize_reward_by_class", action="store_true")
    parser.add_argument("--min_std", type=float, default=0.1)
    parser.add_argument("--max_std", type=float, default=1.5)
    parser.add_argument("--init_std", type=float, default=0.5)
    parser.add_argument("--squash_actions", action="store_true")
    parser.add_argument("--squash_logprob_eps", type=float, default=1e-6)
    parser.add_argument("--action_scale", type=float, default=1.0)
    parser.add_argument("--eval_interval", type=int, default=10)
    parser.add_argument("--eval_num_tasks", type=int, default=25)
    parser.add_argument("--eval_num_trials", type=int, default=1)
    parser.add_argument("--eval_trial_length", type=int, default=5)
    parser.add_argument("--eval_report_lengths", type=parse_int_list, default=(5,))
    parser.add_argument("--eval_stochastic", action="store_true", help="Sample actions during meta-testing instead of using the policy mean.")
    parser.add_argument("--run_root", type=str, default="native_outputs")
    parser.add_argument("--run_name", type=str, default="")
    add_pointmaze_args(parser)
    return parser


def normalize_advantages(adv, valid, task_ids=None, by_class=False):
    adv = adv.clone()
    valid_bool = valid.bool()
    if by_class and task_ids is not None:
        out = torch.zeros_like(adv)
        for tid in torch.unique(task_ids):
            mask = valid_bool & (task_ids == tid)[:, None, None]
            if mask.sum() == 0:
                continue
            vals = adv[mask]
            out[mask] = (vals - vals.mean()) / (vals.std(unbiased=False) + 1e-8)
        return out
    vals = adv[valid_bool]
    return torch.where(valid_bool, (adv - vals.mean()) / (vals.std(unbiased=False) + 1e-8), torch.zeros_like(adv))


def ppo_update_native(model, optimizer, rollouts, args, device):
    # Backward-compatible tuple parsing. Newer native trainers may append
    # b_env_actions and b_next_states so methods such as VariBAD can train
    # reward/transition decoders from the actual executed action.
    if len(rollouts) == 8:
        b_inputs, b_states, b_actions, b_logprobs, b_adv, b_returns, b_valid, b_task_ids = rollouts
        b_env_actions = b_actions
        b_next_states = None
        b_rewards_for_aux = None
        b_dones_for_aux = None
    else:
        (
            b_inputs,
            b_states,
            b_actions,
            b_logprobs,
            b_adv,
            b_returns,
            b_valid,
            b_task_ids,
            b_env_actions,
            b_next_states,
            b_rewards_for_aux,
            b_dones_for_aux,
        ) = rollouts
    B = b_inputs.shape[0]
    adv_norm = normalize_advantages(b_adv, b_valid, b_task_ids, args.normalize_advantage_by_class)
    env_indices = np.arange(B)
    losses = []
    plosses = []
    vlosses = []
    ents = []
    for _ in range(args.ppo_epochs):
        np.random.shuffle(env_indices)
        for start in range(0, B, args.ppo_minibatch_envs):
            idx = torch.as_tensor(env_indices[start : start + args.ppo_minibatch_envs], device=device, dtype=torch.long)
            out = model.forward_trial(
                b_inputs[idx],
                b_states[idx],
                actions=b_actions[idx],
                env_actions=b_env_actions[idx],
                rewards=b_rewards_for_aux[idx] if b_rewards_for_aux is not None else None,
                dones=b_dones_for_aux[idx] if b_dones_for_aux is not None else None,
                next_obs=b_next_states[idx] if b_next_states is not None else None,
                valid=b_valid[idx],
            )
            mean, log_std, values = out.mean, out.log_std, out.value
            new_logprob = log_prob_from_raw_action(
                mean,
                log_std,
                b_actions[idx],
                squash_actions=args.squash_actions,
                eps=args.squash_logprob_eps,
                action_scale=args.action_scale,
            )
            entropy = torch.distributions.Normal(mean, log_std.exp()).entropy().sum(dim=-1)
            ratio = torch.exp(new_logprob - b_logprobs[idx])
            adv = adv_norm[idx]
            valid = b_valid[idx].bool()
            pg1 = ratio * adv
            pg2 = torch.clamp(ratio, 1.0 - args.clip_epsilon, 1.0 + args.clip_epsilon) * adv
            policy_loss = -(torch.min(pg1, pg2)[valid]).mean()
            value_loss = F.mse_loss(values[valid], b_returns[idx][valid])
            entropy_loss = entropy[valid].mean()
            aux_loss = out.aux_loss if torch.is_tensor(out.aux_loss) else torch.tensor(float(out.aux_loss), device=device)
            loss = policy_loss + args.vf_coef * value_loss - args.ent_coef * entropy_loss + aux_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            plosses.append(float(policy_loss.detach().cpu()))
            vlosses.append(float(value_loss.detach().cpu()))
            ents.append(float(entropy_loss.detach().cpu()))
    return np.mean(losses), np.mean(plosses), np.mean(vlosses), np.mean(ents)


@torch.no_grad()
def evaluate_native(model, meta_learning, obs_normalizer, args, device):
    """Held-out meta-testing for native on-policy/meta-memory methods.

    This follows the TTT trainer's evaluation shape: run a max-length trial on
    unseen Meta-World test tasks, print a per-episode adaptation curve, and
    summarize configurable prefixes. The adaptation mechanism is whatever the
    model implements in its rollout state (RL2 hidden state, Transformer memory,
    ECET episode memory, or VariBAD belief state); no optimizer updates are done.
    """
    finalize_eval_args(args, train_trial_attr="trial_length")
    classes = meta_learning.test_classes
    tasks = meta_learning.test_tasks
    n = int(args.eval_num_tasks)
    E = int(args.eval_trial_length)
    envs = make_task_vector_env(
        classes,
        tasks,
        num_envs=n,
        base_seed=args.seed + 10000,
        mask_goal=should_mask_goal(args),
        args=args,
        eval_env=True,
        max_episode_steps=args.rollout_steps,
    )
    action_dim = envs.single_action_space.shape[0]
    eval_class_names = list(classes.keys())
    if (not is_pointmaze_task_set(args.task_set)) and n < len(eval_class_names):
        print(
            f"[{args.algo}] warning: eval_num_tasks={n} is smaller than number of test classes={len(eval_class_names)}; "
            "some test classes will not appear in each eval round."
        )
    returns = np.zeros((args.eval_num_trials, n, E), dtype=np.float32)
    successes = np.zeros((args.eval_num_trials, n, E), dtype=bool)
    assigned_by_round = []
    rng = np.random.default_rng(args.seed + 424242)
    try:
        model.eval()
        for eval_round in range(args.eval_num_trials):
            assigned = make_eval_assignment(eval_class_names, n, rng)
            assigned_by_round.append(assigned)
            assigned = sample_vector_env_tasks(envs, assigned)
            raw_obs, _ = envs.reset()
            obs = obs_normalizer.normalize(raw_obs)
            prev_action = np.zeros((n, action_dim), dtype=np.float32)
            prev_reward = np.zeros((n, 1), dtype=np.float32)
            prev_done = np.zeros((n, 1), dtype=np.float32)
            state = model.init_rollout_state(n, device)
            for ep in range(E):
                ep_ret = np.zeros(n, dtype=np.float32)
                ep_succ = np.zeros(n, dtype=bool)
                for _ in range(args.rollout_steps):
                    token = get_agent_input(obs, prev_action, prev_reward, prev_done, args.agent_mode)
                    token_t = torch.tensor(token, dtype=torch.float32, device=device)
                    obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
                    mean, log_std, value, state = model.act_step(token_t, obs_t, state, episode_idx=ep)
                    if args.eval_stochastic:
                        dist = torch.distributions.Normal(mean, log_std.exp())
                        raw_action = dist.sample()
                    else:
                        raw_action = mean
                    if args.squash_actions:
                        action_np = (args.action_scale * torch.tanh(raw_action)).cpu().numpy().astype(np.float32)
                    else:
                        action_np = raw_action.cpu().numpy().astype(np.float32)
                    next_obs_raw, reward, terminated, truncated, info = envs.step(action_np)
                    done = get_episode_done_array(info, terminated, truncated, n)
                    ep_ret += reward
                    ep_succ = np.logical_or(ep_succ, get_success_array(info, n))
                    prev_action = action_np
                    prev_reward = reward[:, None]
                    prev_done = done[:, None].astype(np.float32)
                    obs = obs_normalizer.normalize(next_obs_raw)
                    if done.all():
                        break
                if hasattr(model, "end_episode"):
                    model.end_episode(state)
                returns[eval_round, :, ep] = ep_ret
                successes[eval_round, :, ep] = ep_succ
                if ep < E - 1:
                    raw_obs, _ = envs.reset()
                    obs = obs_normalizer.normalize(raw_obs)
                    prev_action[:] = 0.0
                    prev_reward[:] = 0.0
                    prev_done[:] = 0.0
        return summarize_adaptation_curve(returns, successes, assigned_by_round, args.eval_report_lengths, method_name=args.algo)
    finally:
        model.train()
        envs.close()


def train_onpolicy_native(algo: str, args):
    args.algo = algo
    finalize_eval_args(args, train_trial_attr="trial_length")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = build_metaworld(args)
    envs = make_task_vector_env(
        meta.train_classes,
        meta.train_tasks,
        num_envs=args.num_envs,
        base_seed=args.seed,
        mask_goal=should_mask_goal(args),
        args=args,
        eval_env=False,
        max_episode_steps=args.rollout_steps,
    )
    train_class_names = list(meta.train_classes.keys())
    task_rng = np.random.default_rng(args.seed + 12345)
    task_to_id = {name: idx for idx, name in enumerate(sorted(train_class_names))}
    obs_dim = envs.single_observation_space.shape[0]
    action_dim = envs.single_action_space.shape[0]
    input_dim = compute_input_dim(obs_dim, action_dim, args.agent_mode)
    obs_norm = RunningMeanStd(shape=(obs_dim,))
    reward_norm = ClassRewardNormalizer(args.gamma) if args.normalize_reward_by_class else RewardNormalizer(args.gamma)
    model = make_native_policy(algo, args, obs_dim, action_dim, input_dim, device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    run_dir = make_run_dir(args, f"native_{algo}")
    metrics_path = os.path.join(run_dir, "metrics.csv")
    eval_task_path = os.path.join(run_dir, "eval_task_metrics.csv")
    eval_keys = []
    for length in args.eval_report_lengths:
        eval_keys += [
            f"eval_len_{length}_trial_return",
            f"eval_len_{length}_final_return",
            f"eval_len_{length}_final_success",
            f"eval_len_{length}_anysuccess",
            f"eval_len_{length}_mean_ep_success",
        ]
    with open(metrics_path, "w", newline="") as f:
        csv.writer(f).writerow(["update", "timestep", "rollout_trial_return", "rollout_final_return", "rollout_final_success", "rollout_anysuccess", *eval_keys, "loss", "policy_loss", "value_loss", "entropy"])
    raw_obs, _ = envs.reset()
    obs_norm.update(raw_obs)
    obs = obs_norm.normalize(raw_obs)
    global_steps = 0
    global_eps = 0
    for update in range(args.num_updates):
        t0 = time.time()
        if args.random_task_sample:
            assigned = sample_vector_env_tasks(envs, None)
        else:
            assigned = make_balanced_class_assignment(train_class_names, args.num_envs, task_rng)
            assigned = sample_vector_env_tasks(envs, assigned)
        raw_obs, _ = envs.reset()
        obs_norm.update(raw_obs)
        obs = obs_norm.normalize(raw_obs)
        B, E, T = args.num_envs, args.trial_length, args.rollout_steps
        b_inputs = torch.zeros((B, E, T, input_dim), device=device)
        b_states = torch.zeros((B, E, T, obs_dim), device=device)
        b_actions = torch.zeros((B, E, T, action_dim), device=device)
        b_env_actions = torch.zeros((B, E, T, action_dim), device=device)
        b_next_states = torch.zeros((B, E, T, obs_dim), device=device)
        b_logp = torch.zeros((B, E, T), device=device)
        b_rewards = torch.zeros((B, E, T), device=device)
        b_raw_rewards = torch.zeros((B, E, T), device=device)
        b_dones = torch.zeros((B, E, T), device=device)
        b_values = torch.zeros((B, E, T), device=device)
        b_valid = torch.zeros((B, E, T), device=device)
        task_ids = torch.tensor([task_to_id[x] for x in assigned], dtype=torch.long, device=device)
        prev_action = np.zeros((B, action_dim), dtype=np.float32)
        prev_reward = np.zeros((B, 1), dtype=np.float32)
        prev_done = np.zeros((B, 1), dtype=np.float32)
        trial_rewards = np.zeros((B, E), dtype=np.float32)
        trial_success = np.zeros((B, E), dtype=bool)
        rollout_state = model.init_rollout_state(B, device)
        for ep in range(E):
            ep_rewards = np.zeros(B, dtype=np.float32)
            ep_succ = np.zeros(B, dtype=bool)
            active = np.ones(B, dtype=bool)
            for step in range(T):
                active_before = active.copy()
                if not active_before.any():
                    break
                token_np = get_agent_input(obs, prev_action, prev_reward, prev_done, args.agent_mode)
                token = torch.tensor(token_np, dtype=torch.float32, device=device)
                obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
                b_inputs[:, ep, step] = token
                b_states[:, ep, step] = obs_t
                with torch.no_grad():
                    mean, log_std, value, rollout_state = model.act_step(token, obs_t, rollout_state, episode_idx=ep)
                    if args.squash_actions:
                        env_action, logp, raw_action = sample_tanh_squashed_action(mean, log_std, eps=args.squash_logprob_eps, action_scale=args.action_scale)
                    else:
                        dist = torch.distributions.Normal(mean, log_std.exp())
                        raw_action = dist.sample()
                        env_action = raw_action
                        logp = dist.log_prob(raw_action).sum(dim=-1)
                action_np = env_action.cpu().numpy().astype(np.float32)
                next_obs_raw, reward, terminated, truncated, info = envs.step(action_np)
                done = get_episode_done_array(info, terminated, truncated, B)
                success = get_success_array(info, B)
                reward = np.asarray(reward, dtype=np.float32)
                storage_reward = np.where(active_before, reward, 0.0).astype(np.float32)
                storage_done = np.where(active_before, done, True).astype(bool)
                valid_mask = active_before.astype(np.float32)
                global_steps += int(active_before.sum())
                if active_before.any():
                    obs_norm.update(next_obs_raw[active_before])
                next_obs_norm = obs_norm.normalize(next_obs_raw)
                if args.normalize_reward_by_class:
                    norm_reward = reward_norm.normalize(storage_reward, storage_done.astype(np.float32), assigned)
                else:
                    norm_reward = reward_norm.normalize(storage_reward, storage_done.astype(np.float32))
                b_actions[:, ep, step] = raw_action
                b_env_actions[:, ep, step] = env_action
                b_next_states[:, ep, step] = torch.tensor(next_obs_norm, device=device, dtype=torch.float32)
                b_logp[:, ep, step] = logp
                b_rewards[:, ep, step] = torch.tensor(norm_reward, device=device, dtype=torch.float32)
                b_raw_rewards[:, ep, step] = torch.tensor(storage_reward, device=device, dtype=torch.float32)
                b_dones[:, ep, step] = torch.tensor(storage_done, device=device, dtype=torch.float32)
                b_values[:, ep, step] = value
                b_valid[:, ep, step] = torch.tensor(valid_mask, device=device, dtype=torch.float32)
                ep_rewards += storage_reward
                ep_succ = np.logical_or(ep_succ, success & active_before)
                active = np.logical_and(active, np.logical_not(done))
                prev_action = action_np
                prev_reward = storage_reward[:, None]
                prev_done = storage_done[:, None].astype(np.float32)
                obs = obs_norm.normalize(next_obs_raw)
                if not active.any():
                    break
            if hasattr(model, "end_episode"):
                model.end_episode(rollout_state)
            trial_rewards[:, ep] = ep_rewards
            trial_success[:, ep] = ep_succ
            global_eps += B
            if ep < E - 1:
                raw_obs, _ = envs.reset()
                obs = obs_norm.normalize(raw_obs)
                prev_action[:] = 0.0
                prev_reward[:] = 0.0
                prev_done[:] = 0.0
        next_value = torch.zeros(B, device=device)
        adv, returns = compute_gae(b_rewards, b_values, b_dones, next_value, args.gamma, args.gae_lambda)
        ppo_t0 = time.time()
        loss, p_loss, v_loss, ent = ppo_update_native(
            model,
            optimizer,
            (
                b_inputs,
                b_states,
                b_actions,
                b_logp,
                adv,
                returns,
                b_valid,
                task_ids,
                b_env_actions,
                b_next_states,
                b_raw_rewards,
                b_dones,
            ),
            args,
            device,
        )
        ppo_time = time.time() - ppo_t0
        rollout_trial_return = float(trial_rewards.sum(axis=1).mean())
        rollout_final_return = float(trial_rewards[:, -1].mean())
        rollout_final_success = float(trial_success[:, -1].mean())
        rollout_anysuccess = float(trial_success.any(axis=1).mean())
        eval_summaries = {k: np.nan for k in eval_keys}
        if args.eval_interval and (update + 1) % args.eval_interval == 0:
            summaries, eval_rows = evaluate_native(model, meta, obs_norm, args, device)
            eval_summaries.update(summaries)
            append_eval_rows(eval_task_path, update + 1, global_steps, eval_rows)
        with open(metrics_path, "a", newline="") as f:
            csv.writer(f).writerow([update + 1, global_steps, rollout_trial_return, rollout_final_return, rollout_final_success, rollout_anysuccess, *[eval_summaries.get(k, np.nan) for k in eval_keys], loss, p_loss, v_loss, ent])
        print(f"[{algo}] update {update+1}/{args.num_updates} steps={global_steps} data={time.time()-t0:.2f}s ppo={ppo_time:.2f}s ret={rollout_trial_return:.2f} final_succ={100*rollout_final_success:.1f}% loss={loss:.3f}")
    torch.save({"model": model.state_dict()}, os.path.join(run_dir, f"native_{algo}.pth"))
    envs.close()


if __name__ == "__main__":
    parser = add_native_onpolicy_args(default_algo="rl2")
    args = parser.parse_args()
    train_onpolicy_native(args.algo, args)
