
"""Native PyTorch ports of the reference implementation RL2PPO/ECET/TrMRL sampling and update pattern.

This file intentionally does NOT import reference implementation. It reproduces the parts of the
uploaded reference implementation code that matter for the RL2PPO-style ECET/TrMRL/RL2 baselines:

- RL2Env observation augmentation: [obs, prev_action, prev_reward, prev_done]
- RL2Worker reset semantics: reset policy memory once per trial, not per episode
- RL2._process_samples: concatenate episodes from the same task into one long path
- RL2PPO optimizer: clipped PPO objective over concatenated per-task paths
- ECETPolicy/TrMRLPolicy memory construction: obs_horizon windows of augmented observations

AMAGO and VariBAD are not in the supplied reference implementation archive. They are intentionally
not implemented here under the "reference_meta_ppo" name.
"""

from __future__ import annotations
from eval_protocol import add_protocol_args
from exploration_metrics import make_recorder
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
import copy
import gc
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
    get_success_array,
    PointMazeTaskSamplerEnv,
    build_pointmaze_suite,
    is_pointmaze_task_set,
    get_episode_done_array,
    plot_pointmaze_eval_paths,
    save_pointmaze_eval_paths_data,
    pointmaze_task_plot_info_from_env,
    pointmaze_task_plot_info_from_vector_info,
)
from metatest_utils import (
    append_eval_rows,
    finalize_eval_args,
    make_eval_assignment,
    parse_int_list,
    summarize_adaptation_curve,
)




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

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def should_mask_goal(task_set: str) -> bool:
    # Your project convention: ML1 masks goal; ML10/ML45 expose goal.
    return task_set == "ML1"


def build_metaworld(task_set: str, env_name: str):
    if is_pointmaze_task_set(task_set):
        args = argparse.Namespace(
            task_set=task_set,
            env_name=env_name,
            pointmaze_train_tasks=50,
            pointmaze_test_tasks=50,
            pointmaze_task_seed=0,
            pointmaze_pos_layout="rooms9",
            pointmaze_wall_train_layouts="four_rooms_a,four_rooms_b,bottleneck_a,ladder_a,umaze_a",
            pointmaze_wall_test_layouts="pillars_a",
            pointmaze_plusplus=False,
            pointmaze_min_path_len=5,
            pointmaze_goals_per_start=5,
        )
        return build_pointmaze_suite(args)
    if task_set == "ML10":
        return metaworld.ML10()
    if task_set == "ML45":
        return metaworld.ML45()
    if task_set == "ML1":
        return metaworld.ML1(env_name)
    raise ValueError("task_set must be ML1, ML10, ML45, POINTMAZE, POINTMAZE_POS, or POINTMAZE_WALLS")


def make_run_dir(args, method: str) -> str:
    base_name = args.run_name or f"reference_meta_ppo_{method}_{args.task_set}_{args.env_name}_seed{args.seed}"
    os.makedirs(args.run_root, exist_ok=True)
    run_idx = 0
    while True:
        run_dir = os.path.join(args.run_root, f"{base_name}_run{run_idx:03d}")
        if not os.path.exists(run_dir):
            os.makedirs(run_dir, exist_ok=False)
            break
        run_idx += 1
    config = vars(args).copy()
    config["method"] = method
    config["created_at"] = datetime.now().isoformat(timespec="seconds")
    config["command"] = " ".join(sys.argv)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2, sort_keys=True)
    return run_dir


def make_balanced_class_assignment(class_names: Sequence[str], num_envs: int, rng: np.random.Generator) -> List[str]:
    class_names = list(class_names)
    base = num_envs // len(class_names)
    rem = num_envs % len(class_names)
    out = []
    for name in class_names:
        out.extend([name] * base)
    if rem:
        out.extend(rng.choice(class_names, size=rem, replace=False).tolist())
    rng.shuffle(out)
    return out


class RL2Augmenter:
    """reference implementation RL2Env augmentation without wrapping the env object.

    reference implementation RL2Env.reset returns [first_obs, zeros(action), 0 reward, 0 done].
    reference implementation RL2Env.step returns [next_obs, action, reward, terminal].
    """

    def __init__(self, obs_dim: int, action_dim: int):
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.aug_dim = self.obs_dim + self.action_dim + 2

    def reset_obs(self, raw_obs: np.ndarray) -> np.ndarray:
        raw_obs = np.asarray(raw_obs, dtype=np.float32)
        B = raw_obs.shape[0]
        return np.concatenate(
            [raw_obs, np.zeros((B, self.action_dim), dtype=np.float32), np.zeros((B, 1), dtype=np.float32), np.zeros((B, 1), dtype=np.float32)],
            axis=-1,
        )

    def step_obs(self, next_raw_obs: np.ndarray, action: np.ndarray, reward: np.ndarray, done: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [
                np.asarray(next_raw_obs, dtype=np.float32),
                np.asarray(action, dtype=np.float32),
                np.asarray(reward, dtype=np.float32)[:, None],
                np.asarray(done, dtype=np.float32)[:, None],
            ],
            axis=-1,
        )


class PositionalEncoding(nn.Module):
    # Same sinusoidal positional encoding pattern used by reference implementation policies.
    def __init__(self, d_model: int, dropout: float = 0.0, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model > 1:
            pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        pe = pe.unsqueeze(1)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[: x.size(0)]
        return self.dropout(x)


class TransformerEncoderLayerNoLN(nn.Module):
    """reference implementation ECET/TrMRL remove_ln=True branch: Transformer layer without LayerNorm."""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 512, dropout: float = 0.0, activation: str = "relu"):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal: bool = False):
        src2 = self.self_attn(src, src, src, attn_mask=src_mask, key_padding_mask=src_key_padding_mask, need_weights=False)[0]
        src = src + self.dropout1(src2)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        return src


class GaussianHead(nn.Module):
    """reference implementation GaussianMLPModule-style head with global std.

    reference implementation's GaussianMLPModule uses an MLP for the mean and a global log_std
    vector.  ``learn_std`` controls whether that vector is a Parameter or a
    fixed buffer.  The ECET/TrMRL example scripts pass learn_std=False unless
    the flag is explicitly supplied, so this detail matters for reproduction.
    """

    def __init__(
        self,
        input_dim: int,
        action_dim: int,
        hidden_sizes=(64, 64),
        init_std=1.0,
        min_std=1e-6,
        max_std=None,
        learn_std: bool = True,
        annealing_rate: float = 1.0,
        output_weights_scale: float = 1.0,
    ):
        super().__init__()
        layers = []
        last = input_dim
        for h in hidden_sizes:
            lin = nn.Linear(last, h)
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)
            layers += [lin, nn.Tanh()]
            last = h
        self.net = nn.Sequential(*layers)
        self.mean = nn.Linear(last, action_dim)
        nn.init.xavier_uniform_(self.mean.weight, gain=float(output_weights_scale))
        nn.init.zeros_(self.mean.bias)
        log_std = torch.full((action_dim,), math.log(float(init_std)))
        if learn_std:
            self.log_std = nn.Parameter(log_std)
        else:
            self.register_buffer("log_std", log_std)
        self.min_std = min_std
        self.max_std = max_std
        self.annealing_rate = float(annealing_rate)
        self.output_weights_scale = float(output_weights_scale)

    def _clamped_log_std(self):
        log_std = self.log_std
        if self.min_std is not None:
            log_std = torch.clamp(log_std, min=math.log(float(self.min_std)))
        if self.max_std is not None:
            log_std = torch.clamp(log_std, max=math.log(float(self.max_std)))
        return log_std

    def anneal_std(self):
        # reference implementation calls policy_head.anneal_std() on policy.reset().
        # With the default annealing_rate=1 this is a no-op.
        if self.annealing_rate != 1.0:
            with torch.no_grad():
                self.log_std.add_(math.log(self.annealing_rate))

    def forward(self, x: torch.Tensor):
        h = self.net(x)
        mean = self.mean(h)
        log_std = self._clamped_log_std().expand_as(mean)
        return mean, log_std


class ValueMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_sizes=(64, 64), output_dim: int = 1):
        super().__init__()
        layers = []
        last = input_dim
        for h in hidden_sizes:
            lin = nn.Linear(last, h)
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)
            layers += [lin, nn.Tanh()]
            last = h
        out = nn.Linear(last, output_dim)
        nn.init.xavier_uniform_(out.weight)
        nn.init.zeros_(out.bias)
        layers.append(out)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class GaussianValueFunction(nn.Module):
    """Native GaussianMLPValueFunction port.

    reference implementation does *not* train the value function with plain MSE.  It uses
    GaussianMLPValueFunction.compute_loss(), i.e. negative log-likelihood of
    the empirical returns under a Gaussian whose mean is an MLP and whose std is
    global.  This class mirrors that behavior and returns the Gaussian mean as
    the baseline.
    """

    def __init__(self, aug_obs_dim: int, hidden_sizes=(64, 64), init_std=1.0, learn_std=False):
        super().__init__()
        self.mean_net = ValueMLP(aug_obs_dim, hidden_sizes=hidden_sizes, output_dim=1)
        log_std = torch.full((1,), math.log(float(init_std)))
        if learn_std:
            self.log_std = nn.Parameter(log_std)
        else:
            self.register_buffer("log_std", log_std)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mean_net(obs).squeeze(-1)

    def compute_loss(self, obs: torch.Tensor, returns: torch.Tensor) -> torch.Tensor:
        mean = self.mean_net(obs).squeeze(-1)
        log_std = self.log_std.expand_as(mean)
        return -gaussian_log_prob(mean.unsqueeze(-1), log_std.unsqueeze(-1), returns.unsqueeze(-1)).mean()

    def forward_trial(self, aug_obs):
        # aug_obs: (B,L,D) or (B,E,T,D). Return (B,L).
        if aug_obs.ndim == 4:
            B, E, T, D = aug_obs.shape
            flat = aug_obs.reshape(B * E * T, D)
            return self.value(flat).reshape(B, E * T)
        B, L, D = aug_obs.shape
        return self.value(aug_obs.reshape(B * L, D)).reshape(B, L)


class TrMRLPolicy(nn.Module):
    """Native port of reference.torch.policies.TrMRLPolicy for batched trials.

    Input to forward_trial is augmented observations with shape (B, L, aug_obs_dim),
    where L = episodes_per_trial * max_episode_length. This reproduces the
    reference implementation TrMRL get_actions path by constructing a rolling obs_horizon window
    for each timestep and feeding that window through the Transformer.
    """

    def __init__(self, aug_obs_dim: int, action_dim: int, d_model=128, nhead=8, num_encoder_layers=4, dim_feedforward=512,
                 dropout=0.0, obs_horizon=5, init_std=1.0, min_std=1e-6, max_std=None,
                 learn_std: bool = False, annealing_rate: float = 1.0, remove_ln=False, tfixup=False,
                 output_weights_scale: float = 1.0):
        super().__init__()
        self.aug_obs_dim = aug_obs_dim
        self.action_dim = action_dim
        self.obs_horizon = obs_horizon
        self.obs_embedding = nn.Linear(aug_obs_dim, d_model, bias=False)
        self.pos = PositionalEncoding(d_model, dropout, max_len=obs_horizon)
        layer_cls = TransformerEncoderLayerNoLN if remove_ln else nn.TransformerEncoderLayer
        enc_layer = layer_cls(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, activation="relu")
        # The reference implementation TrMRLPolicy source hard-codes 4 TransformerEncoder layers,
        # although it still uses num_encoder_layers in the optional TFixup scale.
        self.transformer = nn.TransformerEncoder(enc_layer, 4)
        for p in self.transformer.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        self.actor = GaussianHead(d_model, action_dim, init_std=init_std, min_std=min_std, max_std=max_std,
                                  learn_std=learn_std, annealing_rate=annealing_rate,
                                  output_weights_scale=output_weights_scale)
        self.value = ValueMLP(d_model).net
        if tfixup:
            self._init_tfixup(d_model, num_encoder_layers)
        self.register_buffer("src_mask", self._make_mask(obs_horizon), persistent=False)

    def _make_mask(self, sz):
        ones = torch.ones(sz, sz)
        mask = (torch.triu(ones) == 1).transpose(0, 1)
        return mask.float().masked_fill(mask == 0, float("-inf")).masked_fill(mask == 1, 0.0)

    def _init_tfixup(self, d_model, num_encoder_layers):
        nn.init.normal_(self.obs_embedding.weight, 0, d_model ** (-0.5))
        with torch.no_grad():
            self.obs_embedding.weight.mul_((9 * num_encoder_layers) ** (-0.25))
        for name, p in self.transformer.named_parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
                if any(s in name for s in ["linear1.weight", "linear2.weight", "self_attn.out_proj.weight"]):
                    p.data.mul_(0.67 * (num_encoder_layers ** (-0.25)))
                elif "self_attn.in_proj_weight" in name:
                    p.data.mul_(0.67 * (num_encoder_layers ** (-0.25)) * (2 ** 0.5))

    def _rolling_windows(self, obs_seq: torch.Tensor) -> torch.Tensor:
        # obs_seq: (B,L,D). Return (B,L,H,D), zero-left-padded as reference implementation does at reset.
        B, L, D = obs_seq.shape
        H = self.obs_horizon
        padded = F.pad(obs_seq, (0, 0, H - 1, 0))
        return padded.unfold(dimension=1, size=H, step=1).transpose(-1, -2).contiguous()

    def encode_windows(self, windows: torch.Tensor) -> torch.Tensor:
        # windows: (N,H,D). Return final transformer token (N,d_model).
        x = self.obs_embedding(windows).permute(1, 0, 2)
        x = self.pos(x)
        y = self.transformer(x, mask=self.src_mask.to(x.device)).permute(1, 0, 2)
        return y[:, -1, :]


    def forward_memory(self, memory: torch.Tensor):
        """reference implementation TrMRLPolicy.forward on stored _past_observations.

        memory has shape (N, obs_horizon, aug_obs_dim), exactly the object
        returned by reference implementation TrMRLPolicy.get_actions as augmented_observations.
        """
        z = self.encode_windows(memory)
        mean, log_std = self.actor(z)
        value = self.value(z).squeeze(-1)
        return mean, log_std, value

    def forward_trial(self, aug_obs_seq: torch.Tensor):
        B, L, D = aug_obs_seq.shape
        windows = self._rolling_windows(aug_obs_seq).reshape(B * L, self.obs_horizon, D)
        z = self.encode_windows(windows).reshape(B, L, -1)
        flat = z.reshape(B * L, -1)
        mean, log_std = self.actor(flat)
        value = self.value(flat).squeeze(-1)
        return mean.reshape(B, L, -1), log_std.reshape(B, L, -1), value.reshape(B, L)


class ECETPolicy(nn.Module):
    """Native port of reference.torch.policies.ECETPolicy memory construction.

    The policy stores/receives per-timestep tensors shaped like reference implementation's
    _past_ep_obs: (num_episodes, obs_horizon, aug_obs_dim). For previous
    episodes it samples one window from each completed episode; for the current
    episode it uses the rolling current window. IET encodes each window, then CET
    encodes episode-level window embeddings. The actor input is [CET_latest,
    phi_2(current_aug_obs)], matching reference implementation ECETPolicy.forward.
    """

    def __init__(self, aug_obs_dim: int, action_dim: int, d_model=128, nhead=8, num_encoder_layers_IET=2,
                 num_encoder_layers_CET=2, dim_feedforward=512, dropout=0.0, obs_horizon=5, num_episodes=5,
                 init_std=1.0, min_std=1e-6, max_std=None, learn_std: bool = False,
                 annealing_rate: float = 1.0, remove_ln=False, tfixup=False, random_previous_windows=True,
                 output_weights_scale: float = 1.0):
        super().__init__()
        self.aug_obs_dim = aug_obs_dim
        self.action_dim = action_dim
        self.obs_horizon = obs_horizon
        self.num_episodes = num_episodes
        self.random_previous_windows = random_previous_windows
        self.phi = nn.Linear(aug_obs_dim, d_model, bias=False)
        self.phi_2 = nn.Linear(aug_obs_dim, d_model, bias=False)
        self.pos = PositionalEncoding(d_model, dropout, max_len=obs_horizon)
        layer_cls = TransformerEncoderLayerNoLN if remove_ln else nn.TransformerEncoderLayer
        iet_layer = layer_cls(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, activation="relu")
        cet_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, activation="relu")
        self.IET = nn.TransformerEncoder(iet_layer, num_encoder_layers_IET)
        self.CET = nn.TransformerEncoder(cet_layer, num_encoder_layers_CET)
        for module in (self.IET, self.CET):
            for p in module.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)
        self.actor = GaussianHead(d_model * 2, action_dim, init_std=init_std, min_std=min_std, max_std=max_std,
                                  learn_std=learn_std, annealing_rate=annealing_rate)
        self.value = ValueMLP(d_model * 2).net
        if tfixup:
            self._init_tfixup(d_model, num_encoder_layers_IET, num_encoder_layers_CET)
        self.register_buffer("src_mask", self._make_mask(obs_horizon), persistent=False)

    def _make_mask(self, sz):
        ones = torch.ones(sz, sz)
        mask = (torch.triu(ones) == 1).transpose(0, 1)
        return mask.float().masked_fill(mask == 0, float("-inf")).masked_fill(mask == 1, 0.0)

    def _init_tfixup(self, d_model, n_iet, n_cet):
        for m in [self.phi, self.phi_2]:
            nn.init.normal_(m.weight, 0, d_model ** (-0.5))
        with torch.no_grad():
            self.phi.weight.mul_((9 * n_iet) ** (-0.25))
        for module, n_layers in [(self.IET, n_iet), (self.CET, n_cet)]:
            for name, p in module.named_parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)
                    if any(s in name for s in ["linear1.weight", "linear2.weight", "self_attn.out_proj.weight"]):
                        p.data.mul_(0.67 * (n_layers ** (-0.25)))
                    elif "self_attn.in_proj_weight" in name:
                        p.data.mul_(0.67 * (n_layers ** (-0.25)) * (2 ** 0.5))

    def _encode_window_batch(self, windows: torch.Tensor) -> torch.Tensor:
        # (N,H,D) -> (N,d_model)
        x = self.phi(windows).permute(1, 0, 2)
        x = self.pos(x)
        y = self.IET(x, mask=self.src_mask.to(x.device)).permute(1, 0, 2)
        return y[:, -1, :]

    def _current_window(self, seq: torch.Tensor, t: int) -> torch.Tensor:
        # seq: (B,T,D). returns (B,H,D) zero-left-padded current episode window.
        B, T, D = seq.shape
        H = self.obs_horizon
        start = max(0, t - H + 1)
        chunk = seq[:, start : t + 1, :]
        out = torch.zeros(B, H, D, device=seq.device, dtype=seq.dtype)
        out[:, -chunk.shape[1] :, :] = chunk
        return out

    def _episode_window(self, ep_seq: torch.Tensor, t_selector: Optional[int] = None) -> torch.Tensor:
        # ep_seq: (B,T,D). reference implementation samples start_idx uniformly for previous episodes.
        B, T, D = ep_seq.shape
        H = self.obs_horizon
        if T <= H:
            out = torch.zeros(B, H, D, device=ep_seq.device, dtype=ep_seq.dtype)
            out[:, -T:, :] = ep_seq
            return out
        if t_selector is None:
            # Random start like reference implementation _update_prev_observations during sampling.
            starts = torch.randint(0, T - H + 1, (B,), device=ep_seq.device)
        else:
            starts = torch.full((B,), int(t_selector), device=ep_seq.device, dtype=torch.long)
        idx = starts[:, None] + torch.arange(H, device=ep_seq.device)[None, :]
        return ep_seq[torch.arange(B, device=ep_seq.device)[:, None], idx, :]


    def forward_memory(self, memory: torch.Tensor):
        """reference implementation ECETPolicy.forward on stored _past_ep_obs.

        memory has shape (N, num_episodes, obs_horizon, aug_obs_dim), exactly
        the object returned by reference implementation ECETPolicy.get_actions as
        augmented_observations. This is the path PPO should use; it must not
        rebuild or resample working memory during the update.
        """
        N, NE, H, D = memory.shape
        episode_tokens = self._encode_window_batch(memory.reshape(N * NE, H, D)).reshape(N, NE, -1)
        cet_out = self.CET(episode_tokens.permute(1, 0, 2)).permute(1, 0, 2)
        z = cet_out[:, -1, :]
        obs_proj = self.phi_2(memory[:, -1, -1, :])
        head = torch.cat([z, obs_proj], dim=-1)
        mean, log_std = self.actor(head)
        value = self.value(head).squeeze(-1)
        return mean, log_std, value

    def forward_trial(self, aug_obs: torch.Tensor):
        """Disabled for ECET by design.

        reference implementation ECET does not recompute previous-episode windows from the raw
        observation sequence during PPO. During rollout, ECETPolicy.get_actions()
        calls _update_prev_observations() at every environment step, samples
        previous-episode subsequences, and returns that sampled _past_ep_obs
        tensor as augmented_observations. RL2 stores those tensors. PPO must
        reuse the stored sampled memory through forward_memory(...).

        Calling forward_trial(...) here would silently create a different
        algorithm because it would reconstruct or resample the working memory.
        """
        raise RuntimeError(
            "Reference-equivalent ECET requires stored per-step sampled memory. "
            "Use forward_memory(policy_memory_flat) during PPO, not forward_trial(raw_obs)."
        )


class RL2GRUPolicy(nn.Module):
    """Native GaussianGRUPolicy-style RL2 policy over augmented observations."""

    def __init__(self, aug_obs_dim: int, action_dim: int, hidden_dim=64, init_std=1.0, min_std=1e-6, max_std=None,
                 learn_std: bool = True, annealing_rate: float = 1.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gru = nn.GRU(aug_obs_dim, hidden_dim, batch_first=True)
        self.actor = GaussianHead(hidden_dim, action_dim, hidden_sizes=(), init_std=init_std, min_std=min_std, max_std=max_std,
                                  learn_std=learn_std, annealing_rate=annealing_rate)
        self.value = ValueMLP(hidden_dim).net

    def initial_hidden(self, batch_size: int, device=None):
        return torch.zeros(1, batch_size, self.hidden_dim, device=device or next(self.parameters()).device)

    def forward_step(self, aug_obs: torch.Tensor, hidden: torch.Tensor):
        # aug_obs: (B,D), hidden: (1,B,H). Returns dist params for this step
        # and the next hidden state. This is the closest PyTorch analogue to
        # reference implementation's recurrent policy call with stored hidden_states.
        out, next_hidden = self.gru(aug_obs[:, None, :], hidden)
        z = out[:, 0, :]
        mean, log_std = self.actor(z)
        value = self.value(z).squeeze(-1)
        return mean, log_std, value, next_hidden

    def forward_from_hidden(self, aug_obs: torch.Tensor, hidden_flat: torch.Tensor):
        hidden = hidden_flat.unsqueeze(0).contiguous()
        mean, log_std, value, _ = self.forward_step(aug_obs, hidden)
        return mean, log_std, value

    def forward_trial(self, aug_obs_seq: torch.Tensor):
        # Convenience full-sequence pass. The RL2 PPO update below uses
        # forward_from_hidden(...) with hidden states captured during rollout.
        if aug_obs_seq.ndim == 4:
            B, E, T, D = aug_obs_seq.shape
            aug_obs_seq = aug_obs_seq.reshape(B, E * T, D)
        h, _ = self.gru(aug_obs_seq)
        B, L, H = h.shape
        flat = h.reshape(B * L, H)
        mean, log_std = self.actor(flat)
        value = self.value(flat).squeeze(-1)
        return mean.reshape(B, L, -1), log_std.reshape(B, L, -1), value.reshape(B, L)


def gaussian_log_prob(mean, log_std, action):
    std = torch.exp(log_std)
    var = std.pow(2)
    return (-0.5 * (((action - mean) ** 2) / var + 2 * log_std + math.log(2 * math.pi))).sum(-1)


def gaussian_entropy(log_std):
    return (log_std + 0.5 * (1.0 + math.log(2 * math.pi))).sum(-1)



def discount_cumsum_flat(rewards: torch.Tensor, discount: float) -> torch.Tensor:
    """reference implementation discount_cumsum over each concatenated RL2 trial.

    reference implementation first concatenates all episodes from a task into one long path, then
    computes returns/advantages on that long path. It does not reset GAE at
    individual episode boundaries inside the trial.
    """
    out = torch.zeros_like(rewards)
    running = torch.zeros(rewards.shape[0], device=rewards.device, dtype=rewards.dtype)
    for t in reversed(range(rewards.shape[1])):
        running = rewards[:, t] + discount * running
        out[:, t] = running
    return out


def compute_rl2_advantages_flat(rewards, values, discount, gae_lambda):
    """Match reference.torch.compute_advantages on concatenated RL2 paths.

    This intentionally ignores done flags within the concatenated trial, just as
    reference implementation's RL2._concatenate_episodes + compute_advantages path does.
    """
    B, L = rewards.shape
    adv = torch.zeros_like(rewards)
    last = torch.zeros(B, device=rewards.device, dtype=rewards.dtype)
    next_value = torch.zeros(B, device=rewards.device, dtype=rewards.dtype)
    for t in reversed(range(L)):
        delta = rewards[:, t] + discount * next_value - values[:, t]
        last = delta + discount * gae_lambda * last
        adv[:, t] = last
        next_value = values[:, t]
    return adv


def center_advantages_reference(adv, center_adv=True, positive_adv=False, eps=1e-8):
    # reference implementation's VPG code divides by variance + eps, not std + eps.
    if center_adv:
        adv = (adv - adv.mean()) / (adv.var(unbiased=True) + eps)
    if positive_adv:
        adv = adv - adv.min()
    return adv


def summarize_by_class(assigned_classes, returns_by_ep, succ_by_ep):
    rows = []
    arr = np.asarray(assigned_classes, dtype=object)
    for name in sorted(set(assigned_classes)):
        mask = arr == name
        r = returns_by_ep[mask]
        s = succ_by_ep[mask]
        rows.append({
            "env_name": name,
            "num_envs": int(mask.sum()),
            "trial_return": float(r.sum(axis=1).mean()),
            "final_return": float(r[:, -1].mean()),
            "final_success": float(s[:, -1].mean()),
            "anysuccess": float(s.any(axis=1).mean()),
            "mean_ep_success": float(s.mean()),
        })
    return rows


@dataclass
class RolloutBatch:
    aug_obs: torch.Tensor          # (B,E,T,D) RL2Env augmented observations, used by value function.
    policy_memory: Optional[torch.Tensor]  # ECET: (B,E,T,NE,H,D), TrMRL: (B,E,T,H,D), RL2: (B,E,T,H_GRU).
    actions: torch.Tensor          # (B,L,A)
    old_logp: torch.Tensor         # (B,L)
    rewards: torch.Tensor          # (B,L)
    dones: torch.Tensor            # (B,L), logged only; reference implementation advantages ignore it after concatenation.
    values: torch.Tensor           # (B,L)
    valid: torch.Tensor            # (B,L)
    assigned_classes: List[str]
    ep_returns: np.ndarray         # (B,E)
    ep_successes: np.ndarray       # (B,E)
    path_records: Optional[Dict[int, dict]] = None  # Optional PointMaze trajectory diagnostics.


def _estimated_free_cuda_bytes() -> int:
    if DEVICE.type != "cuda" or not torch.cuda.is_available():
        return 0
    try:
        free, _total = torch.cuda.mem_get_info()
        return int(free)
    except Exception:
        return 0


def _materialize_policy_memory(policy_mem_buf, args, label: str) -> Optional[torch.Tensor]:
    """Create the rollout policy-memory tensor with an auto CPU/GPU storage policy.

    ECET memory can be several GiB. CPU storage is safe but slower because each PPO
    minibatch must be copied to the GPU. GPU storage is faster when it fits.
    ``--rollout_storage_device auto`` keeps it on CUDA only when a conservative
    free-memory check says it should fit; otherwise it falls back to CPU.
    """
    if policy_mem_buf is None:
        return None

    tensor_cpu = torch.from_numpy(policy_mem_buf).to(dtype=torch.float32)
    mode = getattr(args, "rollout_storage_device", "auto")
    requested_cuda = mode == "cuda"
    auto_cuda = mode == "auto" and DEVICE.type == "cuda" and torch.cuda.is_available()
    nbytes = int(tensor_cpu.numel() * tensor_cpu.element_size())

    use_cuda = False
    if requested_cuda or auto_cuda:
        free = _estimated_free_cuda_bytes()
        fraction = float(getattr(args, "rollout_cuda_memory_fraction", 0.50))
        # Leave headroom for model activations, optimizer state, entropy chunks, and fragmentation.
        use_cuda = DEVICE.type == "cuda" and (requested_cuda or nbytes <= int(free * fraction))
        if mode == "auto" and not use_cuda:
            print(
                f"[{label}] keeping policy memory on CPU: tensor={nbytes / (1024 ** 3):.2f}GiB, "
                f"free_cuda={free / (1024 ** 3):.2f}GiB, threshold={fraction:.2f}*free"
            )

    if use_cuda:
        try:
            tensor_cuda = tensor_cpu.to(DEVICE, non_blocking=True)
            print(f"[{label}] storing policy memory on CUDA: {nbytes / (1024 ** 3):.2f}GiB")
            return tensor_cuda
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            print(f"[{label}] CUDA policy-memory storage OOM; falling back to CPU.")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if bool(getattr(args, "pin_rollout_memory", False)) and DEVICE.type == "cuda":
        try:
            tensor_cpu = tensor_cpu.pin_memory()
            print(f"[{label}] storing pinned CPU policy memory: {nbytes / (1024 ** 3):.2f}GiB")
        except RuntimeError:
            print(f"[{label}] could not pin policy memory; storing regular CPU tensor.")
    return tensor_cpu


def _gather_rows(tensor: torch.Tensor, ids_cpu: torch.Tensor) -> torch.Tensor:
    if tensor.device.type == "cpu":
        return tensor[ids_cpu]
    return tensor[ids_cpu.to(tensor.device, non_blocking=True)]


def _release_rollout_batch(batch, args=None, label: str = "rollout"):
    """Drop references to large rollout tensors immediately after an update.

    The ECET fork stores sampled ``augmented_observations`` inside the worker
    and the inner PPO call releases them when ``train_once`` returns.  In this
    native PyTorch port the RolloutBatch object can otherwise stay alive until
    the next Python assignment, so a CUDA ``policy_memory`` tensor from the
    previous chunk/update may remain allocated while the next chunk is being
    collected.  Explicitly clearing fields here prevents a two-rollout peak.
    """
    if batch is None:
        return
    for name in ("aug_obs", "policy_memory", "actions", "old_logp", "rewards", "dones", "values", "valid"):
        try:
            setattr(batch, name, None)
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available() and bool(getattr(args, "empty_cuda_cache_after_rollout", False)):
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass


def _cuda_mem_summary(prefix: str = "cuda") -> str:
    if DEVICE.type != "cuda" or not torch.cuda.is_available():
        return ""
    alloc = torch.cuda.memory_allocated() / (1024 ** 3)
    reserved = torch.cuda.memory_reserved() / (1024 ** 3)
    peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
    free, total = torch.cuda.mem_get_info()
    return (
        f"{prefix}: alloc={alloc:.2f}GiB reserved={reserved:.2f}GiB "
        f"peak={peak:.2f}GiB free={free / (1024 ** 3):.2f}GiB/{total / (1024 ** 3):.2f}GiB"
    )


def _ecet_update_memory(prev_eps_observations, prev_observations_full, past_observations, aug_obs, step, num_episodes, obs_horizon):
    """Replicate ECETPolicy._update_prev_observations for a vector batch."""
    B, T, D = prev_observations_full.shape
    prev_observations_full[:, step, :] = aug_obs
    end = step + 1
    k = min(end, obs_horizon)
    past_observations.fill(0.0)
    past_observations[:, -k:, :] = prev_observations_full[:, end - k : end, :]

    # This unusual shift is exactly what the reference implementation ECET code does every step:
    # shift the episode-memory tensor and append the whole current episode buffer.
    prev_eps_observations = np.concatenate(
        (prev_eps_observations[:, 1:, :, :], prev_observations_full[:, None, :, :]),
        axis=1,
    )

    mem = np.zeros((B, num_episodes, obs_horizon, D), dtype=np.float32)
    high = max(1, T - obs_horizon)  # reference implementation uses high=500-obs_horizon, exclusive.
    starts = np.random.randint(low=0, high=high, size=num_episodes - 1) if num_episodes > 1 else []
    for i, st in enumerate(starts):
        mem[:, i, :, :] = prev_eps_observations[:, i, st : st + obs_horizon, :]
    mem[:, -1, :, :] = past_observations
    return prev_eps_observations, mem


def _trmrl_update_memory(past_observations, aug_obs, step, obs_horizon):
    """Replicate TrMRLPolicy._update_prev_observations for a vector batch."""
    if step < obs_horizon:
        past_observations[:, step, :] = aug_obs
    else:
        past_observations = np.concatenate((past_observations[:, 1:, :], aug_obs[:, None, :]), axis=1)
    return past_observations, np.copy(past_observations)


def _safe_path_component(value) -> str:
    """Return a filesystem-safe fragment for diagnostic plot filenames."""
    text = str(value)
    return "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in text) or "unknown"


def _pointmaze_plot_task_info(envs, reset_info, env_idx: int) -> dict:
    """Best-effort PointMaze plotting metadata for a vector-env slot."""
    task_info = pointmaze_task_plot_info_from_vector_info(reset_info, env_idx)
    try:
        local_task_info = pointmaze_task_plot_info_from_env(envs.envs[env_idx])
        task_info.update({k: v for k, v in local_task_info.items() if v is not None})
    except Exception:
        pass
    return task_info


def _make_pointmaze_train_path_records(envs, assigned_classes, reset_info, raw_obs) -> Dict[int, dict]:
    """Track one training rollout path per task class, matching train.py diagnostics."""
    first_idx_by_class = {}
    for env_idx, class_name in enumerate(assigned_classes):
        first_idx_by_class.setdefault(class_name, env_idx)

    records = {}
    for class_name, env_idx in first_idx_by_class.items():
        records[int(env_idx)] = {
            "class_name": class_name,
            "task_info": _pointmaze_plot_task_info(envs, reset_info, int(env_idx)),
            "trajectories": [],
            "episode_starts": [],
            "episode_goals": [],
        }
    return records


def _save_pointmaze_train_path_records(
    path_records: Optional[Dict[int, dict]],
    out_dir: str,
    *,
    update_idx: int,
    global_timesteps: int,
    chunk_idx: Optional[int] = None,
    num_chunks: int = 1,
):
    """Save PointMaze training rollout trajectory .npz/.json/.png files."""
    if not path_records:
        return
    train_plot_dir = os.path.join(out_dir, "train_rollout_path_plots")
    update_label = f"{int(update_idx):06d}"
    chunk_suffix = "" if int(num_chunks) <= 1 or chunk_idx is None else f"_chunk{int(chunk_idx) + 1:03d}"
    for plot_env_idx, record in path_records.items():
        trajectories = record.get("trajectories", [])
        if not trajectories:
            continue
        class_name = str(record.get("class_name", "unknown"))
        safe_class = _safe_path_component(class_name)
        task_info = record.get("task_info", {}) or {}
        save_path = os.path.join(
            train_plot_dir,
            f"train_update_{update_label}_class_{safe_class}{chunk_suffix}_env{int(plot_env_idx)}.png",
        )
        task_bits = [class_name, f"update {int(update_idx)}"]
        if task_info.get("layout_name") is not None:
            task_bits.append(str(task_info.get("layout_name")))
        if task_info.get("task_id") is not None:
            task_bits.append(f"task {task_info.get('task_id')}")
        task_bits.append(f"steps {int(global_timesteps)}")
        title = "PointMaze train rollout path | " + " | ".join(task_bits)
        data_path = os.path.splitext(save_path)[0] + ".npz"
        saved_data_path = save_pointmaze_eval_paths_data(
            trajectories,
            data_path,
            layout=task_info.get("layout"),
            episode_starts=record.get("episode_starts"),
            episode_goals=record.get("episode_goals"),
            title=title,
            task_info=task_info,
            update_idx=update_idx,
            global_timesteps=global_timesteps,
            png_path=save_path,
        )
        if saved_data_path is not None:
            print(f"Saved PointMaze train trajectory data: {saved_data_path}")
        saved_path = plot_pointmaze_eval_paths(
            trajectories,
            save_path,
            layout=task_info.get("layout"),
            episode_starts=record.get("episode_starts"),
            episode_goals=record.get("episode_goals"),
            title=title,
        )
        if saved_path is not None:
            print(f"Saved PointMaze train trajectory plot: {saved_path}")


def _save_pointmaze_eval_path_records(
    plot_records: Optional[Dict[int, dict]],
    plot_dir: Optional[str],
    *,
    update_idx: Optional[int] = None,
    global_timesteps: Optional[int] = None,
):
    """Save PointMaze evaluation trajectory .npz/.json/.png files."""
    if not plot_records or plot_dir is None:
        return
    update_label = "unknown" if update_idx is None else f"{int(update_idx):06d}"
    for plot_env_idx, record in plot_records.items():
        plot_trajectories = record.get("trajectories", [])
        if not plot_trajectories:
            continue
        plot_task_info = record.get("task_info", {}) or {}
        plot_episode_starts = record.get("episode_starts", [])
        plot_episode_goals = record.get("episode_goals", [])
        save_path = os.path.join(plot_dir, f"eval_update_{update_label}_env{int(plot_env_idx)}.png")
        task_bits = []
        if plot_task_info.get("layout_name") is not None:
            task_bits.append(str(plot_task_info.get("layout_name")))
        if plot_task_info.get("task_id") is not None:
            task_bits.append(f"task {plot_task_info.get('task_id')}")
        if global_timesteps is not None:
            task_bits.append(f"steps {int(global_timesteps)}")
        title = "PointMaze eval path" + (" | " + " | ".join(task_bits) if task_bits else "")
        data_path = os.path.splitext(save_path)[0] + ".npz"
        saved_data_path = save_pointmaze_eval_paths_data(
            plot_trajectories,
            data_path,
            layout=plot_task_info.get("layout"),
            episode_starts=plot_episode_starts,
            episode_goals=plot_episode_goals,
            title=title,
            task_info=plot_task_info,
            update_idx=update_idx,
            global_timesteps=global_timesteps,
            png_path=save_path,
            episode_success=record.get("episode_success"),
            episode_first_success_steps=record.get("episode_first_success_steps"),
        )
        if saved_data_path is not None:
            print(f"Saved PointMaze eval trajectory data: {saved_data_path}")
        saved_path = plot_pointmaze_eval_paths(
            plot_trajectories,
            save_path,
            layout=plot_task_info.get("layout"),
            episode_starts=plot_episode_starts,
            episode_goals=plot_episode_goals,
            title=title,
        )
        if saved_path is not None:
            print(f"Saved PointMaze eval trajectory plot: {saved_path}")


def collect_rl2_trial(
    envs,
    policy,
    value_fn,
    augmenter: RL2Augmenter,
    assigned_classes,
    args,
    method: str,
    obs_rms=None,
    save_rollout_paths: bool = False,
) -> RolloutBatch:
    # reference implementation policy.reset() calls policy_head.anneal_std() once at the start of
    # each trial. With the reference defaults annealing_rate is 1, so this is
    # normally a no-op, but it preserves the behavior when --annealing_std is on.
    if hasattr(policy, "actor") and hasattr(policy.actor, "anneal_std"):
        policy.actor.anneal_std()
    B = args.num_envs
    E = args.episodes_per_trial
    T = args.rollout_steps
    A = augmenter.action_dim
    D = augmenter.aug_dim
    raw_obs, reset_info = envs.reset()
    raw_obs_for_plot = raw_obs
    path_records = None
    if save_rollout_paths and is_pointmaze_task_set(args.task_set):
        path_records = _make_pointmaze_train_path_records(envs, assigned_classes, reset_info, raw_obs_for_plot)
    if obs_rms is not None:
        obs_rms.update(raw_obs)
        raw_obs = obs_rms.normalize(raw_obs)
    aug_obs = augmenter.reset_obs(raw_obs)

    obs_buf = np.zeros((B, E, T, D), dtype=np.float32)
    act_buf = np.zeros((B, E, T, A), dtype=np.float32)
    logp_buf = np.zeros((B, E, T), dtype=np.float32)
    rew_buf = np.zeros((B, E, T), dtype=np.float32)
    done_buf = np.zeros((B, E, T), dtype=np.float32)
    val_buf = np.zeros((B, E, T), dtype=np.float32)
    valid_buf = np.zeros((B, E, T), dtype=np.float32)
    ep_returns = np.zeros((B, E), dtype=np.float32)
    ep_successes = np.zeros((B, E), dtype=bool)

    policy_mem_buf = None
    if method == "ecet":
        policy_mem_buf = np.zeros((B, E, T, policy.num_episodes, policy.obs_horizon, D), dtype=np.float32)
        prev_eps_observations = np.zeros((B, policy.num_episodes, T, D), dtype=np.float32)
    elif method == "trmrl":
        policy_mem_buf = np.zeros((B, E, T, policy.obs_horizon, D), dtype=np.float32)
    elif method == "rl2":
        policy_mem_buf = np.zeros((B, E, T, policy.hidden_dim), dtype=np.float32)
        rl2_hidden = policy.initial_hidden(B, DEVICE)

    for ep in range(E):
        # reference implementation RL2Worker calls policy.reset_observations() before every episode.
        prev_observations_full = np.zeros((B, T, D), dtype=np.float32)
        past_observations = np.zeros((B, getattr(policy, "obs_horizon", 1), D), dtype=np.float32)
        active = np.ones(B, dtype=bool)
        if ep > 0:
            raw_obs, reset_info = envs.reset()
            raw_obs_for_plot = raw_obs
            if obs_rms is not None:
                raw_obs = obs_rms.normalize(raw_obs)
            aug_obs = augmenter.reset_obs(raw_obs)

        current_paths = {}
        if path_records:
            for plot_env_idx, record in path_records.items():
                current_paths[plot_env_idx] = [np.asarray(raw_obs_for_plot[plot_env_idx, :2], dtype=np.float32).copy()]
                ep_reset_info = pointmaze_task_plot_info_from_vector_info(reset_info, plot_env_idx)
                record["episode_starts"].append(ep_reset_info.get("agent_xy", raw_obs_for_plot[plot_env_idx, :2]))
                record["episode_goals"].append(ep_reset_info.get("goal_xy", None))

        for step in range(T):
            active_before = active.copy()
            if not active_before.any():
                break
            obs_buf[:, ep, step, :] = aug_obs

            with torch.no_grad():
                if method == "ecet":
                    prev_eps_observations, mem = _ecet_update_memory(
                        prev_eps_observations,
                        prev_observations_full,
                        past_observations,
                        aug_obs,
                        step,
                        policy.num_episodes,
                        policy.obs_horizon,
                    )
                    policy_mem_buf[:, ep, step, :, :, :] = mem
                    mem_t = torch.tensor(mem, dtype=torch.float32, device=DEVICE)
                    mean, log_std, _ = policy.forward_memory(mem_t)
                elif method == "trmrl":
                    past_observations, mem = _trmrl_update_memory(past_observations, aug_obs, step, policy.obs_horizon)
                    policy_mem_buf[:, ep, step, :, :] = mem
                    mem_t = torch.tensor(mem, dtype=torch.float32, device=DEVICE)
                    mean, log_std, _ = policy.forward_memory(mem_t)
                else:
                    # RL2 recurrent policy: store the incoming hidden state for
                    # this timestep, then advance it. This mirrors reference implementation's
                    # storage/use of recurrent hidden_states better than doing
                    # full BPTT over the concatenated trial during PPO.
                    policy_mem_buf[:, ep, step, :] = rl2_hidden.squeeze(0).detach().cpu().numpy()
                    obs_t = torch.tensor(aug_obs, dtype=torch.float32, device=DEVICE)
                    mean, log_std, _, rl2_hidden = policy.forward_step(obs_t, rl2_hidden)
                    rl2_hidden = rl2_hidden.detach()

                value = value_fn.value(torch.tensor(aug_obs, dtype=torch.float32, device=DEVICE))
                dist = torch.distributions.Normal(mean, torch.exp(log_std))
                action = dist.sample()
                logp = dist.log_prob(action).sum(-1)

            action_np = action.detach().cpu().numpy().astype(np.float32)
            next_raw_obs, reward, terminated, truncated, info = envs.step(action_np)
            if current_paths:
                for plot_env_idx, plot_current_path in current_paths.items():
                    if active_before[plot_env_idx]:
                        plot_current_path.append(np.asarray(next_raw_obs[plot_env_idx, :2], dtype=np.float32).copy())
            done = get_episode_done_array(info, terminated, truncated, B)
            success = get_success_array(info, B)
            reward = np.asarray(reward, dtype=np.float32)
            storage_reward = np.where(active_before, reward, 0.0).astype(np.float32)
            storage_done = np.where(active_before, done, True).astype(bool)
            if obs_rms is not None:
                if active_before.any():
                    obs_rms.update(next_raw_obs[active_before])
                next_obs_for_aug = obs_rms.normalize(next_raw_obs)
            else:
                next_obs_for_aug = next_raw_obs

            act_buf[:, ep, step, :] = np.where(active_before[:, None], action_np, 0.0)
            logp_buf[:, ep, step] = np.where(active_before, logp.detach().cpu().numpy(), 0.0)
            rew_buf[:, ep, step] = storage_reward
            done_buf[:, ep, step] = storage_done.astype(np.float32)
            val_buf[:, ep, step] = np.where(active_before, value.detach().cpu().numpy(), 0.0)
            valid_buf[:, ep, step] = active_before.astype(np.float32)
            ep_returns[:, ep] += storage_reward
            ep_successes[:, ep] = np.logical_or(ep_successes[:, ep], success & active_before)
            aug_obs = augmenter.step_obs(next_obs_for_aug, action_np, storage_reward, storage_done)
            active = np.logical_and(active, np.logical_not(done))
            if not active.any():
                break

        if current_paths:
            for plot_env_idx, plot_current_path in current_paths.items():
                path_records[plot_env_idx]["trajectories"].append(np.stack(plot_current_path, axis=0))

    policy_memory_t = _materialize_policy_memory(policy_mem_buf, args, f"{method}_rollout")
    return RolloutBatch(
        aug_obs=torch.from_numpy(obs_buf).to(dtype=torch.float32),
        policy_memory=policy_memory_t,
        actions=torch.from_numpy(act_buf.reshape(B, E * T, A)).to(dtype=torch.float32),
        old_logp=torch.from_numpy(logp_buf.reshape(B, E * T)).to(dtype=torch.float32),
        rewards=torch.from_numpy(rew_buf.reshape(B, E * T)).to(dtype=torch.float32),
        dones=torch.from_numpy(done_buf.reshape(B, E * T)).to(dtype=torch.float32),
        values=torch.from_numpy(val_buf.reshape(B, E * T)).to(dtype=torch.float32),
        valid=torch.from_numpy(valid_buf.reshape(B, E * T)).to(dtype=torch.float32),
        assigned_classes=list(assigned_classes),
        ep_returns=ep_returns,
        ep_successes=ep_successes,
        path_records=path_records,
    )


def _policy_entropy_for_batch(policy, batch: RolloutBatch, method: str) -> torch.Tensor:
    """Entropy of the sampling policy for every flattened timestep.

    Rollout tensors may live on CPU to avoid ECET CUDA OOM, so this computes
    entropy in chunks and only places the current chunk on DEVICE.
    """
    B, L = batch.rewards.shape
    total = B * L
    chunk = 4096
    ent_out = torch.empty(total, dtype=torch.float32)
    with torch.no_grad():
        if method == "rl2":
            flat_obs = batch.aug_obs.reshape(total, -1)
            flat_hid = batch.policy_memory.reshape(total, -1)
            for start in range(0, total, chunk):
                end = min(start + chunk, total)
                obs = flat_obs[start:end].to(DEVICE, non_blocking=True)
                hid = flat_hid[start:end].to(DEVICE, non_blocking=True)
                _, log_std, _ = policy.forward_from_hidden(obs, hid)
                ent_out[start:end] = gaussian_entropy(log_std).detach().cpu()
            return ent_out.reshape(B, L)
        if method == "ecet":
            flat_mem = batch.policy_memory.reshape(total, policy.num_episodes, policy.obs_horizon, -1)
            for start in range(0, total, chunk):
                end = min(start + chunk, total)
                mem = flat_mem[start:end].to(DEVICE, non_blocking=True)
                _, log_std, _ = policy.forward_memory(mem)
                ent_out[start:end] = gaussian_entropy(log_std).detach().cpu()
            return ent_out.reshape(B, L)
        if method == "trmrl":
            flat_mem = batch.policy_memory.reshape(total, policy.obs_horizon, -1)
            for start in range(0, total, chunk):
                end = min(start + chunk, total)
                mem = flat_mem[start:end].to(DEVICE, non_blocking=True)
                _, log_std, _ = policy.forward_memory(mem)
                ent_out[start:end] = gaussian_entropy(log_std).detach().cpu()
            return ent_out.reshape(B, L)
        raise ValueError(method)


def ppo_update_reference_style(policy, value_fn, policy_optimizer, vf_optimizer, batch: RolloutBatch, args, method: str):
    B, L = batch.rewards.shape
    with torch.no_grad():
        # reference implementation entropy_method='max' adds entropy to rewards before advantage
        # computation, but the value function still fits returns from the
        # original rewards. This mirrors VPG.train_once in the supplied fork.
        rewards_for_adv = batch.rewards
        if args.entropy_method == "max":
            ent = _policy_entropy_for_batch(policy, batch, method)
            if args.stop_entropy_gradient:
                ent = ent.detach()
            if args.use_softplus_entropy:
                ent = F.softplus(ent)
            rewards_for_adv = batch.rewards + args.policy_ent_coeff * ent
        advantages = compute_rl2_advantages_flat(rewards_for_adv, batch.values, args.discount, args.gae_lambda)
        returns = discount_cumsum_flat(batch.rewards, args.discount)
        mask = batch.valid.bool()
        adv_valid = center_advantages_reference(advantages[mask], args.center_adv, args.positive_adv)
        advantages = advantages.clone()
        advantages[mask] = adv_valid


    if method == "rl2":
        # RL2 has no torch GaussianGRUPolicy in the supplied reference implementation fork.  The
        # closest PyTorch port here stores the GRU hidden state used at rollout
        # time and optimizes flat timesteps using that stored hidden state, the
        # same information path reference implementation passes as ``hidden_states``.
        A = batch.actions.shape[-1]
        flat_obs = batch.aug_obs.reshape(B * L, -1)
        flat_hidden = batch.policy_memory.reshape(B * L, -1)
        flat_actions = batch.actions.reshape(B * L, A)
        flat_old_logp = batch.old_logp.reshape(B * L)
        flat_adv = advantages.reshape(B * L)
        flat_returns = returns.reshape(B * L)
        flat_valid = batch.valid.reshape(B * L).bool()
        valid_ids = torch.nonzero(flat_valid, as_tuple=False).squeeze(-1).detach().cpu().numpy()
        batch_size = int(getattr(args, "minibatch_size", 64) or len(valid_ids))
        p_losses, v_losses, ents = [], [], []
        for _ in range(args.max_opt_epochs):
            np.random.shuffle(valid_ids)
            for start in range(0, len(valid_ids), batch_size):
                ids_cpu = torch.tensor(valid_ids[start : start + batch_size], dtype=torch.long)
                obs_mb = _gather_rows(flat_obs, ids_cpu).to(DEVICE, non_blocking=True)
                hidden_mb = _gather_rows(flat_hidden, ids_cpu).to(DEVICE, non_blocking=True)
                actions_mb = _gather_rows(flat_actions, ids_cpu).to(DEVICE, non_blocking=True)
                old_logp_mb = _gather_rows(flat_old_logp, ids_cpu).to(DEVICE, non_blocking=True)
                adv = _gather_rows(flat_adv, ids_cpu).to(DEVICE, non_blocking=True)
                mean, log_std, _ = policy.forward_from_hidden(obs_mb, hidden_mb)
                logp = gaussian_log_prob(mean, log_std, actions_mb)
                entropy = gaussian_entropy(log_std)
                ratio = torch.exp(logp - old_logp_mb)
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - args.lr_clip_range, 1.0 + args.lr_clip_range) * adv
                objective = torch.min(surr1, surr2)
                if args.entropy_method == "regularized":
                    objective = objective + args.policy_ent_coeff * entropy
                policy_loss = -objective.mean()
                policy_optimizer.zero_grad(set_to_none=True)
                policy_loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
                policy_optimizer.step()
                p_losses.append(float(policy_loss.detach().cpu()))
                ents.append(float(entropy.mean().detach().cpu()))
        for _ in range(args.max_opt_epochs):
            np.random.shuffle(valid_ids)
            for start in range(0, len(valid_ids), batch_size):
                ids_cpu = torch.tensor(valid_ids[start : start + batch_size], dtype=torch.long)
                obs_mb = _gather_rows(flat_obs, ids_cpu).to(DEVICE, non_blocking=True)
                returns_mb = _gather_rows(flat_returns, ids_cpu).to(DEVICE, non_blocking=True)
                value_loss = value_fn.compute_loss(obs_mb, returns_mb)
                vf_optimizer.zero_grad(set_to_none=True)
                value_loss.backward()
                if getattr(args, "value_grad_clip", 5.0) and float(getattr(args, "value_grad_clip", 5.0)) > 0:
                    torch.nn.utils.clip_grad_norm_(value_fn.parameters(), float(args.value_grad_clip))
                vf_optimizer.step()
                v_losses.append(float(value_loss.detach().cpu()))
        loss = float(np.mean(p_losses) + args.value_loss_coef * np.mean(v_losses)) if p_losses and v_losses else float("nan")
        return loss, float(np.mean(p_losses)), float(np.mean(v_losses)), float(np.mean(ents)) if ents else 0.0

    A = batch.actions.shape[-1]
    flat_obs = batch.aug_obs.reshape(B * L, -1)
    flat_actions = batch.actions.reshape(B * L, A)
    flat_old_logp = batch.old_logp.reshape(B * L)
    flat_adv = advantages.reshape(B * L)
    flat_returns = returns.reshape(B * L)
    flat_valid = batch.valid.reshape(B * L).bool()

    if method == "ecet":
        # reference implementation ECET PPO uses the exact _past_ep_obs tensors sampled during
        # rollout and saved as augmented_observations. Do not rebuild ECET memory
        # from observations here.
        flat_policy_mem = batch.policy_memory.reshape(B * L, policy.num_episodes, policy.obs_horizon, -1)
    elif method == "trmrl":
        flat_policy_mem = batch.policy_memory.reshape(B * L, policy.obs_horizon, -1)
    else:
        flat_policy_mem = None

    valid_ids = torch.nonzero(flat_valid, as_tuple=False).squeeze(-1).detach().cpu().numpy()
    batch_size = int(getattr(args, "minibatch_size", 64) or len(valid_ids))
    p_losses, v_losses, ents = [], [], []

    # Match reference implementation: train policy with its own optimizer/minibatches, then train value function separately.
    for _ in range(args.max_opt_epochs):
        np.random.shuffle(valid_ids)
        for start in range(0, len(valid_ids), batch_size):
            ids_np = valid_ids[start : start + batch_size]
            ids_cpu = torch.tensor(ids_np, dtype=torch.long)
            mem_mb = _gather_rows(flat_policy_mem, ids_cpu).to(DEVICE, non_blocking=True)
            actions_mb = _gather_rows(flat_actions, ids_cpu).to(DEVICE, non_blocking=True)
            old_logp_mb = _gather_rows(flat_old_logp, ids_cpu).to(DEVICE, non_blocking=True)
            adv = _gather_rows(flat_adv, ids_cpu).to(DEVICE, non_blocking=True)
            if method == "ecet":
                mean, log_std, _ = policy.forward_memory(mem_mb)
            elif method == "trmrl":
                mean, log_std, _ = policy.forward_memory(mem_mb)
            logp = gaussian_log_prob(mean, log_std, actions_mb)
            entropy = gaussian_entropy(log_std)
            ratio = torch.exp(logp - old_logp_mb)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - args.lr_clip_range, 1.0 + args.lr_clip_range) * adv
            objective = torch.min(surr1, surr2)
            if args.entropy_method == "regularized":
                objective = objective + args.policy_ent_coeff * entropy
            policy_loss = -objective.mean()

            policy_optimizer.zero_grad(set_to_none=True)
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
            policy_optimizer.step()
            p_losses.append(float(policy_loss.detach().cpu()))
            ents.append(float(entropy.mean().detach().cpu()))

    for _ in range(args.max_opt_epochs):
        np.random.shuffle(valid_ids)
        for start in range(0, len(valid_ids), batch_size):
            ids_np = valid_ids[start : start + batch_size]
            ids_cpu = torch.tensor(ids_np, dtype=torch.long)
            obs_mb = _gather_rows(flat_obs, ids_cpu).to(DEVICE, non_blocking=True)
            returns_mb = _gather_rows(flat_returns, ids_cpu).to(DEVICE, non_blocking=True)
            value_loss = value_fn.compute_loss(obs_mb, returns_mb)
            vf_optimizer.zero_grad(set_to_none=True)
            value_loss.backward()
            if getattr(args, "value_grad_clip", 5.0) and float(getattr(args, "value_grad_clip", 5.0)) > 0:
                torch.nn.utils.clip_grad_norm_(value_fn.parameters(), float(args.value_grad_clip))
            vf_optimizer.step()
            v_losses.append(float(value_loss.detach().cpu()))

    loss = float(np.mean(p_losses) + args.value_loss_coef * np.mean(v_losses)) if p_losses and v_losses else float("nan")
    return loss, float(np.mean(p_losses)), float(np.mean(v_losses)), float(np.mean(ents))

def make_envs(meta, split: str, task_set: str, env_name: str, num_envs: int, seed: int, args=None):
    classes = meta.train_classes if split == "train" else meta.test_classes
    tasks = meta.train_tasks if split == "train" else meta.test_tasks
    envs = make_task_vector_env(
        classes,
        tasks,
        num_envs=num_envs,
        base_seed=seed,
        mask_goal=should_mask_goal(task_set),
        args=args,
        eval_env=(split != "train"),
        max_episode_steps=getattr(args, "rollout_steps", 500),
    )
    return envs, classes, tasks


def add_common_args(parser: argparse.ArgumentParser):
    parser.add_argument("--task_set", choices=["ML1", "ML10", "ML45", "POINTMAZE", "POINTMAZE_POS", "POINTMAZE_WALLS"], default="ML10")
    parser.add_argument("--env_name", default="push-v3")
    parser.add_argument("--target_env_steps", type=int, default=0,
                        help="Optional valid-transition budget; stop after first complete update reaching it (0 keeps num_updates).")
    parser.add_argument("--num_updates", type=int, default=100)
    parser.add_argument("--num_envs", type=int, default=50)
    parser.add_argument("--num_env_workers", type=int, default=0, help="Use N subprocess workers for training env stepping; 0/1 keeps SyncVectorEnv, -1 auto.")
    parser.add_argument("--eval_num_env_workers", type=int, default=0, help="Use N subprocess workers for evaluation env stepping; 0/1 keeps SyncVectorEnv, -1 auto.")
    parser.add_argument("--env_start_method", type=str, default="fork", choices=["fork", "spawn", "forkserver"], help="Multiprocessing start method for subprocess vector envs.")
    parser.add_argument("--episodes_per_trial", type=int, default=5)
    parser.add_argument("--rollout_steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--run_root", default="reference_meta_ppo_outputs")
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--random_task_sample", action="store_true")
    # reference implementation RL2PPO torch defaults.
    parser.add_argument("--policy_lr", type=float, default=2.5e-4)
    parser.add_argument("--vf_lr", type=float, default=2.5e-4)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--gae_lambda", type=float, default=1.0)
    parser.add_argument("--center_adv", action="store_true", default=True)
    parser.add_argument("--no_center_adv", action="store_false", dest="center_adv")
    parser.add_argument("--positive_adv", action="store_true")
    parser.add_argument("--lr_clip_range", type=float, default=0.01)
    parser.add_argument("--max_opt_epochs", type=int, default=10)
    parser.add_argument("--minibatch_envs", type=int, default=10, help="Only kept for compatibility; Reference-equivalent ECET/TrMRL use --minibatch_size sample minibatches.")
    parser.add_argument("--minibatch_size", type=int, default=64)
    parser.add_argument("--rollout_storage_device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="Where to store large rollout policy-memory tensors after collection. auto keeps them on CUDA when they fit, otherwise CPU.")
    parser.add_argument("--rollout_cuda_memory_fraction", type=float, default=0.50,
                        help="In auto mode, use CUDA storage only if policy memory is below this fraction of currently free CUDA memory.")
    parser.add_argument("--pin_rollout_memory", action="store_true",
                        help="Pin CPU policy-memory tensors to speed CPU->CUDA minibatch copies. Uses more host memory and can add setup overhead.")
    parser.add_argument("--empty_cuda_cache_after_rollout", action="store_true", default=True,
                        help="After each PPO chunk/update, delete rollout tensors and call torch.cuda.empty_cache(). This avoids keeping ECET policy memory from the previous chunk while collecting the next one.")
    parser.add_argument("--keep_cuda_cache_after_rollout", action="store_false", dest="empty_cuda_cache_after_rollout",
                        help="Do not call torch.cuda.empty_cache() after each PPO chunk. Faster, but nvidia-smi will show higher reserved memory and ECET may peak higher.")
    parser.add_argument("--log_cuda_memory", action="store_true",
                        help="Print CUDA allocated/reserved/peak memory before and after each rollout/update chunk.")
    parser.add_argument("--policy_ent_coeff", type=float, default=0.0)
    parser.add_argument("--entropy_method", choices=["no_entropy", "regularized", "max"], default="no_entropy")
    parser.add_argument("--use_softplus_entropy", action="store_true")
    parser.add_argument("--stop_entropy_gradient", action="store_true")
    parser.add_argument("--value_loss_coef", type=float, default=0.5)
    parser.add_argument("--max_grad_norm", type=float, default=40.0)
    parser.add_argument("--value_grad_clip", type=float, default=5.0,
                        help="Value-function gradient clip norm. Set 0 to mimic the supplied reference fork, where value clipping is effectively disabled by the clip-before-backward ordering.")
    parser.add_argument("--sampler_chunk_size", type=int, default=0,
                        help="If >0, split each meta-batch into chunks and run one PPO update per chunk. The supplied ECET/RL2PPO fork chunks meta-batches in groups of 50.")
    parser.add_argument("--normalize_obs", action="store_true")
    # Policy architecture defaults from ECET/TrMRL files.
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--num_encoder_layers", type=int, default=4)
    parser.add_argument("--num_encoder_layers_iet", type=int, default=2)
    parser.add_argument("--num_encoder_layers_cet", type=int, default=2)
    parser.add_argument("--dim_feedforward", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--obs_horizon", type=int, default=5)
    parser.add_argument("--ecet_num_memory_episodes", type=int, default=5, help="ECET cross-episode memory length. The supplied reference ECET script defaults to num_episodes=5; pass --paper_ecet_memory in train_ecet.py for E=25.")
    parser.add_argument("--init_std", type=float, default=1.0)
    parser.add_argument("--min_std", type=float, default=1e-6)
    parser.add_argument("--max_std", type=float, default=None)
    parser.add_argument("--output_weights_scale", type=float, default=1.0,
                        help="Gain for Xavier initialization of the policy mean output layer. TrMRL paper MetaWorld command uses 0.01.")
    parser.add_argument("--remove_ln", action="store_true", default=True)
    parser.add_argument("--keep_ln", action="store_false", dest="remove_ln")
    parser.add_argument("--tfixup", action="store_true", default=True)
    parser.add_argument("--no_tfixup", action="store_false", dest="tfixup")
    parser.add_argument("--learn_std", action="store_true", default=True)
    parser.add_argument("--fixed_std", action="store_false", dest="learn_std")
    parser.add_argument("--annealing_std", action="store_true")
    parser.add_argument("--rl2_hidden_dim", type=int, default=64)
    # Held-out meta-testing/evaluation. This mirrors the TTT trainer: run one
    # max-length trial on unseen test tasks and summarize configurable prefixes.
    parser.add_argument("--eval_interval", type=int, default=10, help="Run held-out meta-testing every N updates. Use 0 to disable.")
    parser.add_argument("--eval_num_tasks", type=int, default=25, help="Number of vectorized held-out test tasks per eval round.")
    parser.add_argument("--eval_num_trials", type=int, default=1, help="Number of repeated held-out eval rounds.")
    parser.add_argument("--eval_trial_length", type=int, default=None, help="Episodes per held-out meta-test trial. Defaults to --episodes_per_trial.")
    parser.add_argument("--eval_report_lengths", type=parse_int_list, default=None, help="Comma-separated meta-test prefix lengths, e.g. 5,25.")
    parser.add_argument("--eval_stochastic", action="store_true", help="Sample actions at meta-test time instead of using the policy mean.")
    if hasattr(argparse, "BooleanOptionalAction"):
        parser.add_argument(
            "--eval_plot_paths",
            action=argparse.BooleanOptionalAction,
            default=True,
            help=(
                "For PointMaze evaluation, save one trajectory figure/data file per eval showing "
                "all episodes from one sampled trial on the same axes. Use --no-eval_plot_paths to disable."
            ),
        )
    else:
        parser.add_argument("--eval_plot_paths", dest="eval_plot_paths", action="store_true", default=True,
                            help="Save PointMaze evaluation trajectory plots/data. This is the default.")
        parser.add_argument("--no-eval_plot_paths", dest="eval_plot_paths", action="store_false",
                            help="Disable PointMaze evaluation trajectory plots/data.")
    parser.add_argument(
        "--eval_plot_env_idx",
        type=int,
        default=0,
        help="First eval vector-env index to plot for PointMaze trajectory diagnostics.",
    )
    parser.add_argument(
        "--eval_plot_num_tasks",
        type=int,
        default=1,
        help=(
            "Number of PointMaze eval task samples to plot each eval. "
            "Plots env indices eval_plot_env_idx ... eval_plot_env_idx+N-1."
        ),
    )
    parser.add_argument(
        "--num_save_rollout_path",
        type=int,
        default=0,
        help=(
            "For PointMaze training, save one actual training-rollout trajectory plot/data file "
            "per task class every N updates. Use 0 to disable."
        ),
    )
    add_pointmaze_args(parser)
    add_protocol_args(parser)
    return parser


@torch.no_grad()
def evaluate_reference_meta_ppo(
    policy,
    meta,
    args,
    method: str,
    augmenter: RL2Augmenter,
    obs_rms=None,
    plot_dir=None,
    update_idx=None,
    global_timesteps=None,
):
    """Held-out meta-testing for ECET/TrMRL/RL2.

    Adaptation mechanism is method-specific and follows the training-time policy
    state: ECET updates sampled cross-episode memory, TrMRL updates rolling
    Transformer memory, and RL2 carries the GRU hidden state across episodes in
    the same trial. No optimizer updates are performed at meta-test time.
    """
    classes = meta.test_classes
    tasks = meta.test_tasks
    n = int(args.eval_num_tasks)
    E = int(args.eval_trial_length)
    T = int(args.rollout_steps)
    D = augmenter.aug_dim
    eval_class_names = list(classes.keys())
    if n < len(eval_class_names):
        print(
            f"[reference_meta_ppo_{method}] warning: eval_num_tasks={n} is smaller than number of test classes={len(eval_class_names)}; "
            "some test classes will not appear in each eval round."
        )
    envs = make_task_vector_env(
        classes,
        tasks,
        num_envs=n,
        base_seed=args.seed + 10000,
        mask_goal=should_mask_goal(args.task_set),
        args=args,
        eval_env=True,
        max_episode_steps=args.rollout_steps,
    )
    returns = np.zeros((args.eval_num_trials, n, E), dtype=np.float32)
    successes = np.zeros((args.eval_num_trials, n, E), dtype=bool)
    assigned_by_round = []
    rng = np.random.default_rng(args.seed + 424242)

    recorder = make_recorder(args, n, update_idx, global_timesteps, plot_dir)

    plot_enabled = bool(getattr(args, "eval_plot_paths", True)) and is_pointmaze_task_set(args.task_set) and n > 0
    plot_start_idx = min(int(getattr(args, "eval_plot_env_idx", 0)), max(n - 1, 0))
    plot_num_tasks = max(1, int(getattr(args, "eval_plot_num_tasks", 1)))
    plot_env_indices = list(range(plot_start_idx, min(n, plot_start_idx + plot_num_tasks)))
    plot_records = {
        idx: {"trajectories": [], "episode_starts": [], "episode_goals": [], "task_info": {}}
        for idx in plot_env_indices
    }

    try:
        policy.eval()
        for round_idx in range(args.eval_num_trials):
            assigned = make_eval_assignment(eval_class_names, n, rng)
            assigned_by_round.append(assigned)
            assigned = sample_vector_env_tasks(envs, assigned)
            raw_obs, reset_info = envs.reset()
            raw_obs_for_plot = raw_obs
            plot_this_round = plot_enabled and round_idx == 0
            if plot_this_round:
                for plot_env_idx in plot_env_indices:
                    plot_records[plot_env_idx]["task_info"] = _pointmaze_plot_task_info(envs, reset_info, plot_env_idx)
            raw_obs = obs_rms.normalize(raw_obs) if obs_rms is not None else raw_obs
            aug_obs = augmenter.reset_obs(raw_obs)
            if method == "ecet":
                prev_eps_observations = np.zeros((n, policy.num_episodes, T, D), dtype=np.float32)
            elif method == "rl2":
                rl2_hidden = policy.initial_hidden(n, DEVICE)
            for ep in range(E):
                prev_observations_full = np.zeros((n, T, D), dtype=np.float32)
                past_observations = np.zeros((n, getattr(policy, "obs_horizon", 1), D), dtype=np.float32)
                if ep > 0:
                    raw_obs, reset_info = envs.reset()
                    raw_obs_for_plot = raw_obs
                    raw_obs = obs_rms.normalize(raw_obs) if obs_rms is not None else raw_obs
                    aug_obs = augmenter.reset_obs(raw_obs)
                else:
                    # raw_obs_for_plot was captured before optional observation normalization.
                    pass

                ep_ret = np.zeros(n, dtype=np.float32)
                ep_succ = np.zeros(n, dtype=bool)
                active = np.ones(n, dtype=bool)
                if recorder is not None:
                    recorder.begin_episode(raw_obs_for_plot, [pointmaze_task_plot_info_from_vector_info(reset_info, i) for i in range(n)], round_idx, ep)
                plot_current_paths = {}
                if plot_this_round:
                    for plot_env_idx in plot_env_indices:
                        plot_current_paths[plot_env_idx] = [np.asarray(raw_obs_for_plot[plot_env_idx, :2], dtype=np.float32).copy()]
                        ep_reset_info = pointmaze_task_plot_info_from_vector_info(reset_info, plot_env_idx)
                        plot_records[plot_env_idx]["episode_starts"].append(
                            ep_reset_info.get("agent_xy", raw_obs_for_plot[plot_env_idx, :2])
                        )
                        plot_records[plot_env_idx]["episode_goals"].append(ep_reset_info.get("goal_xy", None))

                for step in range(T):
                    if method == "ecet":
                        prev_eps_observations, mem = _ecet_update_memory(
                            prev_eps_observations, prev_observations_full, past_observations, aug_obs,
                            step, policy.num_episodes, policy.obs_horizon,
                        )
                        mean, log_std, _ = policy.forward_memory(torch.as_tensor(mem, dtype=torch.float32, device=DEVICE))
                    elif method == "trmrl":
                        past_observations, mem = _trmrl_update_memory(past_observations, aug_obs, step, policy.obs_horizon)
                        mean, log_std, _ = policy.forward_memory(torch.as_tensor(mem, dtype=torch.float32, device=DEVICE))
                    elif method == "rl2":
                        mean, log_std, _, rl2_hidden = policy.forward_step(torch.as_tensor(aug_obs, dtype=torch.float32, device=DEVICE), rl2_hidden)
                    else:
                        raise ValueError(method)
                    if args.eval_stochastic:
                        dist = torch.distributions.Normal(mean, log_std.exp())
                        action = dist.sample()
                    else:
                        action = mean
                    action_np = action.detach().cpu().numpy().astype(np.float32)
                    active_before = active.copy()
                    next_raw_obs, reward, terminated, truncated, info = envs.step(action_np)
                    if recorder is not None:
                        recorder.step(next_raw_obs, get_success_array(info, n), active_before)
                    if plot_current_paths:
                        for plot_env_idx, plot_current_path in plot_current_paths.items():
                            if active_before[plot_env_idx]:
                                plot_current_path.append(np.asarray(next_raw_obs[plot_env_idx, :2], dtype=np.float32).copy())
                    done = get_episode_done_array(info, terminated, truncated, n)
                    ep_ret += reward
                    ep_succ = np.logical_or(ep_succ, get_success_array(info, n))
                    next_obs = obs_rms.normalize(next_raw_obs) if obs_rms is not None else next_raw_obs
                    aug_obs = augmenter.step_obs(next_obs, action_np, reward, done)
                    active = np.logical_and(active, np.logical_not(done))
                    if done.all():
                        break
                if recorder is not None:
                    recorder.end_episode()
                if plot_current_paths:
                    for plot_env_idx, plot_current_path in plot_current_paths.items():
                        plot_records[plot_env_idx]["trajectories"].append(np.stack(plot_current_path, axis=0))
                returns[round_idx, :, ep] = ep_ret
                successes[round_idx, :, ep] = ep_succ

        if recorder is not None:
            recorder.decorate_plot_records(plot_records, E)
            recorder.save()
        _save_pointmaze_eval_path_records(
            plot_records if plot_enabled else None,
            plot_dir,
            update_idx=update_idx,
            global_timesteps=global_timesteps,
        )
        return summarize_adaptation_curve(returns, successes, assigned_by_round, args.eval_report_lengths, method_name=f"reference_meta_ppo_{method}")
    finally:
        policy.train()
        envs.close()


def train_reference_meta_ppo(method: str, args):
    finalize_eval_args(args, train_trial_attr="episodes_per_trial")
    if getattr(args, "eval_plot_env_idx", 0) < 0:
        raise ValueError("--eval_plot_env_idx must be non-negative.")
    if getattr(args, "eval_plot_num_tasks", 1) <= 0:
        raise ValueError("--eval_plot_num_tasks must be positive.")
    if getattr(args, "num_save_rollout_path", 0) < 0:
        raise ValueError("--num_save_rollout_path must be non-negative.")
    if args.entropy_method == "max" and args.center_adv:
        raise ValueError("reference implementation requires center_adv=False when entropy_method='max'. Use --no_center_adv or the RL2 wrapper defaults.")
    if args.entropy_method == "no_entropy" and args.policy_ent_coeff != 0.0:
        raise ValueError("reference implementation requires policy_ent_coeff=0 when entropy_method='no_entropy'.")
    if args.annealing_std:
        args.annealing_rate = (args.min_std / args.init_std) ** (3.0 / (args.num_envs * 2 * args.num_updates))
    else:
        args.annealing_rate = 1.0
    set_seed(args.seed)
    meta = build_pointmaze_suite(args) if is_pointmaze_task_set(args.task_set) else build_metaworld(args.task_set, args.env_name)
    # Build a small temporary vector env to infer spaces. If sampler_chunk_size
    # is active, the actual rollout envs are created per chunk below.
    chunk_size_cfg = int(getattr(args, "sampler_chunk_size", 0) or 0)
    probe_env_count = min(int(args.num_envs), chunk_size_cfg) if chunk_size_cfg > 0 else int(args.num_envs)
    envs, classes, tasks = make_envs(meta, "train", args.task_set, args.env_name, probe_env_count, args.seed, args=args)
    class_names = list(classes.keys())
    rng = np.random.default_rng(args.seed + 12345)
    obs_dim = envs.single_observation_space.shape[0]
    act_dim = envs.single_action_space.shape[0]
    augmenter = RL2Augmenter(obs_dim, act_dim)
    obs_rms = RunningMeanStd(shape=(obs_dim,)) if args.normalize_obs else None
    if chunk_size_cfg > 0:
        envs.close()
        envs = None

    if method == "ecet":
        policy = ECETPolicy(
            augmenter.aug_dim,
            act_dim,
            d_model=args.d_model,
            nhead=args.nhead,
            num_encoder_layers_IET=args.num_encoder_layers_iet,
            num_encoder_layers_CET=args.num_encoder_layers_cet,
            dim_feedforward=args.dim_feedforward,
            dropout=args.dropout,
            obs_horizon=args.obs_horizon,
            num_episodes=args.ecet_num_memory_episodes,
            init_std=args.init_std,
            min_std=args.min_std,
            max_std=args.max_std,
            learn_std=args.learn_std,
            annealing_rate=args.annealing_rate,
            remove_ln=args.remove_ln,
            tfixup=args.tfixup,
            output_weights_scale=getattr(args, "output_weights_scale", 1.0),
        ).to(DEVICE)
    elif method == "trmrl":
        policy = TrMRLPolicy(
            augmenter.aug_dim,
            act_dim,
            d_model=args.d_model,
            nhead=args.nhead,
            num_encoder_layers=args.num_encoder_layers,
            dim_feedforward=args.dim_feedforward,
            dropout=args.dropout,
            obs_horizon=args.obs_horizon,
            init_std=args.init_std,
            min_std=args.min_std,
            max_std=args.max_std,
            learn_std=args.learn_std,
            annealing_rate=args.annealing_rate,
            remove_ln=args.remove_ln,
            tfixup=args.tfixup,
            output_weights_scale=getattr(args, "output_weights_scale", 1.0),
        ).to(DEVICE)
    elif method == "rl2":
        policy = RL2GRUPolicy(augmenter.aug_dim, act_dim, hidden_dim=args.rl2_hidden_dim,
                                         init_std=args.init_std, min_std=args.min_std, max_std=args.max_std,
                                         learn_std=args.learn_std, annealing_rate=args.annealing_rate).to(DEVICE)
    else:
        raise ValueError(method)

    value_fn = GaussianValueFunction(augmenter.aug_dim, init_std=args.init_std, learn_std=args.learn_std).to(DEVICE)
    policy_optimizer = optim.AdamW(policy.parameters(), lr=args.policy_lr)
    vf_optimizer = optim.AdamW(value_fn.parameters(), lr=args.vf_lr)
    out_dir = make_run_dir(args, method)
    print(f"Run directory: {out_dir}")
    print(f"Method: {method} | Reference-equivalent RL2PPO path | device={DEVICE}")
    expected_steps = int(args.num_envs) * int(args.episodes_per_trial) * int(args.rollout_steps)
    if method == "ecet":
        ecet_mem_gib = (
            int(args.num_envs)
            * int(args.episodes_per_trial)
            * int(args.rollout_steps)
            * int(args.ecet_num_memory_episodes)
            * int(args.obs_horizon)
            * int(augmenter.aug_dim)
            * 4
            / (1024 ** 3)
        )
        print(
            f"Config: num_envs={args.num_envs} episodes_per_trial={args.episodes_per_trial} "
            f"ecet_num_memory_episodes={args.ecet_num_memory_episodes} "
            f"rollout_steps={args.rollout_steps} expected_steps_per_update={expected_steps} "
            f"sampler_chunk_size={getattr(args, 'sampler_chunk_size', 0)} "
            f"value_grad_clip={getattr(args, 'value_grad_clip', 5.0)} "
            f"ecet_policy_memory_float32≈{ecet_mem_gib:.2f}GiB "
            f"rollout_storage_device={args.rollout_storage_device} "
            f"empty_cuda_cache_after_rollout={getattr(args, 'empty_cuda_cache_after_rollout', False)}"
        )
    else:
        print(
            f"Config: num_envs={args.num_envs} episodes_per_trial={args.episodes_per_trial} "
            f"rollout_steps={args.rollout_steps} expected_steps_per_update={expected_steps} "
            f"sampler_chunk_size={getattr(args, 'sampler_chunk_size', 0)} value_grad_clip={getattr(args, 'value_grad_clip', 5.0)} "
            f"tfixup={getattr(args, 'tfixup', None)} remove_ln={getattr(args, 'remove_ln', None)} "
            f"learn_std={getattr(args, 'learn_std', None)} policy_ent_coeff={getattr(args, 'policy_ent_coeff', None)} "
            f"output_weights_scale={getattr(args, 'output_weights_scale', None)}"
        )

    metrics_path = os.path.join(out_dir, "metrics.csv")
    task_path = os.path.join(out_dir, "task_metrics.csv")
    eval_task_path = os.path.join(out_dir, "eval_task_metrics.csv")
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
        csv.writer(f).writerow(["update", "timesteps", "loss", "policy_loss", "value_loss", "entropy", "trial_return", "final_return", "final_success", "anysuccess", *eval_keys])
    with open(task_path, "w", newline="") as f:
        csv.writer(f).writerow(["update", "timesteps", "env_name", "num_envs", "trial_return", "final_return", "final_success", "anysuccess", "mean_ep_success"])

    global_steps = 0
    for update in range(args.num_updates):
        t0 = time.time()
        if DEVICE.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        sampler_chunk_size = int(getattr(args, "sampler_chunk_size", 0) or 0)
        if sampler_chunk_size > 0 and sampler_chunk_size < int(args.num_envs):
            worker_ids = np.arange(int(args.num_envs))
            rng.shuffle(worker_ids)
            chunks = [worker_ids[start : start + sampler_chunk_size] for start in range(0, int(args.num_envs), sampler_chunk_size)]
        else:
            chunks = [np.arange(int(args.num_envs))]

        chunk_losses, chunk_p_losses, chunk_v_losses, chunk_ents = [], [], [], []
        chunk_trial_returns, chunk_final_returns = [], []
        chunk_final_successes, chunk_anysuccesses = [], []
        all_task_rows = []

        for chunk_idx, chunk_worker_ids in enumerate(chunks):
            chunk_args = copy.copy(args)
            chunk_args.num_envs = int(len(chunk_worker_ids))
            chunk_seed = int(args.seed) + 100000 * (update + 1) + 1000 * chunk_idx
            if envs is None:
                rollout_envs, _, _ = make_envs(meta, "train", args.task_set, args.env_name, chunk_args.num_envs, chunk_seed, args=chunk_args)
            else:
                rollout_envs = envs

            batch = None
            try:
                if getattr(args, "log_cuda_memory", False):
                    msg = _cuda_mem_summary(f"before collect u{update+1} c{chunk_idx+1}")
                    if msg:
                        print(msg)
                if args.random_task_sample:
                    assigned = sample_vector_env_tasks(rollout_envs, None)
                else:
                    assigned = make_balanced_class_assignment(class_names, chunk_args.num_envs, rng)
                    assigned = sample_vector_env_tasks(rollout_envs, assigned)
                save_rollout_paths = (
                    is_pointmaze_task_set(args.task_set)
                    and int(getattr(args, "num_save_rollout_path", 0)) > 0
                    and ((update + 1) % int(getattr(args, "num_save_rollout_path", 0)) == 0)
                )
                batch = collect_rl2_trial(
                    rollout_envs,
                    policy,
                    value_fn,
                    augmenter,
                    assigned,
                    chunk_args,
                    method,
                    obs_rms=obs_rms,
                    save_rollout_paths=save_rollout_paths,
                )
                if getattr(args, "log_cuda_memory", False):
                    msg = _cuda_mem_summary(f"after collect u{update+1} c{chunk_idx+1}")
                    if msg:
                        print(msg)
                # Count the transitions that are actually eligible for optimization.
                # Early PointMaze success marks later per-env rows invalid, so the
                # counter no longer reports the full max-length padding.
                global_steps += int(batch.valid.sum().item())
                if save_rollout_paths:
                    _save_pointmaze_train_path_records(
                        batch.path_records,
                        out_dir,
                        update_idx=update + 1,
                        global_timesteps=global_steps,
                        chunk_idx=chunk_idx,
                        num_chunks=len(chunks),
                    )
                loss, p_loss, v_loss, ent = ppo_update_reference_style(policy, value_fn, policy_optimizer, vf_optimizer, batch, chunk_args, method)
                if getattr(args, "log_cuda_memory", False):
                    msg = _cuda_mem_summary(f"after update u{update+1} c{chunk_idx+1}")
                    if msg:
                        print(msg)

                chunk_losses.append(loss)
                chunk_p_losses.append(p_loss)
                chunk_v_losses.append(v_loss)
                chunk_ents.append(ent)
                chunk_trial_returns.append(float(batch.ep_returns.sum(axis=1).mean()))
                chunk_final_returns.append(float(batch.ep_returns[:, -1].mean()))
                chunk_final_successes.append(float(batch.ep_successes[:, -1].mean()))
                chunk_anysuccesses.append(float(batch.ep_successes.any(axis=1).mean()))
                all_task_rows.extend(summarize_by_class(assigned, batch.ep_returns, batch.ep_successes))
            finally:
                _release_rollout_batch(batch, args, label=f"u{update+1}_c{chunk_idx+1}")
                batch = None
                if getattr(args, "log_cuda_memory", False):
                    msg = _cuda_mem_summary(f"after release u{update+1} c{chunk_idx+1}")
                    if msg:
                        print(msg)
                if envs is None:
                    rollout_envs.close()

        loss = float(np.nanmean(chunk_losses))
        p_loss = float(np.nanmean(chunk_p_losses))
        v_loss = float(np.nanmean(chunk_v_losses))
        ent = float(np.nanmean(chunk_ents))
        trial_return = float(np.mean(chunk_trial_returns))
        final_return = float(np.mean(chunk_final_returns))
        final_success = float(np.mean(chunk_final_successes))
        anysuccess = float(np.mean(chunk_anysuccesses))

        eval_summaries = {k: np.nan for k in eval_keys}
        budget_reached = bool(getattr(args, "target_env_steps", 0) and global_steps >= args.target_env_steps)
        budget_final = bool(getattr(args, "target_env_steps", 0) and update + 1 == args.num_updates)
        if (args.eval_interval and (update + 1) % args.eval_interval == 0) or budget_reached or budget_final:
            summaries, eval_rows = evaluate_reference_meta_ppo(
                policy,
                meta,
                args,
                method,
                augmenter,
                obs_rms=obs_rms,
                plot_dir=os.path.join(out_dir, "eval_path_plots"),
                update_idx=update + 1,
                global_timesteps=global_steps,
            )
            eval_summaries.update(summaries)
            append_eval_rows(eval_task_path, update + 1, global_steps, eval_rows)
        with open(metrics_path, "a", newline="") as f:
            csv.writer(f).writerow([update + 1, global_steps, loss, p_loss, v_loss, ent, trial_return, final_return, final_success, anysuccess, *[eval_summaries.get(k, np.nan) for k in eval_keys]])
        with open(task_path, "a", newline="") as f:
            w = csv.writer(f)
            for row in all_task_rows:
                w.writerow([update + 1, global_steps, row["env_name"], row["num_envs"], row["trial_return"], row["final_return"], row["final_success"], row["anysuccess"], row["mean_ep_success"]])
        print(
            f"Update {update+1}/{args.num_updates} | steps={global_steps} | "
            f"chunks={len(chunks)}x{int(getattr(args, 'sampler_chunk_size', 0) or args.num_envs)} | "
            f"loss={loss:.4f} p={p_loss:.4f} v={v_loss:.4f} ent={ent:.4f} | "
            f"trial_return={trial_return:.2f} final_success={100*final_success:.1f}% any={100*anysuccess:.1f}% | "
            f"time={time.time()-t0:.1f}s"
        )
        if budget_reached:
            break

    torch.save({"policy": policy.state_dict(), "value_function": value_fn.state_dict(), "args": vars(args), "method": method}, os.path.join(out_dir, f"reference_meta_ppo_{method}.pth"))
    if envs is not None:
        envs.close()
