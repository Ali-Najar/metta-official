
"""Native PyTorch PEARL for Meta-World.

The update follows reference implementation's PEARL implementation rather than a PPO-style shortcut:

* One replay buffer and one encoder/context replay buffer per training task.
* Context encoder q(z|c) with product-of-Gaussians aggregation.
* Tanh-Gaussian actor conditioned on [obs, z].
* Twin Q-functions, value function, target value function, SAC-style losses.
* KL penalty on the information bottleneck and reference implementation-style data collection phases:
  initial random/prior data, prior exploration, posterior exploration, and extra
  posterior data for RL-only updates.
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
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import metaworld
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from reference_meta_ppo_common import DEVICE, build_metaworld, make_balanced_class_assignment, set_seed, should_mask_goal
from utils import make_task_vector_env, sample_vector_env_tasks, reset_vector_env_indices, make_single_task_sampler_env, MetaWorldTaskSamplerEnv, RunningMeanStd, get_success_array, PointMazeTaskSamplerEnv, build_pointmaze_suite, is_pointmaze_task_set, get_episode_done_array
from metatest_utils import (
    append_eval_rows,
    finalize_eval_args,
    make_eval_assignment,
    parse_int_list,
    summarize_adaptation_curve,
)

LOG_SIG_MAX = 2.0
LOG_SIG_MIN = -20.0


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



class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_sizes=(300, 300, 300), activation=nn.ReLU):
        super().__init__()
        layers = []
        last = input_dim
        for h in hidden_sizes:
            lin = nn.Linear(last, h)
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)
            layers += [lin, activation()]
            last = h
        out = nn.Linear(last, output_dim)
        nn.init.xavier_uniform_(out.weight)
        nn.init.zeros_(out.bias)
        layers.append(out)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class TanhGaussianPolicy(nn.Module):
    def __init__(self, obs_dim, action_dim, latent_dim, hidden_sizes=(300, 300, 300)):
        super().__init__()
        self.action_dim = action_dim
        self.body = MLP(obs_dim + latent_dim, hidden_sizes[-1], hidden_sizes[:-1] if len(hidden_sizes) > 1 else (), activation=nn.ReLU)
        self.mean = nn.Linear(hidden_sizes[-1], action_dim)
        self.log_std = nn.Linear(hidden_sizes[-1], action_dim)
        nn.init.xavier_uniform_(self.mean.weight); nn.init.zeros_(self.mean.bias)
        nn.init.xavier_uniform_(self.log_std.weight); nn.init.zeros_(self.log_std.bias)

    def forward(self, obs, z, deterministic=False, return_log_prob=True):
        h = self.body(torch.cat([obs, z], dim=-1))
        mean = self.mean(h)
        log_std = torch.clamp(self.log_std(h), LOG_SIG_MIN, LOG_SIG_MAX)
        std = log_std.exp()
        dist = torch.distributions.Normal(mean, std)
        if deterministic:
            pre_tanh = mean
        else:
            pre_tanh = dist.rsample()
        action = torch.tanh(pre_tanh)
        if return_log_prob:
            log_prob = dist.log_prob(pre_tanh).sum(dim=-1, keepdim=True)
            log_prob -= torch.log(1.0 - action.pow(2) + 1e-6).sum(dim=-1, keepdim=True)
        else:
            log_prob = None
        return action, mean, log_std, log_prob, pre_tanh


class ContextEncoder(nn.Module):
    def __init__(self, context_dim, latent_dim, hidden_sizes=(200, 200, 200), use_information_bottleneck=True):
        super().__init__()
        self.latent_dim = latent_dim
        self.use_information_bottleneck = use_information_bottleneck
        out_dim = latent_dim * 2 if use_information_bottleneck else latent_dim
        self.net = MLP(context_dim, out_dim, hidden_sizes, activation=nn.ReLU)
        self._last_mu = None
        self._last_var = None

    def forward(self, context):
        # context: [tasks, batch, context_dim]
        params = self.net(context)
        if self.use_information_bottleneck:
            mu = params[..., :self.latent_dim]
            logvar = torch.clamp(params[..., self.latent_dim:], -10.0, 2.0)
            var = torch.exp(logvar)
            z_mu, z_var = product_of_gaussians(mu, var)
            z = z_mu + torch.randn_like(z_mu) * torch.sqrt(z_var)
            self._last_mu = z_mu
            self._last_var = z_var
            return z, z_mu, z_var
        else:
            z = params.mean(dim=1)
            self._last_mu = z
            self._last_var = torch.ones_like(z)
            return z, z, torch.ones_like(z)

    def kl_divergence(self):
        if self._last_mu is None:
            return torch.zeros((), device=DEVICE)
        mu, var = self._last_mu, self._last_var
        return 0.5 * torch.sum(mu.pow(2) + var - torch.log(var + 1e-8) - 1.0, dim=-1).mean()


def product_of_gaussians(mus, vars_):
    # Product across context transitions. Clamp variances for numerical stability.
    vars_ = torch.clamp(vars_, min=1e-7)
    precision = 1.0 / vars_
    precision_sum = precision.sum(dim=1)
    mu = (mus * precision).sum(dim=1) / precision_sum
    var = 1.0 / precision_sum
    return mu, var


class ReplayBuffer:
    def __init__(self, obs_dim, action_dim, capacity):
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((self.capacity, 1), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.dones = np.zeros((self.capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, obs, action, reward, next_obs, done):
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr, 0] = reward
        self.next_obs[self.ptr] = next_obs
        self.dones[self.ptr, 0] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def can_sample(self, n):
        return self.size >= n

    def sample(self, n):
        idx = np.random.randint(0, self.size, size=n)
        return dict(obs=self.obs[idx], actions=self.actions[idx], rewards=self.rewards[idx], next_obs=self.next_obs[idx], dones=self.dones[idx])


def np_to_torch(x):
    return torch.as_tensor(x, dtype=torch.float32, device=DEVICE)


@dataclass
class TaskHandle:
    env: MetaWorldTaskSamplerEnv
    env_name: str


class NativePEARL:
    def __init__(self, obs_dim, action_dim, args):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.latent_dim = args.latent_dim
        self.use_next_obs_in_context = args.use_next_obs_in_context
        self.use_information_bottleneck = args.use_information_bottleneck
        self.reward_scale = args.reward_scale
        self.discount = args.discount
        self.soft_target_tau = args.soft_target_tau
        self.kl_lambda = args.kl_lambda
        context_dim = obs_dim + action_dim + 1 + (obs_dim if args.use_next_obs_in_context else 0)
        hidden = tuple(args.net_size for _ in range(3))
        enc_hidden = tuple(args.encoder_hidden_size for _ in range(3))
        self.context_encoder = ContextEncoder(context_dim, args.latent_dim, enc_hidden, args.use_information_bottleneck).to(DEVICE)
        self.policy = TanhGaussianPolicy(obs_dim, action_dim, args.latent_dim, hidden).to(DEVICE)
        self.qf1 = MLP(obs_dim + action_dim + args.latent_dim, 1, hidden).to(DEVICE)
        self.qf2 = MLP(obs_dim + action_dim + args.latent_dim, 1, hidden).to(DEVICE)
        self.vf = MLP(obs_dim + args.latent_dim, 1, hidden).to(DEVICE)
        self.target_vf = MLP(obs_dim + args.latent_dim, 1, hidden).to(DEVICE)
        self.target_vf.load_state_dict(self.vf.state_dict())
        self.policy_optimizer = optim.Adam(self.policy.parameters(), lr=args.policy_lr)
        self.qf1_optimizer = optim.Adam(self.qf1.parameters(), lr=args.qf_lr)
        self.qf2_optimizer = optim.Adam(self.qf2.parameters(), lr=args.qf_lr)
        self.vf_optimizer = optim.Adam(self.vf.parameters(), lr=args.vf_lr)
        self.context_optimizer = optim.Adam(self.context_encoder.parameters(), lr=args.context_lr)
        self.policy_mean_reg_coeff = args.policy_mean_reg_coeff
        self.policy_std_reg_coeff = args.policy_std_reg_coeff
        self.policy_pre_activation_coeff = args.policy_pre_activation_coeff

    def prior_z(self, num_tasks=1):
        return torch.randn(num_tasks, self.latent_dim, device=DEVICE)

    def infer_posterior(self, context_np, deterministic: bool = False):
        context = np_to_torch(context_np)
        z, z_mu, _ = self.context_encoder(context)
        return z_mu if deterministic else z

    def update_target(self):
        with torch.no_grad():
            for tp, p in zip(self.target_vf.parameters(), self.vf.parameters()):
                tp.data.mul_(1.0 - self.soft_target_tau).add_(p.data, alpha=self.soft_target_tau)

    def optimize(self, replay_buffers: List[ReplayBuffer], context_buffers: List[ReplayBuffer], indices: np.ndarray, args):
        n_tasks = len(indices)
        context_np = []
        obs_np, act_np, rew_np, next_np, done_np = [], [], [], [], []
        for idx in indices:
            ctx = context_buffers[int(idx)].sample(args.embedding_batch_size)
            c = np.concatenate([ctx["obs"], ctx["actions"], ctx["rewards"]], axis=-1)
            if args.use_next_obs_in_context:
                c = np.concatenate([c, ctx["next_obs"]], axis=-1)
            context_np.append(c[None])
            b = replay_buffers[int(idx)].sample(args.batch_size)
            obs_np.append(b["obs"][None]); act_np.append(b["actions"][None]); rew_np.append(b["rewards"][None]); next_np.append(b["next_obs"][None]); done_np.append(b["dones"][None])
        context = np_to_torch(np.vstack(context_np))
        obs = np_to_torch(np.vstack(obs_np))
        actions = np_to_torch(np.vstack(act_np))
        rewards = np_to_torch(np.vstack(rew_np))
        next_obs = np_to_torch(np.vstack(next_np))
        dones = np_to_torch(np.vstack(done_np))

        z, _, _ = self.context_encoder(context)
        z_b = z[:, None, :].expand(n_tasks, args.batch_size, self.latent_dim)
        flat_obs = obs.reshape(n_tasks * args.batch_size, self.obs_dim)
        flat_actions = actions.reshape(n_tasks * args.batch_size, self.action_dim)
        flat_next = next_obs.reshape(n_tasks * args.batch_size, self.obs_dim)
        flat_z = z_b.reshape(n_tasks * args.batch_size, self.latent_dim)
        flat_rewards = rewards.reshape(n_tasks * args.batch_size, 1) * self.reward_scale
        flat_dones = dones.reshape(n_tasks * args.batch_size, 1)

        # New actions and log-probs from current policy.
        new_actions, pol_mean, pol_log_std, log_pi, pre_tanh = self.policy(flat_obs, flat_z, deterministic=False, return_log_prob=True)

        # Q + encoder update. This intentionally lets qf_loss train the context encoder,
        # exactly like reference implementation PEARL does through task_z.
        q1_pred = self.qf1(torch.cat([flat_obs, flat_actions, flat_z], dim=-1))
        q2_pred = self.qf2(torch.cat([flat_obs, flat_actions, flat_z], dim=-1))
        with torch.no_grad():
            target_v = self.target_vf(torch.cat([flat_next, flat_z], dim=-1))
            q_target = flat_rewards + (1.0 - flat_dones) * self.discount * target_v
        qf_loss = F.mse_loss(q1_pred, q_target) + F.mse_loss(q2_pred, q_target)
        kl_loss = self.kl_lambda * self.context_encoder.kl_divergence() if self.use_information_bottleneck else torch.zeros((), device=DEVICE)
        self.context_optimizer.zero_grad(set_to_none=True)
        self.qf1_optimizer.zero_grad(set_to_none=True)
        self.qf2_optimizer.zero_grad(set_to_none=True)
        (qf_loss + kl_loss).backward()
        self.qf1_optimizer.step(); self.qf2_optimizer.step(); self.context_optimizer.step()

        # V update with detached z.
        z_det = flat_z.detach()
        with torch.no_grad():
            q_new_1 = self.qf1(torch.cat([flat_obs, new_actions, z_det], dim=-1))
            q_new_2 = self.qf2(torch.cat([flat_obs, new_actions, z_det], dim=-1))
            min_q_new = torch.min(q_new_1, q_new_2)
            v_target = min_q_new - log_pi
        v_pred = self.vf(torch.cat([flat_obs, z_det], dim=-1))
        vf_loss = F.mse_loss(v_pred, v_target)
        self.vf_optimizer.zero_grad(set_to_none=True)
        vf_loss.backward()
        self.vf_optimizer.step()
        self.update_target()

        # Policy update with detached z.
        new_actions, pol_mean, pol_log_std, log_pi, pre_tanh = self.policy(flat_obs, z_det, deterministic=False, return_log_prob=True)
        q_pi_1 = self.qf1(torch.cat([flat_obs, new_actions, z_det], dim=-1))
        q_pi_2 = self.qf2(torch.cat([flat_obs, new_actions, z_det], dim=-1))
        min_q_pi = torch.min(q_pi_1, q_pi_2)
        policy_loss = (log_pi - min_q_pi).mean()
        reg = self.policy_mean_reg_coeff * pol_mean.pow(2).mean() + self.policy_std_reg_coeff * pol_log_std.pow(2).mean() + self.policy_pre_activation_coeff * pre_tanh.pow(2).sum(dim=-1).mean()
        policy_loss = policy_loss + reg
        self.policy_optimizer.zero_grad(set_to_none=True)
        policy_loss.backward()
        self.policy_optimizer.step()
        return dict(qf_loss=float(qf_loss.detach().cpu()), vf_loss=float(vf_loss.detach().cpu()), policy_loss=float(policy_loss.detach().cpu()), kl=float(kl_loss.detach().cpu()))

    def state_dict(self):
        return dict(policy=self.policy.state_dict(), context_encoder=self.context_encoder.state_dict(), qf1=self.qf1.state_dict(), qf2=self.qf2.state_dict(), vf=self.vf.state_dict(), target_vf=self.target_vf.state_dict())


def make_task_handles(meta, args, n_tasks):
    classes = meta.train_classes
    tasks = meta.train_tasks
    names = list(classes.keys())
    rng = np.random.default_rng(args.seed + 2468)
    if args.task_set == "ML1":
        assigned = [args.env_name] * n_tasks
    else:
        assigned = make_balanced_class_assignment(names, n_tasks, rng)
    handles = []
    for i, name in enumerate(assigned):
        env = make_single_task_sampler_env(
            classes,
            tasks,
            seed=args.seed + 10000 + i,
            mask_goal=should_mask_goal(args.task_set),
            args=args,
            max_episode_steps=args.rollout_steps,
        )
        env.sample_new_task(env_name=name)
        handles.append(TaskHandle(env, name))
    return handles


def collect_steps(model: NativePEARL, handle: TaskHandle, replay: ReplayBuffer, context: ReplayBuffer, args, steps: int, obs_rms: Optional[RunningMeanStd], use_posterior: bool, add_to_context: bool, deterministic=False):
    raw_obs, _ = handle.env.reset()
    if obs_rms is not None:
        obs_rms.update(raw_obs[None, :])
        obs = obs_rms.normalize(raw_obs)
    else:
        obs = raw_obs.astype(np.float32)
    if use_posterior and context.size >= max(1, min(args.embedding_batch_size, context.size)):
        ctx = context.sample(min(args.embedding_batch_size, context.size))
        c = np.concatenate([ctx["obs"], ctx["actions"], ctx["rewards"]], axis=-1)
        if args.use_next_obs_in_context:
            c = np.concatenate([c, ctx["next_obs"]], axis=-1)
        if c.shape[0] < args.embedding_batch_size:
            pad = np.repeat(c[-1:], args.embedding_batch_size - c.shape[0], axis=0)
            c = np.concatenate([c, pad], axis=0)
        z = model.infer_posterior(c[None]).detach()
    else:
        z = model.prior_z(1)
    total_ret = 0.0
    any_success = False
    collected = 0
    while collected < steps:
        obs_t = np_to_torch(obs[None])
        with torch.no_grad():
            action_t, mean, log_std, logp, _ = model.policy(obs_t, z, deterministic=deterministic, return_log_prob=False)
        action = action_t.squeeze(0).cpu().numpy().astype(np.float32)
        next_raw, reward, terminated, truncated, info = handle.env.step(action)
        done = bool(terminated or truncated or info.get("episode_done", False))
        success = bool(info.get("success", False))
        any_success = any_success or success
        if obs_rms is not None:
            obs_rms.update(next_raw[None, :])
            next_obs = obs_rms.normalize(next_raw)
        else:
            next_obs = next_raw.astype(np.float32)
        replay.add(obs, action, float(reward), next_obs, done)
        if add_to_context:
            context.add(obs, action, float(reward), next_obs, done)
        obs = next_obs
        total_ret += float(reward)
        collected += 1
        if done:
            raw_obs, _ = handle.env.reset()
            if obs_rms is not None:
                obs_rms.update(raw_obs[None, :])
                obs = obs_rms.normalize(raw_obs)
            else:
                obs = raw_obs.astype(np.float32)
            if use_posterior and context.size >= args.embedding_batch_size and (collected // max(1, args.update_post_train)):
                ctx = context.sample(args.embedding_batch_size)
                c = np.concatenate([ctx["obs"], ctx["actions"], ctx["rewards"]], axis=-1)
                if args.use_next_obs_in_context:
                    c = np.concatenate([c, ctx["next_obs"]], axis=-1)
                z = model.infer_posterior(c[None]).detach()
    return total_ret, float(any_success)



def collect_steps_parallel(
    model: NativePEARL,
    handles: List[TaskHandle],
    replay_buffers: List[ReplayBuffer],
    context_buffers: List[ReplayBuffer],
    indices,
    args,
    steps: int,
    obs_rms: Optional[RunningMeanStd],
    use_posterior: bool,
    add_to_context: bool,
    deterministic=False,
):
    """Vectorized PEARL data collection for a batch of task handles.

    This keeps PEARL's per-task replay/context buffers, but steps the selected
    task envs together through the shared Sync/Subproc vector-env helper.
    """
    indices = [int(i) for i in indices]
    if len(indices) == 0:
        return [], []
    classes = handles[0].env.classes
    tasks = handles[0].env.tasks
    names = [handles[i].env_name for i in indices]
    envs = make_task_vector_env(
        classes,
        tasks,
        num_envs=len(indices),
        base_seed=args.seed + 70000 + int(indices[0]),
        mask_goal=should_mask_goal(args.task_set),
        args=args,
        eval_env=False,
        max_episode_steps=args.rollout_steps,
    )
    try:
        sample_vector_env_tasks(envs, names)
        raw_obs, _ = envs.reset()
        if obs_rms is not None:
            obs_rms.update(raw_obs)
            obs = obs_rms.normalize(raw_obs)
        else:
            obs = raw_obs.astype(np.float32)
        B = len(indices)
        returns = np.zeros(B, dtype=np.float32)
        successes = np.zeros(B, dtype=bool)
        collected = 0
        while collected < int(steps):
            z_list = []
            for idx in indices:
                context = context_buffers[idx]
                if use_posterior and context.size >= max(1, min(args.embedding_batch_size, context.size)):
                    ctx = context.sample(min(args.embedding_batch_size, context.size))
                    c = np.concatenate([ctx["obs"], ctx["actions"], ctx["rewards"]], axis=-1)
                    if args.use_next_obs_in_context:
                        c = np.concatenate([c, ctx["next_obs"]], axis=-1)
                    if c.shape[0] < args.embedding_batch_size:
                        pad = np.repeat(c[-1:], args.embedding_batch_size - c.shape[0], axis=0)
                        c = np.concatenate([c, pad], axis=0)
                    z_list.append(model.infer_posterior(c[None]).detach())
                else:
                    z_list.append(model.prior_z(1))
            z = torch.cat(z_list, dim=0)
            obs_t = np_to_torch(obs)
            with torch.no_grad():
                action_t, _, _, _, _ = model.policy(obs_t, z, deterministic=deterministic, return_log_prob=False)
            actions = action_t.cpu().numpy().astype(np.float32)
            next_raw, reward, terminated, truncated, info = envs.step(actions)
            done = get_episode_done_array(info, terminated, truncated, B)
            success = get_success_array(info, B)
            successes = np.logical_or(successes, success)
            returns += np.asarray(reward, dtype=np.float32)
            if obs_rms is not None:
                obs_rms.update(next_raw)
                next_obs = obs_rms.normalize(next_raw)
            else:
                next_obs = next_raw.astype(np.float32)
            for local_i, idx in enumerate(indices):
                replay_buffers[idx].add(obs[local_i], actions[local_i], float(reward[local_i]), next_obs[local_i], bool(done[local_i]))
                if add_to_context:
                    context_buffers[idx].add(obs[local_i], actions[local_i], float(reward[local_i]), next_obs[local_i], bool(done[local_i]))
            obs = next_obs
            collected += 1
            if done.any():
                reset_obs = reset_vector_env_indices(envs, np.nonzero(done)[0].astype(int).tolist())
                if reset_obs:
                    for local_i, raw in reset_obs.items():
                        if obs_rms is not None:
                            obs_rms.update(raw[None, :])
                            obs[local_i] = obs_rms.normalize(raw)
                        else:
                            obs[local_i] = np.asarray(raw, dtype=np.float32)
        return returns.astype(float).tolist(), successes.astype(float).tolist()
    finally:
        envs.close()


def add_pearl_args(parser=None):
    parser = argparse.ArgumentParser() if parser is None else parser
    parser.add_argument("--task_set", choices=["ML1", "ML10", "ML45", "POINTMAZE", "POINTMAZE_POS", "POINTMAZE_WALLS"], default="ML10")
    parser.add_argument("--env_name", default="push-v3")
    parser.add_argument("--num_epochs", type=int, default=1000)
    parser.add_argument("--num_train_tasks", type=int, default=10)
    parser.add_argument("--num_env_workers", type=int, default=0, help="Use N subprocess workers for vectorized PEARL data collection; 0/1 keeps sequential collection, -1 auto.")
    parser.add_argument("--eval_num_env_workers", type=int, default=0, help="Reserved for vectorized PEARL evaluation; 0/1 keeps sequential eval.")
    parser.add_argument("--env_start_method", type=str, default="fork", choices=["fork", "spawn", "forkserver"], help="Multiprocessing start method for subprocess vector envs.")
    parser.add_argument("--latent_dim", type=int, default=7)
    parser.add_argument("--encoder_hidden_size", type=int, default=200)
    parser.add_argument("--net_size", type=int, default=300)
    parser.add_argument("--meta_batch_size", type=int, default=16)
    parser.add_argument("--num_steps_per_epoch", type=int, default=4000)
    parser.add_argument("--num_initial_steps", type=int, default=4000)
    parser.add_argument("--num_tasks_sample", type=int, default=15)
    parser.add_argument("--num_steps_prior", type=int, default=750)
    parser.add_argument("--num_steps_posterior", type=int, default=0)
    parser.add_argument("--num_extra_rl_steps_posterior", type=int, default=750)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--embedding_batch_size", type=int, default=64)
    parser.add_argument("--replay_buffer_size", type=int, default=1000000)
    parser.add_argument("--reward_scale", type=float, default=10.0)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--soft_target_tau", type=float, default=0.005)
    parser.add_argument("--kl_lambda", type=float, default=0.1)
    parser.add_argument("--policy_lr", type=float, default=3e-4)
    parser.add_argument("--qf_lr", type=float, default=3e-4)
    parser.add_argument("--vf_lr", type=float, default=3e-4)
    parser.add_argument("--context_lr", type=float, default=3e-4)
    parser.add_argument("--policy_mean_reg_coeff", type=float, default=1e-3)
    parser.add_argument("--policy_std_reg_coeff", type=float, default=1e-3)
    parser.add_argument("--policy_pre_activation_coeff", type=float, default=0.0)
    parser.add_argument("--use_information_bottleneck", action="store_true", default=True)
    parser.add_argument("--no_information_bottleneck", action="store_false", dest="use_information_bottleneck")
    parser.add_argument("--use_next_obs_in_context", action="store_true")
    parser.add_argument("--normalize_obs", action="store_true", default=True)
    parser.add_argument("--no_normalize_obs", action="store_false", dest="normalize_obs")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--run_root", default="pearl_outputs")
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--update_post_train", type=int, default=1)
    parser.add_argument("--eval_interval", type=int, default=10, help="Run held-out PEARL meta-testing every N epochs. Use 0 to disable.")
    parser.add_argument("--eval_num_tasks", type=int, default=25)
    parser.add_argument("--eval_num_trials", type=int, default=1)
    parser.add_argument("--eval_trial_length", type=int, default=5, help="Episodes in each held-out trial; posterior is updated from context after each episode.")
    parser.add_argument("--eval_report_lengths", type=parse_int_list, default=(1, 5))
    parser.add_argument("--eval_stochastic", action="store_true", help="Sample PEARL actions and latent z during meta-testing instead of deterministic policy/posterior means.")
    add_pointmaze_args(parser)
    return parser


def make_run_dir(args):
    os.makedirs(args.run_root, exist_ok=True)
    base = args.run_name or f"native_pearl_{args.task_set}_{args.env_name}_seed{args.seed}"
    i = 0
    while True:
        out = os.path.join(args.run_root, f"{base}_run{i:03d}")
        if not os.path.exists(out):
            os.makedirs(out); break
        i += 1
    with open(os.path.join(out, "config.json"), "w") as f:
        cfg = vars(args).copy(); cfg["created_at"] = datetime.now().isoformat(timespec="seconds")
        json.dump(cfg, f, indent=2, sort_keys=True)
    return out


def _context_array_from_buffer(buffer: ReplayBuffer, args):
    if buffer.size <= 0:
        return None
    n = min(args.embedding_batch_size, buffer.size)
    ctx = buffer.sample(n)
    c = np.concatenate([ctx["obs"], ctx["actions"], ctx["rewards"]], axis=-1)
    if args.use_next_obs_in_context:
        c = np.concatenate([c, ctx["next_obs"]], axis=-1)
    if c.shape[0] < args.embedding_batch_size:
        pad = np.repeat(c[-1:], args.embedding_batch_size - c.shape[0], axis=0)
        c = np.concatenate([c, pad], axis=0)
    return c[None]


@torch.no_grad()
def _pearl_eval_episode(model: NativePEARL, env: MetaWorldTaskSamplerEnv, context: ReplayBuffer, args, steps: int, obs_rms):
    raw_obs, _ = env.reset()
    obs = obs_rms.normalize(raw_obs) if obs_rms is not None else raw_obs.astype(np.float32)
    c = _context_array_from_buffer(context, args)
    if c is None:
        z = torch.randn(1, model.latent_dim, device=DEVICE) if args.eval_stochastic else torch.zeros(1, model.latent_dim, device=DEVICE)
    else:
        z = model.infer_posterior(c, deterministic=not args.eval_stochastic).detach()
    total_ret = 0.0
    any_success = False
    for _ in range(steps):
        obs_t = np_to_torch(obs[None])
        action_t, _, _, _, _ = model.policy(obs_t, z, deterministic=not args.eval_stochastic, return_log_prob=False)
        action = action_t.squeeze(0).cpu().numpy().astype(np.float32)
        next_raw, reward, terminated, truncated, info = env.step(action)
        done = bool(terminated or truncated or info.get("episode_done", False))
        success = bool(info.get("success", False))
        any_success = any_success or success
        next_obs = obs_rms.normalize(next_raw) if obs_rms is not None else next_raw.astype(np.float32)
        # PEARL adapts at meta-test time by accumulating context on the held-out
        # task. Do not add this to the training replay buffers.
        context.add(obs, action, float(reward), next_obs, done)
        obs = next_obs
        total_ret += float(reward)
        if done:
            break
    return total_ret, float(any_success)


def evaluate_pearl(model: NativePEARL, meta, args, obs_rms=None):
    """Held-out PEARL meta-testing.

    Episode 1 runs from the prior. After each episode, collected transitions are
    added to the task context buffer and the next episode uses q(z|context),
    matching PEARL's posterior-inference adaptation mechanism.
    """
    finalize_eval_args(args, train_trial_attr="eval_trial_length")
    classes = meta.test_classes
    tasks = meta.test_tasks
    eval_class_names = list(classes.keys())
    n = int(args.eval_num_tasks)
    E = int(args.eval_trial_length)
    if (not is_pointmaze_task_set(args.task_set)) and n < len(eval_class_names):
        print(
            f"[pearl] warning: eval_num_tasks={n} is smaller than number of test classes={len(eval_class_names)}; "
            "some test classes will not appear in each eval round."
        )
    returns = np.zeros((args.eval_num_trials, n, E), dtype=np.float32)
    successes = np.zeros((args.eval_num_trials, n, E), dtype=bool)
    assigned_by_round = []
    rng = np.random.default_rng(args.seed + 424242)
    if tasks and getattr(tasks[0], "is_pointmaze_task", False):
        envs = [
            PointMazeTaskSamplerEnv(
                classes,
                tasks,
                seed=args.seed + 30000 + i,
                max_episode_steps=args.rollout_steps,
                include_goal=args.pointmaze_include_goal,
                success_threshold=args.pointmaze_success_threshold,
                start_goal_noise=args.pointmaze_start_goal_noise,
                reward_type=args.pointmaze_reward_type,
                success_mode=args.pointmaze_success_mode,
            )
            for i in range(n)
        ]
    else:
        envs = [MetaWorldTaskSamplerEnv(classes, tasks, seed=args.seed + 30000 + i, mask_goal=should_mask_goal(args.task_set)) for i in range(n)]
    modules = [model.policy, model.context_encoder, model.qf1, model.qf2, model.vf, model.target_vf]
    modes = [m.training for m in modules]
    for m in modules:
        m.eval()
    try:
        for round_idx in range(args.eval_num_trials):
            assigned = make_eval_assignment(eval_class_names, n, rng)
            assigned_by_round.append(assigned)
            contexts = [ReplayBuffer(model.obs_dim, model.action_dim, max(args.embedding_batch_size * args.eval_trial_length * 2, args.rollout_steps * args.eval_trial_length + 1)) for _ in range(n)]
            for env_idx, (env, name) in enumerate(zip(envs, assigned)):
                env.sample_new_task(env_name=name)
                for ep in range(E):
                    ep_ret, ep_succ = _pearl_eval_episode(model, env, contexts[env_idx], args, args.rollout_steps, obs_rms)
                    returns[round_idx, env_idx, ep] = ep_ret
                    successes[round_idx, env_idx, ep] = bool(ep_succ)
        return summarize_adaptation_curve(returns, successes, assigned_by_round, args.eval_report_lengths, method_name="pearl")
    finally:
        for m, mode in zip(modules, modes):
            m.train(mode)
        for env in envs:
            env.close()


def train_pearl(args):
    finalize_eval_args(args, train_trial_attr="eval_trial_length")
    set_seed(args.seed)
    meta = build_pointmaze_suite(args) if is_pointmaze_task_set(args.task_set) else build_metaworld(args.task_set, args.env_name)
    handles = make_task_handles(meta, args, args.num_train_tasks)
    obs_dim = handles[0].env.observation_space.shape[0]
    action_dim = handles[0].env.action_space.shape[0]
    model = NativePEARL(obs_dim, action_dim, args)
    obs_rms = RunningMeanStd(shape=(obs_dim,)) if args.normalize_obs else None
    replay_buffers = [ReplayBuffer(obs_dim, action_dim, args.replay_buffer_size) for _ in handles]
    context_buffers = [ReplayBuffer(obs_dim, action_dim, args.replay_buffer_size) for _ in handles]
    out_dir = make_run_dir(args)
    metrics_path = os.path.join(out_dir, "metrics.csv")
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
        csv.writer(f).writerow(["epoch", "timesteps", "data_return", "data_success", "qf_loss", "vf_loss", "policy_loss", "kl", *eval_keys])
    global_steps = 0
    # Initial prior data for every task, matching reference implementation's initial collection phase.
    print(f"[pearl] collecting initial data: {args.num_initial_steps} steps/task for {len(handles)} tasks")
    if int(getattr(args, "num_env_workers", 0) or 0) not in (0, 1) and len(handles) > 1:
        _rets, _succs = collect_steps_parallel(
            model, handles, replay_buffers, context_buffers, range(len(handles)),
            args, args.num_initial_steps, obs_rms, use_posterior=False, add_to_context=True,
        )
        global_steps += args.num_initial_steps * len(handles)
    else:
        for i, h in enumerate(handles):
            ret, succ = collect_steps(model, h, replay_buffers[i], context_buffers[i], args, args.num_initial_steps, obs_rms, use_posterior=False, add_to_context=True)
            global_steps += args.num_initial_steps
    rng = np.random.default_rng(args.seed + 333)
    try:
        for epoch in range(args.num_epochs):
            t0 = time.time()
            sampled_tasks = rng.choice(len(handles), size=min(args.num_tasks_sample, len(handles)), replace=False)
            data_returns, data_success = [], []
            use_parallel_collect = int(getattr(args, "num_env_workers", 0) or 0) not in (0, 1) and len(sampled_tasks) > 1
            if use_parallel_collect:
                r_list, s_list = collect_steps_parallel(
                    model, handles, replay_buffers, context_buffers, sampled_tasks,
                    args, args.num_steps_prior, obs_rms, use_posterior=False, add_to_context=True,
                )
                global_steps += args.num_steps_prior * len(sampled_tasks); data_returns.extend(r_list); data_success.extend(s_list)
                if args.num_steps_posterior > 0:
                    r_list, s_list = collect_steps_parallel(
                        model, handles, replay_buffers, context_buffers, sampled_tasks,
                        args, args.num_steps_posterior, obs_rms, use_posterior=True, add_to_context=True,
                    )
                    global_steps += args.num_steps_posterior * len(sampled_tasks); data_returns.extend(r_list); data_success.extend(s_list)
                if args.num_extra_rl_steps_posterior > 0:
                    r_list, s_list = collect_steps_parallel(
                        model, handles, replay_buffers, context_buffers, sampled_tasks,
                        args, args.num_extra_rl_steps_posterior, obs_rms, use_posterior=True, add_to_context=False,
                    )
                    global_steps += args.num_extra_rl_steps_posterior * len(sampled_tasks); data_returns.extend(r_list); data_success.extend(s_list)
            else:
                for idx in sampled_tasks:
                    idx = int(idx)
                    r, s = collect_steps(model, handles[idx], replay_buffers[idx], context_buffers[idx], args, args.num_steps_prior, obs_rms, use_posterior=False, add_to_context=True)
                    global_steps += args.num_steps_prior; data_returns.append(r); data_success.append(s)
                    if args.num_steps_posterior > 0:
                        r, s = collect_steps(model, handles[idx], replay_buffers[idx], context_buffers[idx], args, args.num_steps_posterior, obs_rms, use_posterior=True, add_to_context=True)
                        global_steps += args.num_steps_posterior; data_returns.append(r); data_success.append(s)
                    if args.num_extra_rl_steps_posterior > 0:
                        r, s = collect_steps(model, handles[idx], replay_buffers[idx], context_buffers[idx], args, args.num_extra_rl_steps_posterior, obs_rms, use_posterior=True, add_to_context=False)
                        global_steps += args.num_extra_rl_steps_posterior; data_returns.append(r); data_success.append(s)
            losses = []
            trainable = [i for i, b in enumerate(replay_buffers) if b.can_sample(args.batch_size) and context_buffers[i].can_sample(args.embedding_batch_size)]
            for _ in range(args.num_steps_per_epoch):
                inds = rng.choice(trainable, size=args.meta_batch_size, replace=len(trainable) < args.meta_batch_size)
                losses.append(model.optimize(replay_buffers, context_buffers, inds, args))
            mean_loss = {k: float(np.mean([x[k] for x in losses])) for k in losses[0].keys()} if losses else dict(qf_loss=np.nan, vf_loss=np.nan, policy_loss=np.nan, kl=np.nan)
            eval_summaries = {k: np.nan for k in eval_keys}
            if args.eval_interval and (epoch + 1) % args.eval_interval == 0:
                summaries, eval_rows = evaluate_pearl(model, meta, args, obs_rms=obs_rms)
                eval_summaries.update(summaries)
                append_eval_rows(eval_task_path, epoch + 1, global_steps, eval_rows)
            row = [epoch + 1, global_steps, float(np.mean(data_returns)) if data_returns else np.nan, float(np.mean(data_success)) if data_success else np.nan, mean_loss["qf_loss"], mean_loss["vf_loss"], mean_loss["policy_loss"], mean_loss["kl"], *[eval_summaries.get(k, np.nan) for k in eval_keys]]
            with open(metrics_path, "a", newline="") as f:
                csv.writer(f).writerow(row)
            print(f"[pearl] epoch {epoch+1}/{args.num_epochs} steps={global_steps} ret={row[2]:.2f} succ={100*row[3]:.1f}% q={row[4]:.3f} v={row[5]:.3f} pi={row[6]:.3f} kl={row[7]:.3f} time={time.time()-t0:.1f}s")
        torch.save({"model": model.state_dict(), "args": vars(args)}, os.path.join(out_dir, "native_pearl.pth"))
    finally:
        for h in handles:
            h.env.close()


if __name__ == "__main__":
    parser = add_pearl_args()
    train_pearl(parser.parse_args())
