
"""Native AMAGO-style off-policy sequence meta-RL for Meta-World.

AMAGO is not part of reference implementation. This module implements the core method family used
by AMAGO: treat adaptation as in-context memory, store long trajectories in an
off-policy replay buffer, and train a causal sequence model end-to-end with
actor-critic temporal-difference losses.

This is intentionally separate from reference_meta_ppo_common.py because there is no
reference implementation implementation to port.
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
import time
from dataclasses import dataclass
from datetime import datetime
from typing import List, Tuple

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

LOG_SIG_MIN = -20.0
LOG_SIG_MAX = 2.0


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



class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 65536):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        if d_model > 1:
            pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe[None])

    def forward(self, x):
        return x + self.pe[:, : x.shape[1]]


class AMAGOSequenceActorCritic(nn.Module):
    def __init__(self, token_dim, action_dim, d_model=128, nhead=4, num_layers=4, dim_feedforward=512, dropout=0.0):
        super().__init__()
        self.token_dim = token_dim
        self.action_dim = action_dim
        self.embed = nn.Linear(token_dim, d_model)
        self.pos = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True, activation="gelu")
        self.trunk = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.actor_body = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, d_model), nn.ReLU())
        self.actor_mean = nn.Linear(d_model, action_dim)
        self.actor_log_std = nn.Linear(d_model, action_dim)
        self.q1 = nn.Sequential(nn.Linear(d_model + action_dim, d_model), nn.ReLU(), nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))
        self.q2 = nn.Sequential(nn.Linear(d_model + action_dim, d_model), nn.ReLU(), nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))

    def encode(self, tokens):
        L = tokens.shape[1]
        mask = torch.triu(torch.ones(L, L, device=tokens.device, dtype=torch.bool), diagonal=1)
        x = self.pos(self.embed(tokens))
        return self.trunk(x, mask=mask)

    def policy(self, h, deterministic=False):
        x = self.actor_body(h)
        mean = self.actor_mean(x)
        log_std = torch.clamp(self.actor_log_std(x), LOG_SIG_MIN, LOG_SIG_MAX)
        std = log_std.exp()
        dist = torch.distributions.Normal(mean, std)
        pre = mean if deterministic else dist.rsample()
        action = torch.tanh(pre)
        logp = dist.log_prob(pre).sum(dim=-1, keepdim=True)
        logp -= torch.log(1.0 - action.pow(2) + 1e-6).sum(dim=-1, keepdim=True)
        return action, logp, mean, log_std

    def q_values(self, h, action):
        x = torch.cat([h, action], dim=-1)
        return self.q1(x), self.q2(x)


class SequenceReplay:
    def __init__(self, capacity=10000):
        self.capacity = int(capacity)
        self.storage: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self.ptr = 0

    def add(self, tokens, actions, rewards, dones):
        item = (tokens.astype(np.float32), actions.astype(np.float32), rewards.astype(np.float32), dones.astype(np.float32))
        if len(self.storage) < self.capacity:
            self.storage.append(item)
        else:
            self.storage[self.ptr] = item
            self.ptr = (self.ptr + 1) % self.capacity

    def __len__(self):
        return len(self.storage)

    def can_sample(self, batch_size, chunk_len):
        if len(self.storage) < batch_size:
            return False
        return any(x[0].shape[0] >= chunk_len + 1 for x in self.storage)

    def sample(self, batch_size, chunk_len):
        tokens, actions, rewards, dones = [], [], [], []
        valid = [x for x in self.storage if x[0].shape[0] >= chunk_len + 1]
        for _ in range(batch_size):
            traj = valid[np.random.randint(len(valid))]
            toks, acts, rews, dns = traj
            start = np.random.randint(0, toks.shape[0] - chunk_len)
            tokens.append(toks[start:start + chunk_len + 1])
            actions.append(acts[start:start + chunk_len])
            rewards.append(rews[start:start + chunk_len])
            dones.append(dns[start:start + chunk_len])
        return (
            torch.as_tensor(np.stack(tokens), dtype=torch.float32, device=DEVICE),
            torch.as_tensor(np.stack(actions), dtype=torch.float32, device=DEVICE),
            torch.as_tensor(np.stack(rewards), dtype=torch.float32, device=DEVICE),
            torch.as_tensor(np.stack(dones), dtype=torch.float32, device=DEVICE),
        )


def make_envs(meta, args):
    return make_task_vector_env(
        meta.train_classes,
        meta.train_tasks,
        num_envs=args.num_envs,
        base_seed=args.seed,
        mask_goal=should_mask_goal(args.task_set),
        args=args,
        eval_env=False,
        max_episode_steps=args.rollout_steps,
    )


def make_token(obs, prev_action, prev_reward, prev_done):
    return np.concatenate([obs.astype(np.float32), prev_action.astype(np.float32), prev_reward.astype(np.float32), prev_done.astype(np.float32)], axis=-1)


@torch.no_grad()
def collect_trials(envs, model, replay: SequenceReplay, obs_rms, args, class_names, rng):
    if args.random_task_sample:
        assigned = sample_vector_env_tasks(envs, None)
    else:
        assigned = make_balanced_class_assignment(class_names, args.num_envs, rng)
        assigned = sample_vector_env_tasks(envs, assigned)
    raw_obs, _ = envs.reset()
    if obs_rms is not None:
        obs_rms.update(raw_obs)
        obs = obs_rms.normalize(raw_obs)
    else:
        obs = raw_obs.astype(np.float32)
    B = args.num_envs
    action_dim = envs.single_action_space.shape[0]
    prev_action = np.zeros((B, action_dim), dtype=np.float32)
    prev_reward = np.zeros((B, 1), dtype=np.float32)
    prev_done = np.zeros((B, 1), dtype=np.float32)
    tokens_per_env = [[] for _ in range(B)]
    acts_per_env = [[] for _ in range(B)]
    rews_per_env = [[] for _ in range(B)]
    dones_per_env = [[] for _ in range(B)]
    returns = np.zeros((B, args.episodes_per_trial), dtype=np.float32)
    successes = np.zeros((B, args.episodes_per_trial), dtype=bool)
    history = []
    collected_steps = 0
    for ep in range(args.episodes_per_trial):
        ep_ret = np.zeros(B, dtype=np.float32)
        ep_succ = np.zeros(B, dtype=bool)
        active = np.ones(B, dtype=bool)
        for t in range(args.rollout_steps):
            active_before = active.copy()
            if not active_before.any():
                break
            token = make_token(obs, prev_action, prev_reward, prev_done)
            history.append(token.copy())
            hist = torch.as_tensor(np.stack(history, axis=1), dtype=torch.float32, device=DEVICE)
            h = model.encode(hist)[:, -1]
            action_t, _, _, _ = model.policy(h, deterministic=False)
            action = action_t.cpu().numpy().astype(np.float32)
            next_raw, reward, terminated, truncated, info = envs.step(action)
            done_bool = get_episode_done_array(info, terminated, truncated, B)
            done = done_bool.astype(np.float32)
            success = get_success_array(info, B)
            reward = np.asarray(reward, dtype=np.float32)
            storage_reward = np.where(active_before, reward, 0.0).astype(np.float32)
            storage_done = np.where(active_before, done_bool, True).astype(np.float32)
            if obs_rms is not None:
                if active_before.any():
                    obs_rms.update(next_raw[active_before])
                next_obs = obs_rms.normalize(next_raw)
            else:
                next_obs = next_raw.astype(np.float32)
            for i in range(B):
                if active_before[i]:
                    tokens_per_env[i].append(token[i])
                    acts_per_env[i].append(action[i])
                    rews_per_env[i].append(float(storage_reward[i]))
                    dones_per_env[i].append(float(storage_done[i]))
            collected_steps += int(active_before.sum())
            ep_ret += storage_reward
            ep_succ = np.logical_or(ep_succ, success & active_before)
            prev_action = action
            prev_reward = storage_reward[:, None].astype(np.float32)
            prev_done = storage_done[:, None].astype(np.float32)
            obs = next_obs
            active = np.logical_and(active, np.logical_not(done_bool))
            if not active.any():
                break
        returns[:, ep] = ep_ret
        successes[:, ep] = ep_succ
        if ep < args.episodes_per_trial - 1:
            raw_obs, _ = envs.reset()
            if obs_rms is not None:
                obs_rms.update(raw_obs)
                obs = obs_rms.normalize(raw_obs)
            else:
                obs = raw_obs.astype(np.float32)
            prev_action[:] = 0.0; prev_reward[:] = 0.0; prev_done[:] = 0.0
    # Add final bootstrap token.
    final_token = make_token(obs, prev_action, prev_reward, prev_done)
    for i in range(B):
        tokens = np.asarray(tokens_per_env[i] + [final_token[i]], dtype=np.float32)
        replay.add(tokens, np.asarray(acts_per_env[i], dtype=np.float32), np.asarray(rews_per_env[i], dtype=np.float32)[:, None], np.asarray(dones_per_env[i], dtype=np.float32)[:, None])
    return returns, successes, collected_steps


def train_step(model, target, replay, actor_opt, critic_opt, alpha_opt, log_alpha, args):
    tokens, actions, rewards, dones = replay.sample(args.batch_size, args.chunk_len)
    h_all = model.encode(tokens)
    h = h_all[:, :-1, :]
    h_next_online = h_all[:, 1:, :].detach()
    q1, q2 = model.q_values(h, actions)
    with torch.no_grad():
        h_next = target.encode(tokens)[:, 1:, :]
        next_action, next_logp, _, _ = model.policy(h_next_online, deterministic=False)
        tq1, tq2 = target.q_values(h_next, next_action)
        min_tq = torch.min(tq1, tq2) - log_alpha.exp().detach() * next_logp
        target_q = rewards + args.gamma * (1.0 - dones) * min_tq
    critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
    critic_opt.zero_grad(set_to_none=True)
    critic_loss.backward()
    nn.utils.clip_grad_norm_(list(model.embed.parameters()) + list(model.trunk.parameters()) + list(model.q1.parameters()) + list(model.q2.parameters()), args.max_grad_norm)
    critic_opt.step()

    h_pi = model.encode(tokens)[:, :-1, :]
    pi_action, logp, _, _ = model.policy(h_pi, deterministic=False)
    q1_pi, q2_pi = model.q_values(h_pi, pi_action)
    actor_loss = (log_alpha.exp().detach() * logp - torch.min(q1_pi, q2_pi)).mean()
    actor_opt.zero_grad(set_to_none=True)
    actor_loss.backward()
    nn.utils.clip_grad_norm_(list(model.embed.parameters()) + list(model.trunk.parameters()) + list(model.actor_body.parameters()) + list(model.actor_mean.parameters()) + list(model.actor_log_std.parameters()), args.max_grad_norm)
    actor_opt.step()

    alpha_loss = -(log_alpha * (logp.detach() + args.target_entropy)).mean()
    alpha_opt.zero_grad(set_to_none=True)
    alpha_loss.backward()
    alpha_opt.step()

    with torch.no_grad():
        for tp, p in zip(target.parameters(), model.parameters()):
            tp.data.mul_(1.0 - args.tau).add_(p.data, alpha=args.tau)
    return float(critic_loss.detach().cpu()), float(actor_loss.detach().cpu()), float(log_alpha.exp().detach().cpu())


def add_amago_args(parser=None):
    parser = argparse.ArgumentParser() if parser is None else parser
    parser.add_argument("--task_set", choices=["ML1", "ML10", "ML45", "POINTMAZE", "POINTMAZE_POS", "POINTMAZE_WALLS"], default="ML10")
    parser.add_argument("--env_name", default="push-v3")
    parser.add_argument("--num_updates", type=int, default=1000)
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--num_env_workers", type=int, default=0, help="Use N subprocess workers for training env stepping; 0/1 keeps SyncVectorEnv, -1 auto.")
    parser.add_argument("--eval_num_env_workers", type=int, default=0, help="Use N subprocess workers for evaluation env stepping; 0/1 keeps SyncVectorEnv, -1 auto.")
    parser.add_argument("--env_start_method", type=str, default="fork", choices=["fork", "spawn", "forkserver"], help="Multiprocessing start method for subprocess vector envs.")
    parser.add_argument("--episodes_per_trial", type=int, default=5)
    parser.add_argument("--rollout_steps", type=int, default=500)
    parser.add_argument("--gradient_steps", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--chunk_len", type=int, default=256)
    parser.add_argument("--replay_size", type=int, default=10000)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--dim_feedforward", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--actor_lr", type=float, default=3e-4)
    parser.add_argument("--critic_lr", type=float, default=3e-4)
    parser.add_argument("--alpha_lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--target_entropy", type=float, default=None)
    parser.add_argument("--max_grad_norm", type=float, default=40.0)
    parser.add_argument("--normalize_obs", action="store_true", default=True)
    parser.add_argument("--no_normalize_obs", action="store_false", dest="normalize_obs")
    parser.add_argument("--random_task_sample", action="store_true")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--run_root", default="amago_outputs")
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--eval_interval", type=int, default=10, help="Run held-out AMAGO meta-testing every N updates. Use 0 to disable.")
    parser.add_argument("--eval_num_tasks", type=int, default=25)
    parser.add_argument("--eval_num_trials", type=int, default=1)
    parser.add_argument("--eval_trial_length", type=int, default=5, help="Episodes in each held-out AMAGO in-context adaptation trial.")
    parser.add_argument("--eval_report_lengths", type=parse_int_list, default=(1, 5))
    parser.add_argument("--eval_stochastic", action="store_true", help="Sample AMAGO actions during meta-testing instead of using policy mean.")
    add_pointmaze_args(parser)
    return parser


def make_run_dir(args):
    os.makedirs(args.run_root, exist_ok=True)
    base = args.run_name or f"native_amago_{args.task_set}_{args.env_name}_seed{args.seed}"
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


@torch.no_grad()
def evaluate_amago(model, meta, args, obs_rms=None):
    """Held-out AMAGO-style meta-testing.

    AMAGO adapts in-context: the causal sequence model sees the full history of
    observations, previous actions, rewards, and done flags from earlier episodes
    in the same held-out trial. No gradient or posterior update is performed at
    meta-test time.
    """
    finalize_eval_args(args, train_trial_attr="episodes_per_trial")
    classes = meta.test_classes
    tasks = meta.test_tasks
    n = int(args.eval_num_tasks)
    E = int(args.eval_trial_length)
    eval_class_names = list(classes.keys())
    if (not is_pointmaze_task_set(args.task_set)) and n < len(eval_class_names):
        print(
            f"[amago] warning: eval_num_tasks={n} is smaller than number of test classes={len(eval_class_names)}; "
            "some test classes will not appear in each eval round."
        )
    envs = make_task_vector_env(
        classes,
        tasks,
        num_envs=n,
        base_seed=args.seed + 40000,
        mask_goal=should_mask_goal(args.task_set),
        args=args,
        eval_env=True,
        max_episode_steps=args.rollout_steps,
    )
    action_dim = envs.single_action_space.shape[0]
    returns = np.zeros((args.eval_num_trials, n, E), dtype=np.float32)
    successes = np.zeros((args.eval_num_trials, n, E), dtype=bool)
    assigned_by_round = []
    rng = np.random.default_rng(args.seed + 424242)
    was_training = model.training
    model.eval()
    try:
        for round_idx in range(args.eval_num_trials):
            assigned = make_eval_assignment(eval_class_names, n, rng)
            assigned_by_round.append(assigned)
            assigned = sample_vector_env_tasks(envs, assigned)
            raw_obs, _ = envs.reset()
            obs = obs_rms.normalize(raw_obs) if obs_rms is not None else raw_obs.astype(np.float32)
            prev_action = np.zeros((n, action_dim), dtype=np.float32)
            prev_reward = np.zeros((n, 1), dtype=np.float32)
            prev_done = np.zeros((n, 1), dtype=np.float32)
            history = []
            for ep in range(E):
                ep_ret = np.zeros(n, dtype=np.float32)
                ep_succ = np.zeros(n, dtype=bool)
                for _ in range(args.rollout_steps):
                    token = make_token(obs, prev_action, prev_reward, prev_done)
                    history.append(token.copy())
                    hist = torch.as_tensor(np.stack(history, axis=1), dtype=torch.float32, device=DEVICE)
                    h = model.encode(hist)[:, -1]
                    action_t, _, _, _ = model.policy(h, deterministic=not args.eval_stochastic)
                    action = action_t.cpu().numpy().astype(np.float32)
                    next_raw, reward, terminated, truncated, info = envs.step(action)
                    done = get_episode_done_array(info, terminated, truncated, n).astype(np.float32)
                    success = get_success_array(info, n)
                    next_obs = obs_rms.normalize(next_raw) if obs_rms is not None else next_raw.astype(np.float32)
                    ep_ret += reward
                    ep_succ = np.logical_or(ep_succ, success)
                    prev_action = action
                    prev_reward = reward[:, None].astype(np.float32)
                    prev_done = done[:, None].astype(np.float32)
                    obs = next_obs
                    if done.all():
                        break
                returns[round_idx, :, ep] = ep_ret
                successes[round_idx, :, ep] = ep_succ
                if ep < E - 1:
                    raw_obs, _ = envs.reset()
                    obs = obs_rms.normalize(raw_obs) if obs_rms is not None else raw_obs.astype(np.float32)
                    prev_action[:] = 0.0
                    prev_reward[:] = 0.0
                    prev_done[:] = 0.0
        return summarize_adaptation_curve(returns, successes, assigned_by_round, args.eval_report_lengths, method_name="amago")
    finally:
        model.train(was_training)
        envs.close()


def train_amago(args):
    finalize_eval_args(args, train_trial_attr="episodes_per_trial")
    set_seed(args.seed)
    meta = build_pointmaze_suite(args) if is_pointmaze_task_set(args.task_set) else build_metaworld(args.task_set, args.env_name)
    envs = make_envs(meta, args)
    obs_dim = envs.single_observation_space.shape[0]
    action_dim = envs.single_action_space.shape[0]
    token_dim = obs_dim + action_dim + 2
    if args.target_entropy is None:
        args.target_entropy = -float(action_dim)
    model = AMAGOSequenceActorCritic(token_dim, action_dim, args.d_model, args.nhead, args.num_layers, args.dim_feedforward, args.dropout).to(DEVICE)
    target = AMAGOSequenceActorCritic(token_dim, action_dim, args.d_model, args.nhead, args.num_layers, args.dim_feedforward, args.dropout).to(DEVICE)
    target.load_state_dict(model.state_dict())
    # The trunk is shared by actor and critic; the critic step and actor step both update it,
    # which matches the end-to-end sequence learning objective.
    actor_params = list(model.embed.parameters()) + list(model.pos.parameters()) + list(model.trunk.parameters()) + list(model.actor_body.parameters()) + list(model.actor_mean.parameters()) + list(model.actor_log_std.parameters())
    critic_params = list(model.embed.parameters()) + list(model.trunk.parameters()) + list(model.q1.parameters()) + list(model.q2.parameters())
    actor_opt = optim.Adam(actor_params, lr=args.actor_lr)
    critic_opt = optim.Adam(critic_params, lr=args.critic_lr)
    log_alpha = torch.tensor(0.0, device=DEVICE, requires_grad=True)
    alpha_opt = optim.Adam([log_alpha], lr=args.alpha_lr)
    replay = SequenceReplay(args.replay_size)
    obs_rms = RunningMeanStd(shape=(obs_dim,)) if args.normalize_obs else None
    class_names = list(meta.train_classes.keys())
    rng = np.random.default_rng(args.seed + 999)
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
        csv.writer(f).writerow(["update", "timesteps", "replay", "trial_return", "final_success", "critic_loss", "actor_loss", "alpha", *eval_keys])
    global_steps = 0
    try:
        for update in range(args.num_updates):
            t0 = time.time()
            returns, successes, collected_steps = collect_trials(envs, model, replay, obs_rms, args, class_names, rng)
            global_steps += int(collected_steps)
            closses, alosses, alphas = [], [], []
            if replay.can_sample(args.batch_size, args.chunk_len):
                for _ in range(args.gradient_steps):
                    c, a, alpha = train_step(model, target, replay, actor_opt, critic_opt, alpha_opt, log_alpha, args)
                    closses.append(c); alosses.append(a); alphas.append(alpha)
            eval_summaries = {k: np.nan for k in eval_keys}
            if args.eval_interval and (update + 1) % args.eval_interval == 0:
                summaries, eval_rows = evaluate_amago(model, meta, args, obs_rms=obs_rms)
                eval_summaries.update(summaries)
                append_eval_rows(eval_task_path, update + 1, global_steps, eval_rows)
            row = [update + 1, global_steps, len(replay), float(returns.sum(axis=1).mean()), float(successes[:, -1].mean()), float(np.mean(closses)) if closses else np.nan, float(np.mean(alosses)) if alosses else np.nan, float(np.mean(alphas)) if alphas else np.nan, *[eval_summaries.get(k, np.nan) for k in eval_keys]]
            with open(metrics_path, "a", newline="") as f:
                csv.writer(f).writerow(row)
            print(f"[amago] update {update+1}/{args.num_updates} steps={global_steps} replay={len(replay)} ret={row[3]:.2f} final_succ={100*row[4]:.1f}% critic={row[5]:.3f} actor={row[6]:.3f} time={time.time()-t0:.1f}s")
        torch.save({"model": model.state_dict(), "target": target.state_dict(), "args": vars(args)}, os.path.join(out_dir, "native_amago.pth"))
    finally:
        envs.close()


if __name__ == "__main__":
    parser = add_amago_args()
    train_amago(parser.parse_args())
