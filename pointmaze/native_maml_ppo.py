
"""reference implementation-style native PyTorch MAML-PPO for Meta-World.

This is a direct, dependency-light port of the important reference implementation MAMLPPO mechanics:

* Gaussian MLP policy with global log std.
* Inner adaptation is differentiable SGD on a PPO clipped objective.
* Outer/meta update is PPO on post-adaptation trajectories, backpropagated
  through the inner SGD step(s) unless --first_order is set.
* A Gaussian value function is trained as a baseline with reference implementation's NLL loss.

It does not import reference implementation. The sampler uses this repository's MetaWorldTaskSamplerEnv
wrapper, because the original reference implementation RaySampler/Trainer stack is too old for current
Gymnasium/Meta-World installs.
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
import copy
import csv
import json
import math
import os
import random
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Tuple

import gymnasium as gym
import metaworld
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
try:
    from torch.func import functional_call
except Exception:  # pragma: no cover
    from torch.nn.utils.stateless import functional_call

from reference_meta_ppo_common import (
    DEVICE,
    build_metaworld,
    make_balanced_class_assignment,
    set_seed,
    should_mask_goal,
    center_advantages_reference,
    gaussian_log_prob,
)
from utils import make_task_vector_env, sample_vector_env_tasks, reset_vector_env_indices, make_single_task_sampler_env, MetaWorldTaskSamplerEnv, RunningMeanStd, get_success_array, PointMazeTaskSamplerEnv, build_pointmaze_suite, is_pointmaze_task_set, get_episode_done_array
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



def _tree_clone(params: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: v for k, v in params.items()}


class FunctionalGaussianMLPPolicy(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_sizes=(64, 64), init_std=1.0, min_std=1e-6, max_std=None):
        super().__init__()
        layers = []
        last = obs_dim
        for h in hidden_sizes:
            lin = nn.Linear(last, h)
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)
            layers += [lin, nn.Tanh()]
            last = h
        self.net = nn.Sequential(*layers)
        self.mean = nn.Linear(last, action_dim)
        nn.init.xavier_uniform_(self.mean.weight)
        nn.init.zeros_(self.mean.bias)
        self.log_std = nn.Parameter(torch.full((action_dim,), math.log(float(init_std))))
        self.min_std = min_std
        self.max_std = max_std

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.net(obs)
        mean = self.mean(x)
        log_std = self.log_std
        if self.min_std is not None:
            log_std = torch.clamp(log_std, min=math.log(float(self.min_std)))
        if self.max_std is not None:
            log_std = torch.clamp(log_std, max=math.log(float(self.max_std)))
        return mean, log_std.expand_as(mean)

    def forward_with_params(self, obs: torch.Tensor, params: Optional[Dict[str, torch.Tensor]] = None):
        if params is None:
            return self.forward(obs)
        # functional_call uses module buffers automatically when a separate buffer mapping
        # is not provided on recent PyTorch versions.
        mean, log_std = functional_call(self, params, (obs,))
        return mean, log_std


class GaussianValueBaseline(nn.Module):
    """reference implementation GaussianMLPValueFunction-style baseline."""

    def __init__(self, obs_dim: int, hidden_sizes=(32, 32), init_std=1.0, min_std=1e-6):
        super().__init__()
        layers = []
        last = obs_dim
        for h in hidden_sizes:
            lin = nn.Linear(last, h)
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)
            layers += [lin, nn.Tanh()]
            last = h
        self.net = nn.Sequential(*layers)
        self.mean = nn.Linear(last, 1)
        nn.init.xavier_uniform_(self.mean.weight)
        nn.init.zeros_(self.mean.bias)
        self.log_std = nn.Parameter(torch.tensor(math.log(float(init_std))))
        self.min_std = min_std

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mean(self.net(obs)).squeeze(-1)

    def nll_loss(self, obs: torch.Tensor, returns: torch.Tensor) -> torch.Tensor:
        mean = self.forward(obs)
        log_std = torch.clamp(self.log_std, min=math.log(float(self.min_std)))
        dist = torch.distributions.Normal(mean, log_std.exp())
        return -dist.log_prob(returns).mean()


@dataclass
class EpisodeData:
    obs: torch.Tensor
    actions: torch.Tensor
    old_logp: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    values: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    env_name: str
    ep_return: float
    success: float


def make_env(meta, task_set: str, env_name: str, seed: int, args=None):
    classes = meta.train_classes if hasattr(meta, "train_classes") else meta.classes
    tasks = meta.train_tasks if hasattr(meta, "train_tasks") else meta.tasks
    return make_single_task_sampler_env(
        classes,
        tasks,
        seed=seed,
        mask_goal=should_mask_goal(task_set),
        args=args,
        max_episode_steps=getattr(args, "rollout_steps", 500),
    )


def compute_gae(rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor, gamma: float, gae_lambda: float):
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    lastgaelam = torch.zeros((), device=rewards.device)
    next_value = torch.zeros((), device=rewards.device)
    for t in reversed(range(T)):
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * nonterminal - values[t]
        lastgaelam = delta + gamma * gae_lambda * nonterminal * lastgaelam
        adv[t] = lastgaelam
        next_value = values[t]
    returns = adv + values
    return adv, returns


@torch.no_grad()
def collect_episode(env, policy: FunctionalGaussianMLPPolicy, value_fn: GaussianValueBaseline, params, args, obs_rms=None, deterministic=False, update_obs_rms=True) -> EpisodeData:
    raw_obs, _ = env.reset()
    if obs_rms is not None:
        if update_obs_rms:
            obs_rms.update(raw_obs[None, :])
        obs_np = obs_rms.normalize(raw_obs)
    else:
        obs_np = raw_obs.astype(np.float32)
    obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf = [], [], [], [], [], []
    total_reward = 0.0
    any_success = False
    for _ in range(args.rollout_steps):
        obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        mean, log_std = policy.forward_with_params(obs_t, params)
        value = value_fn(obs_t).squeeze(0)
        dist = torch.distributions.Normal(mean, log_std.exp())
        action = mean if deterministic else dist.sample()
        logp = dist.log_prob(action).sum(dim=-1)
        action_np = action.squeeze(0).cpu().numpy().astype(np.float32)
        next_obs, reward, terminated, truncated, info = env.step(action_np)
        done = bool(terminated or truncated or info.get("episode_done", False))
        success = bool(info.get("success", False))
        any_success = any_success or success
        obs_buf.append(obs_t.squeeze(0))
        act_buf.append(action.squeeze(0))
        logp_buf.append(logp.squeeze(0))
        rew_buf.append(torch.tensor(float(reward), device=DEVICE))
        done_buf.append(torch.tensor(float(done), device=DEVICE))
        val_buf.append(value)
        total_reward += float(reward)
        if obs_rms is not None:
            if update_obs_rms:
                obs_rms.update(next_obs[None, :])
            obs_np = obs_rms.normalize(next_obs)
        else:
            obs_np = next_obs.astype(np.float32)
        if done:
            break
    obs = torch.stack(obs_buf)
    actions = torch.stack(act_buf)
    old_logp = torch.stack(logp_buf).detach()
    rewards = torch.stack(rew_buf)
    dones = torch.stack(done_buf)
    values = torch.stack(val_buf).detach()
    adv, returns = compute_gae(rewards, values, dones, args.discount, args.gae_lambda)
    return EpisodeData(obs, actions, old_logp, rewards, dones, values, adv.detach(), returns.detach(), env.env_name, total_reward, float(any_success))


def concat_episodes(eps: List[EpisodeData]):
    return dict(
        obs=torch.cat([e.obs for e in eps], dim=0),
        actions=torch.cat([e.actions for e in eps], dim=0),
        old_logp=torch.cat([e.old_logp for e in eps], dim=0),
        advantages=torch.cat([e.advantages for e in eps], dim=0),
        returns=torch.cat([e.returns for e in eps], dim=0),
    )


def ppo_policy_loss(policy, params, data, clip_range, center_adv=True, positive_adv=False, entropy_coeff=0.0):
    obs = data["obs"]
    actions = data["actions"]
    old_logp = data["old_logp"]
    adv = center_advantages_reference(data["advantages"], center_adv=center_adv, positive_adv=positive_adv)
    mean, log_std = policy.forward_with_params(obs, params)
    new_logp = gaussian_log_prob(mean, log_std, actions)
    ratio = torch.exp(new_logp - old_logp)
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range) * adv
    loss = -torch.min(surr1, surr2).mean()
    if entropy_coeff:
        ent = torch.distributions.Normal(mean, log_std.exp()).entropy().sum(-1).mean()
        loss = loss - entropy_coeff * ent
    return loss


def adapt_params(policy, params, inner_data, args):
    loss = ppo_policy_loss(
        policy,
        params,
        inner_data,
        args.lr_clip_range,
        center_adv=args.center_adv,
        positive_adv=args.positive_adv,
        entropy_coeff=args.policy_ent_coeff,
    )
    grads = torch.autograd.grad(loss, list(params.values()), create_graph=not args.first_order, allow_unused=False)
    if args.first_order:
        grads = [g.detach() for g in grads]
    return {k: p - args.inner_lr * g for (k, p), g in zip(params.items(), grads)}


def adapt_params_for_metatest(policy, params, inner_data, args):
    """MAML meta-test adaptation: gradient step on held-out task data.

    This is intentionally not under torch.no_grad(): MAML's adaptation at
    meta-test time is a real policy-gradient update of the policy parameters for
    that held-out task. No meta-gradient is retained.
    """
    loss = ppo_policy_loss(
        policy,
        params,
        inner_data,
        args.lr_clip_range,
        center_adv=args.center_adv,
        positive_adv=args.positive_adv,
        entropy_coeff=args.policy_ent_coeff,
    )
    grads = torch.autograd.grad(loss, list(params.values()), create_graph=False, allow_unused=False)
    return {k: (p - args.inner_lr * g).detach().requires_grad_(True) for (k, p), g in zip(params.items(), grads)}


def discounted_returns(rewards: torch.Tensor, gamma: float) -> torch.Tensor:
    out = torch.zeros_like(rewards)
    running = torch.zeros((), dtype=rewards.dtype, device=rewards.device)
    for t in reversed(range(rewards.shape[0])):
        running = rewards[t] + gamma * running
        out[t] = running
    return out


def process_episodes_like_garage(
    episodes: List[EpisodeData],
    value_fn: GaussianValueBaseline,
    opt,
    initial_vf_state: Dict[str, torch.Tensor],
    args,
) -> float:
    """Fit the MAML baseline and recompute advantages like Garage MAML.

    Garage MAML calls _process_samples() for every task/phase batch. That
    method resets the GaussianMLPValueFunction to its initial state, fits it on
    the current batch's discounted returns, and only then computes GAE
    advantages from the fitted baseline. The previous native implementation
    used the stale global value function during rollout collection and trained a
    persistent baseline afterward, which changes both inner and outer policy
    gradients.
    """
    if not episodes:
        return 0.0
    if getattr(args, "reset_vf_each_batch", True):
        value_fn.load_state_dict(initial_vf_state)
    obs = torch.cat([e.obs.detach() for e in episodes], dim=0)
    returns_for_vf = torch.cat([discounted_returns(e.rewards.detach(), args.discount) for e in episodes], dim=0)
    losses = []
    for _ in range(max(1, int(args.vf_epochs))):
        loss = value_fn.nll_loss(obs, returns_for_vf)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if getattr(args, "vf_grad_clip", 0.0) and float(args.vf_grad_clip) > 0.0:
            nn.utils.clip_grad_norm_(value_fn.parameters(), float(args.vf_grad_clip))
        opt.step()
        losses.append(float(loss.detach().cpu()))
    with torch.no_grad():
        for e in episodes:
            values = value_fn(e.obs).detach()
            adv, rets = compute_gae(e.rewards.detach(), values, e.dones.detach(), args.discount, args.gae_lambda)
            e.values = values
            e.advantages = adv.detach()
            e.returns = rets.detach()
    return float(np.mean(losses)) if losses else 0.0


def add_maml_args(parser=None):
    parser = argparse.ArgumentParser() if parser is None else parser
    parser.add_argument("--task_set", choices=["ML1", "ML10", "ML45", "POINTMAZE", "POINTMAZE_POS", "POINTMAZE_WALLS"], default="ML1")
    parser.add_argument("--env_name", default="push-v3")
    parser.add_argument("--num_updates", type=int, default=1000)
    parser.add_argument("--meta_batch_size", type=int, default=20)
    parser.add_argument("--num_env_workers", type=int, default=0, help="Reserved for future MAML task-parallel rollout collection; current MAML collection remains task-wise.")
    parser.add_argument("--eval_num_env_workers", type=int, default=0, help="Reserved for future MAML vectorized evaluation; current MAML eval remains task-wise.")
    parser.add_argument("--env_start_method", type=str, default="fork", choices=["fork", "spawn", "forkserver"], help="Multiprocessing start method for future subprocess envs.")
    parser.add_argument("--inner_episodes", type=int, default=10)
    parser.add_argument("--outer_episodes", type=int, default=10)
    parser.add_argument("--num_grad_updates", type=int, default=1)
    parser.add_argument("--rollout_steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--run_root", default="maml_ppo_outputs")
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--policy_lr", type=float, default=1e-3, help="Outer/meta Adam learning rate; reference implementation MAMLPPO default is 1e-3.")
    parser.add_argument("--vf_lr", type=float, default=1e-3)
    parser.add_argument("--inner_lr", type=float, default=0.05)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--gae_lambda", type=float, default=1.0)
    parser.add_argument("--lr_clip_range", type=float, default=0.5)
    parser.add_argument("--center_adv", action="store_true", default=True)
    parser.add_argument("--no_center_adv", action="store_false", dest="center_adv")
    parser.add_argument("--positive_adv", action="store_true")
    parser.add_argument("--policy_ent_coeff", type=float, default=0.0)
    parser.add_argument("--meta_grad_clip", type=float, default=0.0, help="Optional outer/meta-policy gradient clipping. Garage MAML-PPO does not clip this by default.")
    parser.add_argument("--first_order", action="store_true", help="Use FOMAML. Off by default to match reference implementation's differentiable SGD path.")
    parser.add_argument("--hidden_sizes", default="64,64")
    parser.add_argument("--vf_hidden_sizes", default="32,32")
    parser.add_argument("--init_std", type=float, default=1.0)
    parser.add_argument("--min_std", type=float, default=1e-6)
    parser.add_argument("--max_std", type=float, default=None)
    parser.add_argument("--normalize_obs", action="store_true")
    parser.add_argument("--vf_epochs", type=int, default=1)
    parser.add_argument("--vf_batch_size", type=int, default=256)
    parser.add_argument("--reset_vf_each_batch", action="store_true", default=True, help="Reset and refit the value baseline for each MAML sample batch, matching Garage MAML.")
    parser.add_argument("--no_reset_vf_each_batch", action="store_false", dest="reset_vf_each_batch")
    parser.add_argument("--vf_grad_clip", type=float, default=0.0, help="Garage MAML value step effectively has no active grad clip in the uploaded fork; set >0 for stabilized variants.")
    parser.add_argument("--eval_interval", type=int, default=10, help="Run held-out MAML meta-testing every N updates. Use 0 to disable.")
    parser.add_argument("--eval_num_tasks", type=int, default=25)
    parser.add_argument("--eval_num_trials", type=int, default=1)
    parser.add_argument("--eval_trial_length", type=int, default=25, help="Held-out episodes; after each episode the policy adapts for the next one.")
    parser.add_argument("--eval_report_lengths", type=parse_int_list, default=(5, 25))
    parser.add_argument("--eval_stochastic", action="store_true", help="Sample actions during MAML meta-testing instead of using policy mean.")
    add_pointmaze_args(parser)
    return parser


def parse_sizes(s):
    if isinstance(s, (list, tuple)):
        return tuple(int(x) for x in s)
    return tuple(int(x.strip()) for x in str(s).split(",") if x.strip())


def make_run_dir(args):
    os.makedirs(args.run_root, exist_ok=True)
    base = args.run_name or f"native_maml_ppo_{args.task_set}_{args.env_name}_seed{args.seed}"
    i = 0
    while True:
        out = os.path.join(args.run_root, f"{base}_run{i:03d}")
        if not os.path.exists(out):
            os.makedirs(out)
            break
        i += 1
    with open(os.path.join(out, "config.json"), "w") as f:
        cfg = vars(args).copy(); cfg["created_at"] = datetime.now().isoformat(timespec="seconds")
        json.dump(cfg, f, indent=2, sort_keys=True)
    return out


def evaluate_maml_ppo(policy, value_fn, meta, args, obs_rms=None, initial_vf_state=None):
    """Held-out MAML meta-testing as an adaptation curve.

    For each unseen task, episode 1 is collected with the meta-policy. The policy
    is then adapted with one MAML/PPO gradient step on that episode before the
    next episode. This repeats across eval_trial_length episodes, which exposes
    the same kind of per-episode adaptation curve as the TTT evaluator while
    preserving MAML's own gradient-based test-time adaptation.
    """
    finalize_eval_args(args, train_trial_attr="eval_trial_length")
    classes = meta.test_classes
    tasks = meta.test_tasks
    eval_class_names = list(classes.keys())
    n = int(args.eval_num_tasks)
    E = int(args.eval_trial_length)
    if n < len(eval_class_names):
        print(
            f"[maml_ppo] warning: eval_num_tasks={n} is smaller than number of test classes={len(eval_class_names)}; "
            "some test classes will not appear in each eval round."
        )
    returns = np.zeros((args.eval_num_trials, n, E), dtype=np.float32)
    successes = np.zeros((args.eval_num_trials, n, E), dtype=bool)
    assigned_by_round = []
    rng = np.random.default_rng(args.seed + 424242)
    policy_was_training = policy.training
    value_was_training = value_fn.training
    policy.eval(); value_fn.eval()
    eval_value_fn = copy.deepcopy(value_fn).to(DEVICE)
    if initial_vf_state is None:
        initial_vf_state = copy.deepcopy(eval_value_fn.state_dict())
    eval_vf_opt = optim.Adam(eval_value_fn.parameters(), lr=args.vf_lr, eps=1e-5)
    try:
        envs = [MetaWorldTaskSamplerEnv(classes, tasks, seed=args.seed + 20000 + i, mask_goal=should_mask_goal(args.task_set)) for i in range(n)]
        try:
            for round_idx in range(args.eval_num_trials):
                assigned = make_eval_assignment(eval_class_names, n, rng)
                assigned_by_round.append(assigned)
                for env_idx, (env, name) in enumerate(zip(envs, assigned)):
                    env.sample_new_task(env_name=name)
                    params = {k: v.detach().clone().requires_grad_(True) for k, v in policy.named_parameters()}
                    for ep in range(E):
                        ep_data = collect_episode(
                            env,
                            policy,
                            eval_value_fn,
                            params,
                            args,
                            obs_rms=obs_rms,
                            deterministic=not args.eval_stochastic,
                            update_obs_rms=False,
                        )
                        returns[round_idx, env_idx, ep] = ep_data.ep_return
                        successes[round_idx, env_idx, ep] = bool(ep_data.success)
                        process_episodes_like_garage([ep_data], eval_value_fn, eval_vf_opt, initial_vf_state, args)
                        if ep < E - 1:
                            params = adapt_params_for_metatest(policy, params, concat_episodes([ep_data]), args)
            return summarize_adaptation_curve(returns, successes, assigned_by_round, args.eval_report_lengths, method_name="maml_ppo")
        finally:
            for env in envs:
                env.close()
    finally:
        policy.train(policy_was_training)
        value_fn.train(value_was_training)


def train_maml_ppo(args):
    finalize_eval_args(args, train_trial_attr="eval_trial_length")
    expected_steps_per_update = int(args.meta_batch_size) * (int(args.inner_episodes) * int(args.num_grad_updates) + int(args.outer_episodes)) * int(args.rollout_steps)
    print(
        "[maml_ppo] config "
        f"task_set={args.task_set} env_name={args.env_name} "
        f"meta_batch_size={args.meta_batch_size} inner_episodes={args.inner_episodes} "
        f"outer_episodes={args.outer_episodes} num_grad_updates={args.num_grad_updates} "
        f"rollout_steps={args.rollout_steps} expected_max_steps_per_update={expected_steps_per_update} "
        f"inner_lr={args.inner_lr} reset_vf_each_batch={args.reset_vf_each_batch}"
    )
    set_seed(args.seed)
    meta = build_pointmaze_suite(args) if is_pointmaze_task_set(args.task_set) else build_metaworld(args.task_set, args.env_name)
    classes = meta.train_classes
    class_names = list(classes.keys())
    rng = np.random.default_rng(args.seed + 12345)
    probe = make_env(meta, args.task_set, args.env_name, args.seed, args=args)
    obs_dim = probe.observation_space.shape[0]
    action_dim = probe.action_space.shape[0]
    probe.close()
    policy = FunctionalGaussianMLPPolicy(obs_dim, action_dim, parse_sizes(args.hidden_sizes), args.init_std, args.min_std, args.max_std).to(DEVICE)
    value_fn = GaussianValueBaseline(obs_dim, parse_sizes(args.vf_hidden_sizes), args.init_std, args.min_std).to(DEVICE)
    meta_opt = optim.Adam(policy.parameters(), lr=args.policy_lr, eps=1e-5)
    vf_opt = optim.Adam(value_fn.parameters(), lr=args.vf_lr, eps=1e-5)
    initial_vf_state = copy.deepcopy(value_fn.state_dict())
    obs_rms = RunningMeanStd(shape=(obs_dim,)) if args.normalize_obs else None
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
        csv.writer(f).writerow(["update", "timesteps", "meta_loss", "vf_loss", "pre_return", "post_return", "post_success", *eval_keys])
    global_steps = 0
    envs = [make_env(meta, args.task_set, args.env_name, args.seed + 1000 + i, args=args) for i in range(args.meta_batch_size)]
    try:
        for update in range(args.num_updates):
            t0 = time.time()
            if args.task_set == "ML1":
                assigned = [args.env_name] * args.meta_batch_size
            else:
                assigned = make_balanced_class_assignment(class_names, args.meta_batch_size, rng)
            task_inner_data, task_outer_data = [], []
            pre_returns, post_returns, post_successes = [], [], []
            vf_losses = []
            base_params = dict(policy.named_parameters())
            for env, name in zip(envs, assigned):
                env.sample_new_task(env_name=name)
                params = _tree_clone(base_params)
                all_inner_eps = []
                for _ in range(args.num_grad_updates):
                    inner_eps = [collect_episode(env, policy, value_fn, params, args, obs_rms=obs_rms) for _ in range(args.inner_episodes)]
                    vf_losses.append(process_episodes_like_garage(inner_eps, value_fn, vf_opt, initial_vf_state, args))
                    all_inner_eps.extend(inner_eps)
                    inner_data = concat_episodes(inner_eps)
                    params = adapt_params(policy, params, inner_data, args)
                outer_eps = [collect_episode(env, policy, value_fn, params, args, obs_rms=obs_rms) for _ in range(args.outer_episodes)]
                vf_losses.append(process_episodes_like_garage(outer_eps, value_fn, vf_opt, initial_vf_state, args))
                task_inner_data.append(concat_episodes(all_inner_eps))
                task_outer_data.append((params, concat_episodes(outer_eps)))
                pre_returns.extend([e.ep_return for e in all_inner_eps])
                post_returns.extend([e.ep_return for e in outer_eps])
                post_successes.extend([e.success for e in outer_eps])
                global_steps += sum(len(e.rewards) for e in all_inner_eps + outer_eps)
            meta_losses = []
            for params, data in task_outer_data:
                meta_losses.append(ppo_policy_loss(policy, params, data, args.lr_clip_range, args.center_adv, args.positive_adv, args.policy_ent_coeff))
            meta_loss = torch.stack(meta_losses).mean()
            meta_opt.zero_grad(set_to_none=True)
            meta_loss.backward()
            if getattr(args, "meta_grad_clip", 0.0) and float(args.meta_grad_clip) > 0.0:
                nn.utils.clip_grad_norm_(policy.parameters(), float(args.meta_grad_clip))
            meta_opt.step()
            vf_loss = float(np.mean(vf_losses)) if vf_losses else 0.0
            eval_summaries = {k: np.nan for k in eval_keys}
            if args.eval_interval and (update + 1) % args.eval_interval == 0:
                summaries, eval_rows = evaluate_maml_ppo(policy, value_fn, meta, args, obs_rms=obs_rms, initial_vf_state=initial_vf_state)
                eval_summaries.update(summaries)
                append_eval_rows(eval_task_path, update + 1, global_steps, eval_rows)
            observed_update_steps = sum(d["obs"].shape[0] for d in task_inner_data) + sum(d["obs"].shape[0] for _, d in task_outer_data)
            if update == 0 and observed_update_steps != expected_steps_per_update:
                print(
                    "[maml_ppo] note: observed env steps this update "
                    f"({observed_update_steps}) differ from expected_max_steps_per_update "
                    f"({expected_steps_per_update}). This is normal only if episodes terminate before rollout_steps. "
                    "If expected_max_steps_per_update is not what you intended, your CLI args were not passed."
                )
            row = [update + 1, global_steps, float(meta_loss.detach().cpu()), vf_loss, float(np.mean(pre_returns)), float(np.mean(post_returns)), float(np.mean(post_successes)), *[eval_summaries.get(k, np.nan) for k in eval_keys]]
            with open(metrics_path, "a", newline="") as f:
                csv.writer(f).writerow(row)
            print(f"[maml_ppo] update {update+1}/{args.num_updates} steps={global_steps} meta_loss={row[2]:.4f} pre_ret={row[4]:.2f} post_ret={row[5]:.2f} succ={100*row[6]:.1f}% time={time.time()-t0:.1f}s")
        torch.save({"policy": policy.state_dict(), "value_function": value_fn.state_dict(), "args": vars(args)}, os.path.join(out_dir, "native_maml_ppo.pth"))
    finally:
        for e in envs:
            e.close()


if __name__ == "__main__":
    parser = add_maml_args()
    train_maml_ppo(parser.parse_args())
