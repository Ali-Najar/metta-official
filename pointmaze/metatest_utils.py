"""Shared held-out meta-testing utilities for the native meta-RL baselines.

The trainers in this repository report meta-testing as an adaptation curve: run
one held-out trial composed of multiple episodes on unseen Meta-World test tasks,
record each episode's return/success, and summarize configurable prefixes.  The
mechanism that adapts across the episodes stays method-specific and is implemented
inside each trainer (memory state for RL2/ECET/TrMRL/AMAGO/VariBAD, gradient
updates for MAML, posterior inference for PEARL).
"""

from __future__ import annotations

import csv
import os
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


def parse_int_list(value):
    """Parse comma-separated positive integer lists, e.g. ``5,25``."""
    if value is None:
        return None
    if isinstance(value, (tuple, list)):
        return tuple(int(x) for x in value)
    value = str(value).strip().lower()
    if value in ["", "none", "0"]:
        return None
    return tuple(int(x.strip()) for x in value.split(",") if x.strip())


def finalize_eval_args(args, train_trial_attr: str = "episodes_per_trial"):
    """Fill and validate eval_trial_length/eval_report_lengths fields in-place."""
    if not hasattr(args, "eval_trial_length") or args.eval_trial_length is None:
        args.eval_trial_length = int(getattr(args, train_trial_attr, 5))
    if not hasattr(args, "eval_report_lengths") or args.eval_report_lengths is None:
        args.eval_report_lengths = (int(args.eval_trial_length),)
    else:
        seen = set()
        cleaned = []
        for length in args.eval_report_lengths:
            length = int(length)
            if length <= 0:
                raise ValueError("All eval_report_lengths must be positive.")
            if length not in seen:
                seen.add(length)
                cleaned.append(length)
        args.eval_report_lengths = tuple(cleaned)
    if max(args.eval_report_lengths) > args.eval_trial_length:
        raise ValueError(
            f"max(eval_report_lengths)={max(args.eval_report_lengths)} is larger than "
            f"eval_trial_length={args.eval_trial_length}."
        )
    if getattr(args, "eval_num_trials", 1) <= 0:
        raise ValueError("eval_num_trials must be positive.")
    if getattr(args, "eval_num_tasks", 1) <= 0:
        raise ValueError("eval_num_tasks must be positive.")
    return args


def make_eval_assignment(class_names: Sequence[str], n: int, rng: np.random.Generator) -> List[str]:
    """Balance test classes across eval envs, then shuffle."""
    class_names = list(class_names)
    if not class_names:
        raise ValueError("No test classes available for meta-testing.")
    assigned: List[str] = []
    while len(assigned) < n:
        assigned.extend(class_names)
    assigned = assigned[:n]
    rng.shuffle(assigned)
    return assigned


def summarize_adaptation_curve(
    returns: np.ndarray,
    successes: np.ndarray,
    assigned_by_round: Sequence[Sequence[str]],
    report_lengths: Iterable[int],
    method_name: str = "eval",
    print_curve: bool = True,
) -> Tuple[Dict[str, float], List[Dict[str, object]]]:
    """Summarize a held-out adaptation rollout.

    Args:
        returns: float array with shape (eval_rounds, num_tasks, eval_trial_length).
        successes: bool array with the same shape.
        assigned_by_round: task class labels for each eval round and env index.
        report_lengths: prefix lengths to summarize.
        method_name: printed prefix.
        print_curve: whether to print the per-episode adaptation curve.
    """
    returns = np.asarray(returns, dtype=np.float32)
    successes = np.asarray(successes, dtype=bool)
    if returns.shape != successes.shape:
        raise ValueError(f"returns shape {returns.shape} does not match successes {successes.shape}")
    if returns.ndim != 3:
        raise ValueError(f"returns must have shape (rounds,tasks,episodes), got {returns.shape}")
    R, N, E = returns.shape
    rows: List[Dict[str, object]] = []
    for r in range(R):
        assigned = list(assigned_by_round[r])
        if len(assigned) != N:
            raise ValueError("assigned_by_round entry length does not match num tasks")
        cumulative_any = np.zeros(N, dtype=bool)
        for ep in range(E):
            cumulative_any = np.logical_or(cumulative_any, successes[r, :, ep])
            for env_idx in range(N):
                rows.append(
                    {
                        "eval_round": int(r),
                        "eval_trial_id": int(r * N + env_idx),
                        "env_index": int(env_idx),
                        "env_name": str(assigned[env_idx]),
                        "episode_index": int(ep + 1),
                        "episode_return": float(returns[r, env_idx, ep]),
                        "episode_success": int(successes[r, env_idx, ep]),
                        "cum_anysuccess": int(cumulative_any[env_idx]),
                    }
                )

    summaries: Dict[str, float] = {}
    if print_curve:
        print(f"[{method_name}] meta-test adaptation curve:")
        for ep in range(E):
            ep_ret = float(returns[:, :, ep].mean())
            ep_succ = float(successes[:, :, ep].mean())
            ep_any = float(successes[:, :, : ep + 1].any(axis=2).mean())
            print(f"  ep {ep + 1:02d}: return={ep_ret:.2f}, success={100 * ep_succ:.1f}%, any<=ep={100 * ep_any:.1f}%")

    for length in report_lengths:
        length = int(length)
        if length > E:
            continue
        prefix = f"eval_len_{length}"
        prefix_returns = returns[:, :, :length]
        prefix_successes = successes[:, :, :length]
        summaries[f"{prefix}_trial_return"] = float(prefix_returns.sum(axis=2).mean())
        summaries[f"{prefix}_final_return"] = float(returns[:, :, length - 1].mean())
        summaries[f"{prefix}_final_success"] = float(successes[:, :, length - 1].mean())
        summaries[f"{prefix}_anysuccess"] = float(prefix_successes.any(axis=2).mean())
        summaries[f"{prefix}_mean_ep_success"] = float(prefix_successes.mean())
        if print_curve:
            print(
                f"[{method_name}] eval prefix {length}: "
                f"trial_return={summaries[f'{prefix}_trial_return']:.2f}, "
                f"final_return={summaries[f'{prefix}_final_return']:.2f}, "
                f"final_success={100 * summaries[f'{prefix}_final_success']:.1f}%, "
                f"anysuccess={100 * summaries[f'{prefix}_anysuccess']:.1f}%, "
                f"mean_ep_success={100 * summaries[f'{prefix}_mean_ep_success']:.1f}%"
            )
    return summaries, rows


def append_eval_rows(path: str, update_or_epoch: int, timestep: int, rows: Sequence[Dict[str, object]]):
    """Append per-episode meta-test rows to a CSV file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = [
        "update",
        "timestep",
        "eval_round",
        "eval_trial_id",
        "env_index",
        "env_name",
        "episode_index",
        "episode_return",
        "episode_success",
        "cum_anysuccess",
    ]
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for row in rows:
            out = {"update": update_or_epoch, "timestep": timestep}
            out.update(row)
            writer.writerow(out)
