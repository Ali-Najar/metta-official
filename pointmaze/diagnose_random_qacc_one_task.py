# ---- quiet third-party startup noise (must run before JAX/Brax imports) ----
import os
_pointmaze_jax_platform = os.environ.get("POINTMAZE_JAX_PLATFORM")
if _pointmaze_jax_platform:
    os.environ["JAX_PLATFORMS"] = _pointmaze_jax_platform
else:
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
# -------------------------------------------------------------------------

#!/usr/bin/env python3
"""
Random-action MuJoCo QACC diagnostic for ONE Meta-World task class.

This does NOT load any model/checkpoint and does NOT use PPO/TTT.
It only runs random actions on one selected task class and logs simulator
state around QACC/qvel explosions.

Example:
    python diagnose_random_qacc_one_task.py \
      --task_set ML45 \
      --task_name peg-insert-side-v3 \
      --split train \
      --episodes 20 \
      --rollout_steps 500 \
      --action_mode uniform \
      --out_dir qacc_random_peg_insert

Try tanh-normal random actions with the same action scale as your policy:
    python diagnose_random_qacc_one_task.py \
      --task_set ML45 \
      --task_name peg-insert-side-v3 \
      --split train \
      --episodes 20 \
      --action_mode normal_tanh \
      --random_std 1.0 \
      --action_scale 0.95
"""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import metaworld

from utils import MetaWorldTaskSamplerEnv, PointMazeTaskSamplerEnv, build_pointmaze_suite, is_pointmaze_task_set


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def should_mask_goal(task_set):
    return task_set == "ML1"


def build_metaworld(task_set, env_name, args=None):
    if is_pointmaze_task_set(task_set):
        return build_pointmaze_suite(args)
    if task_set == "ML10":
        return metaworld.ML10()
    if task_set == "ML45":
        return metaworld.ML45()
    if task_set == "ML1":
        return metaworld.ML1(env_name)
    raise ValueError("task_set must be ML1, ML10, ML45, POINTMAZE, POINTMAZE_POS, or POINTMAZE_WALLS.")


def unwrap_mujoco_env(env):
    """Best-effort unwrap to an object with .data/.model."""
    objs = [env]
    seen = set()

    cur = env
    for _ in range(30):
        if id(cur) in seen:
            break
        seen.add(id(cur))

        found_next = False
        for attr in ["env", "unwrapped", "_env", "wrapped_env"]:
            if hasattr(cur, attr):
                try:
                    nxt = getattr(cur, attr)
                except Exception:
                    nxt = None
                if nxt is not None and id(nxt) not in seen:
                    objs.append(nxt)
                    cur = nxt
                    found_next = True
                    break
        if not found_next:
            break

    for obj in objs:
        if hasattr(obj, "data") and hasattr(obj, "model"):
            return obj
    return objs[-1]


def mujoco_diag(env):
    mj = unwrap_mujoco_env(env)
    data = getattr(mj, "data", None)
    out = {
        "has_mujoco": False,
        "time": np.nan,
        "qacc_max_abs": np.nan,
        "qacc_argmax": -1,
        "qvel_max_abs": np.nan,
        "qvel_argmax": -1,
        "qpos_max_abs": np.nan,
        "qpos_argmax": -1,
        "ctrl_max_abs": np.nan,
        "ctrl_argmax": -1,
        "ncon": np.nan,
    }
    if data is None:
        return out

    out["has_mujoco"] = True
    if hasattr(data, "time"):
        try:
            out["time"] = float(data.time)
        except Exception:
            pass

    for name in ["qacc", "qvel", "qpos", "ctrl"]:
        arr = getattr(data, name, None)
        if arr is None:
            continue
        arr = np.asarray(arr, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            continue
        abs_arr = np.abs(arr)
        if np.isfinite(abs_arr).any():
            out[f"{name}_max_abs"] = float(np.nanmax(abs_arr))
            out[f"{name}_argmax"] = int(np.nanargmax(abs_arr))
        else:
            out[f"{name}_max_abs"] = float("inf")
            out[f"{name}_argmax"] = -1

    ncon = getattr(data, "ncon", None)
    if ncon is not None:
        try:
            out["ncon"] = int(ncon)
        except Exception:
            pass

    return out


def action_stats(action):
    a = np.asarray(action, dtype=np.float64).reshape(-1)
    abs_a = np.abs(a)
    return {
        "action_finite": int(np.isfinite(a).all()),
        "action_mean_abs": float(np.nanmean(abs_a)),
        "action_max_abs": float(np.nanmax(abs_a)),
        "action_argmax": int(np.nanargmax(abs_a)) if np.isfinite(abs_a).any() else -1,
        "action_sat_095_frac": float(np.mean(abs_a > 0.95)),
        "action_sat_099_frac": float(np.mean(abs_a > 0.99)),
    }


def sample_action(env, args):
    if args.action_mode == "uniform":
        # Sample directly from the env action space, usually [-1, 1].
        action = env.action_space.sample().astype(np.float32)

    elif args.action_mode == "normal_tanh":
        raw = np.random.randn(*env.action_space.shape).astype(np.float32) * args.random_std
        action = args.action_scale * np.tanh(raw)

    elif args.action_mode == "normal_clip":
        raw = np.random.randn(*env.action_space.shape).astype(np.float32) * args.random_std
        action = np.clip(raw, env.action_space.low, env.action_space.high)

    elif args.action_mode == "zeros":
        action = np.zeros(env.action_space.shape, dtype=np.float32)

    else:
        raise ValueError(f"Unknown action_mode: {args.action_mode}")

    if args.extra_action_scale != 1.0:
        action = args.extra_action_scale * action

    if args.clip_actions:
        action = np.clip(action, env.action_space.low, env.action_space.high)

    return action.astype(np.float32)


def success_from_info(info):
    if isinstance(info, dict):
        for key in ["success", "is_success"]:
            if key in info:
                return bool(np.asarray(info[key]).reshape(-1)[0])
    return False


def is_bad(row, args):
    qacc = row["qacc_max_abs"]
    qvel = row["qvel_max_abs"]
    if not np.isfinite(qacc) or not np.isfinite(qvel):
        return True
    if qacc > args.qacc_threshold:
        return True
    if qvel > args.qvel_threshold:
        return True
    return False


def write_rows(path, rows, fieldnames):
    if not rows:
        return
    write_header = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_set", choices=["ML1", "ML10", "ML45", "POINTMAZE", "POINTMAZE_POS", "POINTMAZE_WALLS"], default="ML45")
    parser.add_argument("--task_name", default='reach-v3', help="Task class name, e.g. peg-insert-side-v3.")
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--rollout_steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=123)

    parser.add_argument(
        "--action_mode",
        choices=["uniform", "normal_tanh", "normal_clip", "zeros"],
        default="uniform",
    )
    parser.add_argument("--random_std", type=float, default=1.0)
    parser.add_argument("--action_scale", type=float, default=0.95)
    parser.add_argument("--extra_action_scale", type=float, default=1.0)
    parser.add_argument("--clip_actions", action="store_true")

    parser.add_argument("--qacc_threshold", type=float, default=1e6)
    parser.add_argument("--qvel_threshold", type=float, default=1e5)
    parser.add_argument("--log_all_steps", action="store_true")
    parser.add_argument("--history", type=int, default=25)
    parser.add_argument("--stop_on_first_event", action="store_true")
    parser.add_argument("--out_dir", default="qacc_random_one_task")

    args = parser.parse_args()
    set_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "random_qacc_one_task.csv"
    event_path = out_dir / "events.jsonl"

    meta = build_metaworld(args.task_set, args.task_name)
    if args.split == "train":
        classes = meta.train_classes
        tasks = meta.train_tasks
    else:
        classes = meta.test_classes
        tasks = meta.test_tasks

    if args.task_name not in classes:
        available = ", ".join(sorted(classes.keys()))
        raise ValueError(
            f"Task {args.task_name!r} not found in {args.task_set} {args.split} classes. "
            f"Available: {available}"
        )

    env = MetaWorldTaskSamplerEnv(
        classes,
        tasks,
        seed=args.seed,
        mask_goal=should_mask_goal(args.task_set),
    )
    env.sample_new_task(env_name=args.task_name)

    fieldnames = [
        "task_set", "split", "task_name", "episode", "step",
        "reward", "success", "done", "terminated", "truncated",
        "obs_finite", "next_obs_finite", "bad_state",
        "action_finite", "action_mean_abs", "action_max_abs", "action_argmax",
        "action_sat_095_frac", "action_sat_099_frac",
        "has_mujoco", "time",
        "qacc_max_abs", "qacc_argmax",
        "qvel_max_abs", "qvel_argmax",
        "qpos_max_abs", "qpos_argmax",
        "ctrl_max_abs", "ctrl_argmax",
        "ncon",
    ]

    with open(out_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2, sort_keys=True)

    print("Random QACC diagnostic")
    print(f"  task_set: {args.task_set}")
    print(f"  split: {args.split}")
    print(f"  task_name: {args.task_name}")
    print(f"  action_mode: {args.action_mode}")
    print(f"  action_scale: {args.action_scale}")
    print(f"  extra_action_scale: {args.extra_action_scale}")
    print(f"  csv: {csv_path}")

    total_events = 0
    recent = []

    for ep in range(args.episodes):
        obs, _ = env.reset()
        obs = np.asarray(obs, dtype=np.float32)

        for step in range(args.rollout_steps):
            action = sample_action(env, args)
            obs_finite = bool(np.isfinite(obs).all())

            next_obs, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            success = success_from_info(info)
            next_obs = np.asarray(next_obs, dtype=np.float32)
            next_obs_finite = bool(np.isfinite(next_obs).all())

            row = {
                "task_set": args.task_set,
                "split": args.split,
                "task_name": args.task_name,
                "episode": ep + 1,
                "step": step + 1,
                "reward": float(reward),
                "success": int(success),
                "done": int(done),
                "terminated": int(terminated),
                "truncated": int(truncated),
                "obs_finite": int(obs_finite),
                "next_obs_finite": int(next_obs_finite),
            }
            row.update(action_stats(action))
            row.update(mujoco_diag(env))
            row["bad_state"] = int(is_bad(row, args) or (not next_obs_finite))

            recent.append(dict(row))
            if len(recent) > args.history:
                recent.pop(0)

            if args.log_all_steps or row["bad_state"]:
                write_rows(csv_path, [row], fieldnames)

            if row["bad_state"]:
                total_events += 1
                event = {
                    "event_index": total_events,
                    "episode": ep + 1,
                    "step": step + 1,
                    "row": row,
                    "recent_history": recent,
                }
                with open(event_path, "a") as f:
                    f.write(json.dumps(event) + "\n")

                print(
                    "BAD STATE | "
                    f"ep={ep+1} step={step+1} "
                    f"qacc={row['qacc_max_abs']:.3e}@{row['qacc_argmax']} "
                    f"qvel={row['qvel_max_abs']:.3e}@{row['qvel_argmax']} "
                    f"action_max={row['action_max_abs']:.3f}@{row['action_argmax']} "
                    f"ncon={row['ncon']} reward={row['reward']:.3f}"
                )

                if args.stop_on_first_event:
                    env.close()
                    print(f"Stopped on first event. CSV: {csv_path}")
                    print(f"Events: {event_path}")
                    return

            obs = next_obs

            if done:
                break

        if (ep + 1) % max(1, args.episodes // 10) == 0:
            print(f"episode {ep+1}/{args.episodes} | events={total_events}")

    env.close()
    print(f"Done. episodes={args.episodes}, events={total_events}")
    print(f"CSV: {csv_path}")
    print(f"Events: {event_path}")


if __name__ == "__main__":
    main()
