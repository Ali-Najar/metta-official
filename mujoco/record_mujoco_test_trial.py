"""Record a quick MuJoCo meta-RL test trial video without training.

This is a smoke test for the HalfCheetahDir, HalfCheetahVel, and AntDir task
wrappers. It uses random actions by default, so the video is only meant to verify
that environments, rendering, and task rewards are wired up correctly.
"""

import argparse
import json
import os
import sys
from pathlib import Path


def _configure_headless_mujoco_rendering():
    """Prefer EGL for MuJoCo video rendering on headless Linux machines.

    Users can override this by exporting MUJOCO_GL=glfw, egl, or osmesa before
    launching this script. The setting must happen before importing utils,
    Gymnasium, or MuJoCo.
    """
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY") and "MUJOCO_GL" not in os.environ:
        os.environ["MUJOCO_GL"] = "egl"
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")


_configure_headless_mujoco_rendering()

import numpy as np

from utils import MUJOCO_TASK_SETS, MetaWorldTaskSamplerEnv, build_mujoco_meta_benchmark


def safe_token(text):
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(text)).strip("._") or "task"


def main():
    parser = argparse.ArgumentParser(description="Record a MuJoCo meta-RL test trial smoke-test video.")
    parser.add_argument("--task_set", type=str, default="HalfCheetahVel", choices=MUJOCO_TASK_SETS)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--rollout_steps", type=int, default=200)
    parser.add_argument("--trial_length", type=int, default=1)
    parser.add_argument("--task_name", type=str, default="", help="Exact held-out test task name. Empty uses first test task.")
    parser.add_argument("--policy", type=str, default="random", choices=["random", "zero"])
    parser.add_argument("--out_dir", type=str, default="mujoco_test_videos")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--every_n_steps", type=int, default=1)
    parser.add_argument("--mujoco_num_train_tasks", type=int, default=0)
    parser.add_argument("--mujoco_num_test_tasks", type=int, default=0)
    parser.add_argument("--mujoco_min_velocity", type=float, default=0.0)
    parser.add_argument("--mujoco_max_velocity", type=float, default=3.0)
    parser.add_argument("--mujoco_action_normalization_scale", type=float, default=1.0)
    parser.add_argument("--mujoco_max_episode_steps", type=int, default=0)
    parser.add_argument("--mujoco_hc_ctrl_cost_weight", type=float, default=0.05)
    parser.add_argument("--mujoco_ant_ctrl_cost_weight", type=float, default=0.5)
    parser.add_argument("--mujoco_ant_contact_cost_weight", type=float, default=5e-4)
    parser.add_argument(
        "--mujoco_ant_dir_mode",
        type=str,
        default="x_axis",
        choices=("x_axis", "xy_uniform"),
        help="AntDir directions: x_axis for paper-style forward/backward; xy_uniform for all 2D directions.",
    )
    args = parser.parse_args()

    try:
        import imageio.v2 as imageio
    except Exception as exc:
        raise RuntimeError("Install imageio and imageio-ffmpeg to save MP4 files: pip install imageio imageio-ffmpeg") from exc

    meta = build_mujoco_meta_benchmark(args.task_set, args=args)
    task_names = list(meta.test_classes.keys())
    if not task_names:
        raise RuntimeError("No held-out test tasks were created.")
    task_name = args.task_name or task_names[0]
    if task_name not in meta.test_classes:
        raise ValueError(f"Unknown task_name {task_name!r}. Available examples: {task_names[:10]}")

    env = MetaWorldTaskSamplerEnv(
        meta.test_classes,
        meta.test_tasks,
        seed=args.seed + 12345,
        mask_goal=False,
        render_kwargs={"render_mode": "rgb_array", "width": args.width, "height": args.height},
    )

    frames = []
    episode_returns = []
    episode_lengths = []
    try:
        env.sample_new_task(env_name=task_name)
        obs, _ = env.reset()
        frames.append(np.asarray(env.render()))
        rng = np.random.default_rng(args.seed)
        for ep in range(args.trial_length):
            if ep > 0:
                obs, _ = env.reset()
                frames.append(np.asarray(env.render()))
            ep_return = 0.0
            ep_len = 0
            for step in range(args.rollout_steps):
                if args.policy == "zero":
                    action = np.zeros(env.action_space.shape, dtype=np.float32)
                else:
                    action = env.action_space.sample()
                    # Reproducible env.action_space.sample across Gym versions is not guaranteed;
                    # use the seeded RNG if the action space exposes finite bounds.
                    if np.isfinite(env.action_space.low).all() and np.isfinite(env.action_space.high).all():
                        action = rng.uniform(env.action_space.low, env.action_space.high).astype(np.float32)
                obs, reward, terminated, truncated, _info = env.step(action)
                ep_return += float(reward)
                ep_len += 1
                if step % args.every_n_steps == 0:
                    frames.append(np.asarray(env.render()))
                if terminated or truncated:
                    break
            episode_returns.append(ep_return)
            episode_lengths.append(ep_len)
    finally:
        env.close()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{safe_token(args.task_set)}_{safe_token(task_name)}_{args.policy}_trial.mp4"
    imageio.mimsave(str(path), frames, fps=args.fps)
    meta_path = path.with_suffix(".json")
    meta_path.write_text(json.dumps({
        "task_set": args.task_set,
        "task_name": task_name,
        "policy": args.policy,
        "rollout_steps": args.rollout_steps,
        "trial_length": args.trial_length,
        "mujoco_action_normalization_scale": args.mujoco_action_normalization_scale,
        "mujoco_max_episode_steps": args.mujoco_max_episode_steps,
        "mujoco_ant_dir_mode": args.mujoco_ant_dir_mode,
        "episode_returns": episode_returns,
        "episode_lengths": episode_lengths,
        "num_frames": len(frames),
        "fps": args.fps,
    }, indent=2, sort_keys=True))
    print(f"Saved video: {path}")
    print(f"Saved metadata: {meta_path}")


if __name__ == "__main__":
    main()
