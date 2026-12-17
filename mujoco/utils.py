import numpy as np
import warnings
from dataclasses import dataclass
import torch
import torch.nn as nn
import gymnasium as gym


class GoalMaskedEnv(gym.Wrapper):
    """Removes goal coordinates from observations."""
    def __init__(self, env):
        super().__init__(env)
        obs_space = env.observation_space
        if hasattr(env.unwrapped, "goal_space"):
            goal_dim = env.unwrapped.goal_space.shape[0]
        else:
            goal_dim = 3
        self.proprio_dim = obs_space.shape[0] - goal_dim
        self.observation_space = gym.spaces.Box(
            low=obs_space.low[:self.proprio_dim],
            high=obs_space.high[:self.proprio_dim],
            dtype=obs_space.dtype,
        )

    def reset(self, **kwargs):
        out = self.env.reset(**kwargs)

        if isinstance(out, tuple) and len(out) == 2:
            obs, info = out
        else:
            obs, info = out, {}

        return obs[:self.proprio_dim], info

    def step(self, action):
        out = self.env.step(action)

        if isinstance(out, tuple) and len(out) == 5:
            obs, reward, terminated, truncated, info = out
        elif isinstance(out, tuple) and len(out) == 4:
            obs, reward, done, info = out
            terminated = bool(done)
            truncated = False
        else:
            raise RuntimeError(f"Unexpected step return format: {type(out)} / {out}")

        return obs[:self.proprio_dim], reward, terminated, truncated, info


class MujocoNormalizedActionWrapper(gym.ActionWrapper):
    """Normalize MuJoCo action coordinates to [-scale, scale].

    This matches the pytorch-maml-rl NormalizedActionWrapper: the policy sees
    actions in [-scale, scale], and the wrapper maps them linearly to the
    wrapped environment's true action bounds before stepping MuJoCo.
    """

    def __init__(self, env, scale=1.0):
        super().__init__(env)
        self.scale = float(scale)
        if self.scale <= 0.0:
            raise ValueError("mujoco_action_normalization_scale must be > 0.")
        shape = self.env.action_space.shape
        self.action_space = gym.spaces.Box(
            low=-self.scale,
            high=self.scale,
            shape=shape,
            dtype=np.float32,
        )

    def action(self, action):
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, -self.scale, self.scale)
        lb = np.asarray(self.env.action_space.low, dtype=np.float32)
        ub = np.asarray(self.env.action_space.high, dtype=np.float32)
        if np.all(np.isfinite(lb)) and np.all(np.isfinite(ub)):
            action = lb + (action + self.scale) * (ub - lb) / (2.0 * self.scale)
            action = np.clip(action, lb, ub)
        return action.astype(getattr(self.env.action_space, "dtype", np.float32), copy=False)

    def reverse_action(self, action):
        action = np.asarray(action, dtype=np.float32)
        lb = np.asarray(self.env.action_space.low, dtype=np.float32)
        ub = np.asarray(self.env.action_space.high, dtype=np.float32)
        action = np.clip(action, lb, ub)
        if np.all(np.isfinite(lb)) and np.all(np.isfinite(ub)):
            action = 2.0 * self.scale * (action - lb) / (ub - lb) - self.scale
        return np.clip(action, -self.scale, self.scale).astype(np.float32, copy=False)


def _unwrap_mujoco_env(env):
    """Best-effort unwrap to the object that owns MuJoCo data/model."""
    cur = env
    seen = set()
    candidates = [env]
    for _ in range(30):
        if id(cur) in seen:
            break
        seen.add(id(cur))
        moved = False
        for attr in ("env", "unwrapped", "_env", "wrapped_env"):
            if hasattr(cur, attr):
                try:
                    nxt = getattr(cur, attr)
                except Exception:
                    nxt = None
                if nxt is not None and id(nxt) not in seen:
                    candidates.append(nxt)
                    cur = nxt
                    moved = True
                    break
        if not moved:
            break
    for candidate in candidates:
        if hasattr(candidate, "data") and hasattr(candidate, "model"):
            return candidate
    return candidates[-1]


def get_mujoco_instability_info(env):
    """Return qacc/qvel diagnostics from a MuJoCo env if available."""
    mj = _unwrap_mujoco_env(env)
    data = getattr(mj, "data", None)
    info = {
        "qacc_max_abs": np.nan,
        "qacc_argmax": -1,
        "qvel_max_abs": np.nan,
        "qvel_argmax": -1,
        "qacc_nonfinite": False,
        "qvel_nonfinite": False,
    }
    if data is None:
        return info

    for name in ("qacc", "qvel"):
        arr = getattr(data, name, None)
        if arr is None:
            continue
        arr = np.asarray(arr, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            continue
        finite = np.isfinite(arr)
        info[f"{name}_nonfinite"] = bool(not finite.all())
        abs_arr = np.abs(arr)
        if np.isfinite(abs_arr).any():
            info[f"{name}_max_abs"] = float(np.nanmax(abs_arr))
            info[f"{name}_argmax"] = int(np.nanargmax(abs_arr))
        else:
            info[f"{name}_max_abs"] = float("inf")
            info[f"{name}_argmax"] = -1
    return info



MUJOCO_TASK_SETS = ("HalfCheetahDir", "HalfCheetahVel", "AntDir")
_MUJOCO_ALIASES = {
    "halfcheetahdir": "HalfCheetahDir",
    "half_cheetah_dir": "HalfCheetahDir",
    "half-cheetah-dir": "HalfCheetahDir",
    "cheetah_dir": "HalfCheetahDir",
    "cheetah-dir": "HalfCheetahDir",
    "halfcheetahvel": "HalfCheetahVel",
    "half_cheetah_vel": "HalfCheetahVel",
    "half-cheetah-vel": "HalfCheetahVel",
    "cheetah_vel": "HalfCheetahVel",
    "cheetah-vel": "HalfCheetahVel",
    "antdir": "AntDir",
    "ant_dir": "AntDir",
    "ant-dir": "AntDir",
}


def normalize_mujoco_task_set(task_set):
    """Return the canonical MuJoCo meta-RL task-set name, or the original string."""
    if task_set in MUJOCO_TASK_SETS:
        return task_set
    key = str(task_set).strip().replace(" ", "_").lower()
    return _MUJOCO_ALIASES.get(key, task_set)


def is_mujoco_task_set(task_set):
    return normalize_mujoco_task_set(task_set) in MUJOCO_TASK_SETS


def add_mujoco_meta_args(parser):
    """Add optional controls for HalfCheetahDir/HalfCheetahVel/AntDir task sets.

    Defaults are intentionally conservative and keep the original Meta-World
    behavior unchanged. A value of 0 means: use the task-set default or leave an
    extra wrapper disabled, depending on the argument.
    """
    parser.add_argument(
        "--mujoco_num_train_tasks",
        type=int,
        default=0,
        help=(
            "Number of training task variations for MuJoCo meta-RL task sets. "
            "0 uses defaults: 2 for HalfCheetahDir, 50 for HalfCheetahVel/AntDir."
        ),
    )
    parser.add_argument(
        "--mujoco_num_test_tasks",
        type=int,
        default=0,
        help=(
            "Number of held-out evaluation task variations for MuJoCo meta-RL task sets. "
            "0 uses defaults: 2 for HalfCheetahDir, 20 for HalfCheetahVel/AntDir."
        ),
    )
    parser.add_argument(
        "--mujoco_min_velocity",
        type=float,
        default=0.0,
        help="Minimum target velocity for HalfCheetahVel.",
    )
    parser.add_argument(
        "--mujoco_max_velocity",
        type=float,
        default=3.0,
        help="Maximum target velocity for HalfCheetahVel.",
    )
    parser.add_argument(
        "--mujoco_action_normalization_scale",
        type=float,
        default=1.0,
        help=(
            "Scale for the MuJoCo normalized action wrapper. The policy/env action "
            "space becomes [-scale, scale], then actions are mapped linearly to the "
            "base MuJoCo action bounds. Use 10.0 to match pytorch-maml-rl configs."
        ),
    )
    parser.add_argument(
        "--mujoco_max_episode_steps",
        type=int,
        default=0,
        help=(
            "Optional TimeLimit horizon for MuJoCo meta-RL episodes. 0 leaves the "
            "underlying Gymnasium limit in place and the trainer uses --rollout_steps. "
            "Use 100 to match pytorch-maml-rl HalfCheetahVel."
        ),
    )
    parser.add_argument(
        "--mujoco_hc_ctrl_cost_weight",
        type=float,
        default=0.05,
        help="Control-cost weight for HalfCheetahDir/HalfCheetahVel rewards.",
    )
    parser.add_argument(
        "--mujoco_ant_ctrl_cost_weight",
        type=float,
        default=0.5,
        help="Control-cost weight for AntDir rewards.",
    )
    parser.add_argument(
        "--mujoco_ant_contact_cost_weight",
        type=float,
        default=5e-4,
        help="Contact-cost weight for AntDir rewards when contact forces are available.",
    )
    parser.add_argument(
        "--mujoco_ant_dir_mode",
        type=str,
        default="x_axis",
        choices=("x_axis", "xy_uniform"),
        help=(
            "AntDir task distribution. x_axis matches the common paper setup: "
            "forward/backward along the x axis only. xy_uniform keeps the older "
            "2D uniform-direction behavior."
        ),
    )
    return parser


@dataclass(frozen=True)
class MujocoMetaTask:
    benchmark: str
    env_name: str
    gym_id: str
    task_kind: str
    direction: float = 1.0
    target_velocity: float = 0.0
    direction_angle: float = 0.0
    hc_ctrl_cost_weight: float = 0.05
    ant_ctrl_cost_weight: float = 0.5
    ant_contact_cost_weight: float = 5e-4
    ant_dir_mode: str = "x_axis"
    action_normalization_scale: float = 1.0
    max_episode_steps: int = 0


class MujocoMetaBenchmark:
    """Small Meta-World-like container for classic MuJoCo meta-RL benchmarks."""

    def __init__(
        self,
        task_set,
        seed=1,
        num_train_tasks=0,
        num_test_tasks=0,
        min_velocity=0.0,
        max_velocity=3.0,
        hc_ctrl_cost_weight=0.05,
        ant_ctrl_cost_weight=0.5,
        ant_contact_cost_weight=5e-4,
        ant_dir_mode="x_axis",
        action_normalization_scale=1.0,
        max_episode_steps=0,
    ):
        task_set = normalize_mujoco_task_set(task_set)
        if task_set not in MUJOCO_TASK_SETS:
            raise ValueError(f"Unknown MuJoCo task_set {task_set}. Choose one of {MUJOCO_TASK_SETS}.")
        self.task_set = task_set
        self.seed = int(seed if seed is not None else 1)
        self.min_velocity = float(min_velocity)
        self.max_velocity = float(max_velocity)
        self.hc_ctrl_cost_weight = float(hc_ctrl_cost_weight)
        self.ant_ctrl_cost_weight = float(ant_ctrl_cost_weight)
        self.ant_contact_cost_weight = float(ant_contact_cost_weight)
        self.ant_dir_mode = str(ant_dir_mode or "x_axis").strip().lower().replace("-", "_")
        if self.ant_dir_mode not in ("x_axis", "xy_uniform"):
            raise ValueError("--mujoco_ant_dir_mode must be either 'x_axis' or 'xy_uniform'.")
        self.action_normalization_scale = float(action_normalization_scale)
        self.max_episode_steps = int(max_episode_steps or 0)

        if self.action_normalization_scale <= 0.0:
            raise ValueError("--mujoco_action_normalization_scale must be > 0.")
        if self.max_episode_steps < 0:
            raise ValueError("--mujoco_max_episode_steps must be >= 0.")

        if self.max_velocity <= self.min_velocity:
            raise ValueError("--mujoco_max_velocity must be larger than --mujoco_min_velocity.")

        self.train_tasks = self._make_tasks("train", int(num_train_tasks or 0))
        self.test_tasks = self._make_tasks("test", int(num_test_tasks or 0))
        self.train_classes = {task.env_name: None for task in self.train_tasks}
        self.test_classes = {task.env_name: None for task in self.test_tasks}

        # Compatibility with code paths that expect a single split-less benchmark.
        self.classes = self.train_classes
        self.tasks = self.train_tasks

    def _make_tasks(self, split, requested_n):
        rng_offset = 0 if split == "train" else 10_000
        rng = np.random.default_rng(self.seed + rng_offset)
        if self.task_set == "HalfCheetahDir":
            # The classic HalfCheetahDir distribution has two tasks: forward/backward.
            directions = [1.0, -1.0]
            suffix = {1.0: "forward", -1.0: "backward"}
            return [
                MujocoMetaTask(
                    benchmark=self.task_set,
                    env_name=f"half-cheetah-dir-{suffix[direction]}",
                    gym_id="HalfCheetah-v4",
                    task_kind="half_cheetah_dir",
                    direction=direction,
                    hc_ctrl_cost_weight=self.hc_ctrl_cost_weight,
                    action_normalization_scale=self.action_normalization_scale,
                    max_episode_steps=self.max_episode_steps,
                )
                for direction in directions
            ]

        if self.task_set == "HalfCheetahVel":
            n = requested_n if requested_n > 0 else (50 if split == "train" else 20)
            velocities = rng.uniform(self.min_velocity, self.max_velocity, size=n)
            return [
                MujocoMetaTask(
                    benchmark=self.task_set,
                    env_name=f"half-cheetah-vel-{split}-{i:03d}-v{vel:.3f}",
                    gym_id="HalfCheetah-v4",
                    task_kind="half_cheetah_vel",
                    target_velocity=float(vel),
                    hc_ctrl_cost_weight=self.hc_ctrl_cost_weight,
                    action_normalization_scale=self.action_normalization_scale,
                    max_episode_steps=self.max_episode_steps,
                )
                for i, vel in enumerate(velocities)
            ]

        if self.task_set == "AntDir":
            n = requested_n if requested_n > 0 else (50 if split == "train" else 20)
            if self.ant_dir_mode == "x_axis":
                # Common AntDir meta-RL setup: only forward/backward along x.
                # Keep n task samples for existing batching code, but each sample is
                # one of the two paper-style directions {-1, +1}.
                base = np.array([-1.0, 1.0], dtype=np.float64)
                directions = np.resize(base, n).astype(np.float64)
                rng.shuffle(directions)
                return [
                    MujocoMetaTask(
                        benchmark=self.task_set,
                        env_name=f"ant-dir-{split}-{i:03d}-{'forward' if direction > 0 else 'backward'}",
                        gym_id="Ant-v4",
                        task_kind="ant_dir",
                        direction=float(direction),
                        direction_angle=0.0 if direction > 0 else float(np.pi),
                        ant_ctrl_cost_weight=self.ant_ctrl_cost_weight,
                        ant_contact_cost_weight=self.ant_contact_cost_weight,
                        ant_dir_mode=self.ant_dir_mode,
                        action_normalization_scale=self.action_normalization_scale,
                        max_episode_steps=self.max_episode_steps,
                    )
                    for i, direction in enumerate(directions)
                ]

            angles = rng.uniform(0.0, 2.0 * np.pi, size=n)
            return [
                MujocoMetaTask(
                    benchmark=self.task_set,
                    env_name=f"ant-dir-{split}-{i:03d}-a{angle:.3f}",
                    gym_id="Ant-v4",
                    task_kind="ant_dir",
                    direction=float(np.cos(angle)),
                    direction_angle=float(angle),
                    ant_ctrl_cost_weight=self.ant_ctrl_cost_weight,
                    ant_contact_cost_weight=self.ant_contact_cost_weight,
                    ant_dir_mode=self.ant_dir_mode,
                    action_normalization_scale=self.action_normalization_scale,
                    max_episode_steps=self.max_episode_steps,
                )
                for i, angle in enumerate(angles)
            ]

        raise AssertionError(self.task_set)


def build_mujoco_meta_benchmark(task_set, args=None, **overrides):
    """Build HalfCheetahDir/HalfCheetahVel/AntDir with a Meta-World-like API."""
    def _get(name, default):
        if name in overrides and overrides[name] is not None:
            return overrides[name]
        if args is not None and hasattr(args, name):
            return getattr(args, name)
        return default

    seed = _get("seed", 1)
    return MujocoMetaBenchmark(
        task_set=task_set,
        seed=seed,
        num_train_tasks=_get("mujoco_num_train_tasks", 0),
        num_test_tasks=_get("mujoco_num_test_tasks", 0),
        min_velocity=_get("mujoco_min_velocity", 0.0),
        max_velocity=_get("mujoco_max_velocity", 3.0),
        hc_ctrl_cost_weight=_get("mujoco_hc_ctrl_cost_weight", 0.05),
        ant_ctrl_cost_weight=_get("mujoco_ant_ctrl_cost_weight", 0.5),
        ant_contact_cost_weight=_get("mujoco_ant_contact_cost_weight", 5e-4),
        ant_dir_mode=_get("mujoco_ant_dir_mode", "x_axis"),
        action_normalization_scale=_get("mujoco_action_normalization_scale", 1.0),
        max_episode_steps=_get("mujoco_max_episode_steps", 0),
    )


def _is_mujoco_task_list(tasks):
    return bool(tasks) and isinstance(tasks[0], MujocoMetaTask)


def _candidate_gym_ids(primary_id):
    primary_id = str(primary_id)
    candidates = [primary_id]
    if primary_id.endswith("-v4"):
        candidates.append(primary_id[:-2] + "v5")
    elif primary_id.endswith("-v5"):
        candidates.append(primary_id[:-2] + "v4")
    return candidates


class MujocoTaskSamplerEnv(gym.Env):
    """Task-switching wrapper for HalfCheetahDir, HalfCheetahVel, and AntDir.

    The public API mirrors MetaWorldTaskSamplerEnv: call sample_new_task() to
    pick a task variation, then reset()/step() as usual. Task labels are stored
    in info["task_name"] and rewards are recomputed to match the meta-RL task.
    """

    metadata = {"render_modes": []}

    def __init__(self, classes, tasks, seed=None, mask_goal=True, render_kwargs=None):
        super().__init__()
        self.classes = dict(classes)
        self.tasks = list(tasks)
        if not _is_mujoco_task_list(self.tasks):
            raise ValueError("MujocoTaskSamplerEnv requires MujocoMetaTask tasks.")
        self.tasks_by_env = {}
        for task in self.tasks:
            self.tasks_by_env.setdefault(task.env_name, []).append(task)
        self.env_names = list(self.classes.keys()) or list(self.tasks_by_env.keys())
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.render_kwargs = render_kwargs or {}
        self.env_name = None
        self.task = None
        self.env = None
        self._pending_reset_seed = seed
        self.sample_new_task()
        self.action_space = self.env.action_space
        self.observation_space = self.env.observation_space
        try:
            self.action_space.seed(seed)
        except Exception:
            pass

    def _make_env(self, task):
        last_error = None
        for gym_id in _candidate_gym_ids(task.gym_id):
            try:
                env = gym.make(gym_id, **self.render_kwargs)
                env = MujocoNormalizedActionWrapper(env, scale=task.action_normalization_scale)
                if int(task.max_episode_steps or 0) > 0:
                    env = gym.wrappers.TimeLimit(env, max_episode_steps=int(task.max_episode_steps))
                return env
            except Exception as exc:
                last_error = exc
        raise RuntimeError(
            f"Could not create MuJoCo env for {task.benchmark}. Tried {_candidate_gym_ids(task.gym_id)}. "
            "Install Gymnasium MuJoCo support, e.g. `pip install gymnasium[mujoco]`."
        ) from last_error

    def sample_new_task(self, env_name=None):
        if env_name is None:
            env_name = self.env_names[int(self.rng.integers(len(self.env_names)))]
        elif env_name not in self.tasks_by_env:
            raise ValueError(f"Unknown env_name {env_name}. Available: {self.env_names}")

        task_list = self.tasks_by_env[env_name]
        task = task_list[int(self.rng.integers(len(task_list)))]
        needs_new_env = (
            self.env is None
            or self.task is None
            or self.task.gym_id != task.gym_id
            or float(getattr(self.task, "action_normalization_scale", 1.0)) != float(task.action_normalization_scale)
            or int(getattr(self.task, "max_episode_steps", 0) or 0) != int(task.max_episode_steps or 0)
        )
        if needs_new_env:
            if self.env is not None:
                self.env.close()
            self.env = self._make_env(task)
            self._pending_reset_seed = int(self.rng.integers(0, 2**31 - 1))
        self.task = task
        self.env_name = env_name
        self.hc_ctrl_cost_weight = float(task.hc_ctrl_cost_weight)
        self.ant_ctrl_cost_weight = float(task.ant_ctrl_cost_weight)
        self.ant_contact_cost_weight = float(task.ant_contact_cost_weight)
        return env_name

    def reset(self, **kwargs):
        if self._pending_reset_seed is not None and "seed" not in kwargs:
            kwargs["seed"] = int(self._pending_reset_seed)
            self._pending_reset_seed = None
        out = self.env.reset(**kwargs)
        if isinstance(out, tuple) and len(out) == 2:
            obs, info = out
        else:
            obs, info = out, {}
        info = dict(info or {})
        info.update(self._task_info())
        return obs, info

    def _xy_position(self):
        data = getattr(self.env.unwrapped, "data", None)
        if data is None or not hasattr(data, "qpos"):
            return np.zeros(2, dtype=np.float64)
        qpos = np.asarray(data.qpos, dtype=np.float64).reshape(-1)
        if qpos.size == 0:
            return np.zeros(2, dtype=np.float64)
        if qpos.size == 1:
            return np.array([qpos[0], 0.0], dtype=np.float64)
        return np.array([qpos[0], qpos[1]], dtype=np.float64)

    def _dt(self):
        dt = getattr(self.env.unwrapped, "dt", None)
        if dt is not None:
            return float(dt)
        model = getattr(self.env.unwrapped, "model", None)
        if model is not None and hasattr(model, "opt") and hasattr(model.opt, "timestep"):
            frame_skip = float(getattr(self.env.unwrapped, "frame_skip", 1.0))
            return float(model.opt.timestep) * frame_skip
        return 0.05

    def _task_info(self):
        info = {
            "task_name": self.env_name,
            "task_set": self.task.benchmark,
            "success": False,
            "mujoco_action_normalization_scale": float(self.task.action_normalization_scale),
            "mujoco_max_episode_steps": int(self.task.max_episode_steps or 0),
        }
        if self.task.task_kind == "half_cheetah_dir":
            info["direction"] = float(self.task.direction)
        elif self.task.task_kind == "half_cheetah_vel":
            info["target_velocity"] = float(self.task.target_velocity)
        elif self.task.task_kind == "ant_dir":
            info["direction"] = float(self.task.direction)
            info["direction_angle"] = float(self.task.direction_angle)
            info["direction_x"] = float(np.cos(self.task.direction_angle))
            info["direction_y"] = float(np.sin(self.task.direction_angle))
            info["ant_dir_mode"] = str(getattr(self.task, "ant_dir_mode", "x_axis"))
        return info

    def _half_cheetah_reward(self, action, info, xy_before, xy_after):
        x_velocity = info.get("x_velocity", None)
        if x_velocity is None:
            x_velocity = float((xy_after[0] - xy_before[0]) / max(self._dt(), 1e-8))
        else:
            x_velocity = float(x_velocity)
        ctrl_cost = float(getattr(self, "hc_ctrl_cost_weight", 0.05)) * float(np.square(action).sum())
        if self.task.task_kind == "half_cheetah_dir":
            task_reward = float(self.task.direction) * x_velocity
        else:
            task_reward = -abs(x_velocity - float(self.task.target_velocity))
        reward = task_reward - ctrl_cost
        info["x_velocity"] = x_velocity
        info["reward_task"] = float(task_reward)
        info["reward_ctrl"] = float(-ctrl_cost)
        return float(reward)

    def _ant_reward(self, action, info, xy_before, xy_after, terminated):
        dt = max(self._dt(), 1e-8)
        velocity = (xy_after - xy_before) / dt
        if str(getattr(self.task, "ant_dir_mode", "x_axis")) == "x_axis":
            forward_reward = float(self.task.direction) * float(velocity[0])
        else:
            direction = np.array([np.cos(self.task.direction_angle), np.sin(self.task.direction_angle)], dtype=np.float64)
            forward_reward = float(np.dot(velocity, direction))

        ctrl_cost = float(getattr(self, "ant_ctrl_cost_weight", 0.5)) * float(np.square(action).sum())
        contact_cost = 0.0
        data = getattr(self.env.unwrapped, "data", None)
        if data is not None and hasattr(data, "cfrc_ext"):
            cfrc = np.clip(np.asarray(data.cfrc_ext, dtype=np.float64), -1.0, 1.0)
            contact_cost = float(getattr(self, "ant_contact_cost_weight", 5e-4)) * float(np.square(cfrc).sum())
        elif "reward_contact" in info:
            # Gymnasium reports this as a negative reward term.
            contact_cost = max(0.0, -float(info.get("reward_contact", 0.0)))

        if "reward_survive" in info:
            healthy_reward = float(info["reward_survive"])
        elif "reward_healthy" in info:
            healthy_reward = float(info["reward_healthy"])
        else:
            healthy_reward = 0.0 if bool(terminated) else 1.0

        reward = forward_reward + healthy_reward - ctrl_cost - contact_cost
        info["x_velocity"] = float(velocity[0])
        info["y_velocity"] = float(velocity[1])
        info["reward_forward"] = forward_reward
        info["reward_ctrl"] = float(-ctrl_cost)
        info["reward_contact"] = float(-contact_cost)
        info["reward_survive"] = healthy_reward
        return float(reward)

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        # The public action may be in normalized coordinates. Compute the
        # physical MuJoCo action too, because the classic reward definitions
        # charge control cost on the action actually passed to MuJoCo.
        physical_action = action
        cur = self.env
        for _ in range(20):
            if isinstance(cur, MujocoNormalizedActionWrapper):
                physical_action = cur.action(action)
                break
            cur = getattr(cur, "env", None)
            if cur is None:
                break
        xy_before = self._xy_position()
        out = self.env.step(action)
        xy_after = self._xy_position()

        if isinstance(out, tuple) and len(out) == 5:
            obs, _base_reward, terminated, truncated, info = out
        elif isinstance(out, tuple) and len(out) == 4:
            obs, _base_reward, done, info = out
            terminated = bool(done)
            truncated = False
        else:
            raise RuntimeError(f"Unexpected step return format: {type(out)} / {out}")

        info = dict(info or {})
        if self.task.task_kind in ("half_cheetah_dir", "half_cheetah_vel"):
            reward = self._half_cheetah_reward(physical_action, info, xy_before, xy_after)
        elif self.task.task_kind == "ant_dir":
            reward = self._ant_reward(physical_action, info, xy_before, xy_after, terminated)
        else:
            raise RuntimeError(f"Unknown MuJoCo task kind {self.task.task_kind}")

        info.update(self._task_info())
        try:
            info.update(get_mujoco_instability_info(self.env))
        except Exception:
            pass
        return obs, reward, terminated, truncated, info

    def render(self):
        if getattr(self, "_delegate", None) is not None:
            return self._delegate.render()
        return self.env.render()

    def close(self):
        if getattr(self, "_delegate", None) is not None:
            return self._delegate.close()
        if self.env is not None:
            self.env.close()
            self.env = None

class MetaWorldTaskSamplerEnv(gym.Env):
    """A single env that samples Meta-World task classes/variations like ECET.

    It can switch between ML10/ML45 classes because those tasks share spaces.
    For MuJoCo meta-RL tasks this class delegates to MujocoTaskSamplerEnv but
    keeps the same public attributes (env_name, task, env, env_names, etc.).
    """
    metadata = {"render_modes": []}

    def __init__(self, classes, tasks, seed=None, mask_goal=True, render_kwargs=None):
        super().__init__()
        if _is_mujoco_task_list(list(tasks)):
            self._delegate = MujocoTaskSamplerEnv(classes, tasks, seed=seed, mask_goal=mask_goal, render_kwargs=render_kwargs)
            self.action_space = self._delegate.action_space
            self.observation_space = self._delegate.observation_space
            return

        self._delegate = None
        self.classes = dict(classes)
        self.tasks = list(tasks)
        self.tasks_by_env = {}
        for task in self.tasks:
            self.tasks_by_env.setdefault(task.env_name, []).append(task)
        self.env_names = list(self.classes.keys())
        self.rng = np.random.default_rng(seed)
        self.mask_goal = mask_goal
        self.render_kwargs = render_kwargs or {}
        self.env_name = None
        self.env = None
        self.sample_new_task()
        self.action_space = self.env.action_space
        self.observation_space = self.env.observation_space

    def __getattr__(self, name):
        """Proxy MuJoCo delegate attributes.

        Several baseline trainers read env.env_name after sampling a MuJoCo
        task. The original MetaWorld wrapper path stores that attribute on this
        object, but the MuJoCo path stores it on the delegate. Proxying keeps
        both paths API-compatible.
        """
        delegate = self.__dict__.get("_delegate", None)
        if delegate is not None and hasattr(delegate, name):
            return getattr(delegate, name)
        raise AttributeError(f"{type(self).__name__!s} object has no attribute {name!r}")

    def _make_env(self, env_name):
        env_cls = self.classes[env_name]
        env = env_cls(**self.render_kwargs)
        if self.mask_goal:
            env = GoalMaskedEnv(env)
        return env

    def sample_new_task(self, env_name=None):
        if getattr(self, "_delegate", None) is not None:
            return self._delegate.sample_new_task(env_name=env_name)
        # If env_name is provided, sample only a variation from that class.
        # If env_name is None, sample class uniformly at random.
        if env_name is None:
            env_idx = int(self.rng.integers(len(self.env_names)))
            env_name = self.env_names[env_idx]
        else:
            if env_name not in self.classes:
                raise ValueError(f"Unknown env_name {env_name}. Available: {self.env_names}")

        task_list = self.tasks_by_env[env_name]
        task_idx = int(self.rng.integers(len(task_list)))
        task = task_list[task_idx]

        if self.env is None or self.env_name != env_name:
            if self.env is not None:
                self.env.close()
            self.env = self._make_env(env_name)
            self.env_name = env_name

        self.env.unwrapped.set_task(task)
        return env_name

    def reset(self, **kwargs):
        if getattr(self, "_delegate", None) is not None:
            return self._delegate.reset(**kwargs)
        out = self.env.reset(**kwargs)

        if isinstance(out, tuple) and len(out) == 2:
            obs, info = out
        else:
            obs, info = out, {}

        return obs, info

    def step(self, action):
        if getattr(self, "_delegate", None) is not None:
            return self._delegate.step(action)
        out = self.env.step(action)

        if isinstance(out, tuple) and len(out) == 5:
            obs, reward, terminated, truncated, info = out
        elif isinstance(out, tuple) and len(out) == 4:
            obs, reward, done, info = out
            terminated = bool(done)
            truncated = False
        else:
            raise RuntimeError(f"Unexpected step return format: {type(out)} / {out}")

        # Attach MuJoCo qacc/qvel diagnostics to info so both SyncVectorEnv and
        # subprocess workers can report physics explosions back to the trainer.
        info = dict(info or {})
        try:
            info.update(get_mujoco_instability_info(self.env))
        except Exception:
            pass
        return obs, reward, terminated, truncated, info

    def render(self):
        if getattr(self, "_delegate", None) is not None:
            return self._delegate.render()
        return self.env.render()

    def close(self):
        if getattr(self, "_delegate", None) is not None:
            return self._delegate.close()
        if self.env is not None:
            self.env.close()


class RunningMeanStd:
    def __init__(self, shape=()):
        self.mean = np.zeros(shape, dtype=np.float32)
        self.var = np.ones(shape, dtype=np.float32)
        self.count = 1e-4

    def update(self, x):
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        self.mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        self.var = M2 / tot_count
        self.count = tot_count

    def normalize(self, x):
        return (x - self.mean) / np.sqrt(self.var + 1e-8)


class RewardNormalizer:
    def __init__(self, gamma=0.99):
        self.gamma = gamma
        self.return_rms = RunningMeanStd(shape=())
        self.returns = None

    def normalize(self, rewards, dones):
        if self.returns is None or self.returns.shape != rewards.shape:
            self.returns = np.zeros_like(rewards, dtype=np.float32)
        self.returns = self.returns * self.gamma + rewards
        self.return_rms.update(self.returns)
        self.returns = self.returns * (1.0 - dones)
        return rewards / np.sqrt(self.return_rms.var + 1e-8)

    def normalize_masked(self, rewards, dones, valid_mask):
        """Normalize rewards while ignoring invalid envs entirely.

        Invalid rewards do not update return_rms, do not update running returns,
        and are returned as zero. This is used when a MuJoCo QACC/QVEL blow-up
        happens after env.step(...): the bad transition should not poison reward
        normalization or PPO targets.
        """
        rewards = np.asarray(rewards, dtype=np.float32)
        dones = np.asarray(dones, dtype=np.float32)
        valid_mask = np.asarray(valid_mask, dtype=bool)

        if rewards.ndim != 1:
            raise ValueError(f"RewardNormalizer expects rewards shape (B,), got {rewards.shape}")
        if dones.shape != rewards.shape:
            raise ValueError(f"dones shape {dones.shape} must match rewards shape {rewards.shape}")
        if valid_mask.shape != rewards.shape:
            raise ValueError(f"valid_mask shape {valid_mask.shape} must match rewards shape {rewards.shape}")

        if self.returns is None or self.returns.shape != rewards.shape:
            self.returns = np.zeros_like(rewards, dtype=np.float32)

        candidate_returns = self.returns * self.gamma + rewards
        if valid_mask.any():
            self.return_rms.update(candidate_returns[valid_mask])

        # Keep invalid envs from carrying corrupted return state forward.
        self.returns[valid_mask] = candidate_returns[valid_mask] * (1.0 - dones[valid_mask])
        self.returns[~valid_mask] = 0.0

        normalized = np.zeros_like(rewards, dtype=np.float32)
        if valid_mask.any():
            normalized[valid_mask] = rewards[valid_mask] / np.sqrt(self.return_rms.var + 1e-8)
        return normalized



class ClassRewardNormalizer:
    """One RewardNormalizer per task class for PPO reward targets.

    This is intended for multi-task settings such as ML10/ML45 where reward
    distributions can differ across task classes. The task labels are used only
    to normalize the scalar training rewards before GAE; they are not fed to the
    policy or TTT input.
    """

    def __init__(self, gamma=0.99):
        self.gamma = gamma
        self.normalizers = {}

    def normalize(self, rewards, dones, task_classes):
        rewards = np.asarray(rewards, dtype=np.float32)
        dones = np.asarray(dones, dtype=np.float32)
        task_classes = np.asarray(task_classes, dtype=object)

        if rewards.ndim != 1:
            raise ValueError(f"ClassRewardNormalizer expects rewards shape (B,), got {rewards.shape}")
        if dones.shape != rewards.shape:
            raise ValueError(f"dones shape {dones.shape} must match rewards shape {rewards.shape}")
        if task_classes.shape[0] != rewards.shape[0]:
            raise ValueError(
                f"task_classes length {task_classes.shape[0]} must match rewards length {rewards.shape[0]}"
            )

        normalized = np.zeros_like(rewards, dtype=np.float32)
        for cls in sorted(set(task_classes.tolist())):
            mask = task_classes == cls
            key = str(cls)
            if key not in self.normalizers:
                self.normalizers[key] = RewardNormalizer(gamma=self.gamma)
            normalized[mask] = self.normalizers[key].normalize(rewards[mask], dones[mask])
        return normalized

    def normalize_masked(self, rewards, dones, task_classes, valid_mask):
        """Class-wise reward normalization that fully ignores invalid envs."""
        rewards = np.asarray(rewards, dtype=np.float32)
        dones = np.asarray(dones, dtype=np.float32)
        task_classes = np.asarray(task_classes, dtype=object)
        valid_mask = np.asarray(valid_mask, dtype=bool)

        if rewards.ndim != 1:
            raise ValueError(f"ClassRewardNormalizer expects rewards shape (B,), got {rewards.shape}")
        if dones.shape != rewards.shape:
            raise ValueError(f"dones shape {dones.shape} must match rewards shape {rewards.shape}")
        if valid_mask.shape != rewards.shape:
            raise ValueError(f"valid_mask shape {valid_mask.shape} must match rewards shape {rewards.shape}")
        if task_classes.shape[0] != rewards.shape[0]:
            raise ValueError(
                f"task_classes length {task_classes.shape[0]} must match rewards length {rewards.shape[0]}"
            )

        normalized = np.zeros_like(rewards, dtype=np.float32)
        for cls in sorted(set(task_classes.tolist())):
            mask = task_classes == cls
            key = str(cls)
            if key not in self.normalizers:
                self.normalizers[key] = RewardNormalizer(gamma=self.gamma)
            normalized[mask] = self.normalizers[key].normalize_masked(
                rewards[mask],
                dones[mask],
                valid_mask[mask],
            )
        return normalized



def get_agent_input(obs, prev_action, prev_reward, prev_done, agent_mode):
    if obs.ndim == 1:
        obs = obs[np.newaxis, :]
        prev_action = prev_action[np.newaxis, :]
        prev_reward = np.array([[prev_reward]], dtype=np.float32)
        prev_done = np.array([[prev_done]], dtype=np.float32)
    if agent_mode == "agent_v1":
        return obs.astype(np.float32)
    if agent_mode == "agent_v2":
        return np.concatenate([obs, prev_action, prev_reward], axis=-1).astype(np.float32)
    if agent_mode == "agent_rl2":
        return np.concatenate([obs, prev_action, prev_reward, prev_done], axis=-1).astype(np.float32)
    raise ValueError(f"Unknown agent mode: {agent_mode}")


def get_success_array(info, num_envs):
    successes = info.get("success", info.get("_success", np.zeros(num_envs, dtype=bool)))
    if isinstance(successes, list):
        successes = np.array(successes)
    if np.isscalar(successes):
        successes = np.full(num_envs, bool(successes))
    return successes.astype(bool)


def _vector_info_array(info, key, num_envs, default):
    value = info.get(key, info.get("_" + key, default))
    if isinstance(value, list):
        value = np.asarray(value)
    if np.isscalar(value):
        value = np.full(num_envs, value)
    value = np.asarray(value)
    if value.shape == ():
        value = np.full(num_envs, value.item())
    if value.shape[0] != num_envs:
        value = np.resize(value, num_envs)
    return value


def get_qacc_bad_array(info, num_envs, qacc_threshold=1e6, qvel_threshold=1e5):
    """Return per-env MuJoCo instability flags from vectorized info.

    A trajectory is considered bad if qacc or qvel is non-finite, or if the
    max absolute qacc/qvel exceeds the requested thresholds.
    """
    qacc = _vector_info_array(info, "qacc_max_abs", num_envs, np.nan).astype(np.float64)
    qvel = _vector_info_array(info, "qvel_max_abs", num_envs, np.nan).astype(np.float64)
    qacc_nonfinite = _vector_info_array(info, "qacc_nonfinite", num_envs, False).astype(bool)
    qvel_nonfinite = _vector_info_array(info, "qvel_nonfinite", num_envs, False).astype(bool)
    qacc_argmax = _vector_info_array(info, "qacc_argmax", num_envs, -1).astype(np.int64)

    bad = qacc_nonfinite | qvel_nonfinite
    bad |= np.isfinite(qacc) & (qacc > float(qacc_threshold))
    bad |= np.isfinite(qvel) & (qvel > float(qvel_threshold))
    bad |= ~np.isfinite(qacc) & ~np.isnan(qacc)
    bad |= ~np.isfinite(qvel) & ~np.isnan(qvel)
    return bad.astype(bool), qacc, qacc_argmax



def tanh_squashed_log_prob(mean, log_std, raw_action, eps=1e-6, action_scale=1.0):
    """Log probability of action_scale * tanh(raw_action).

    raw_action is the pre-tanh sample from Normal(mean, std).
    The constant action_scale term is included for the exact transformed
    density. It cancels in PPO ratios when action_scale is fixed, but keeping
    it here makes rollout and update log-probs consistent.
    """
    std = log_std.exp()
    dist = torch.distributions.Normal(mean, std)
    squashed = torch.tanh(raw_action)
    log_prob = dist.log_prob(raw_action)
    scale = float(action_scale)
    if scale <= 0.0:
        raise ValueError("action_scale must be > 0")
    correction = torch.log(scale * (1.0 - squashed.pow(2)) + eps)
    log_prob = log_prob - correction
    return log_prob.sum(dim=-1)


def sample_tanh_squashed_action(mean, log_std, eps=1e-6, action_scale=1.0):
    """Sample a tanh-squashed Gaussian action.

    Returns:
        env_action: bounded action in [-action_scale, action_scale]
        log_prob: corrected log probability of env_action
        raw_action: pre-tanh action to store for PPO log-prob recomputation
    """
    std = log_std.exp()
    dist = torch.distributions.Normal(mean, std)
    raw_action = dist.sample()
    scale = float(action_scale)
    if scale <= 0.0:
        raise ValueError("action_scale must be > 0")
    env_action = scale * torch.tanh(raw_action)
    log_prob = tanh_squashed_log_prob(
        mean,
        log_std,
        raw_action,
        eps=eps,
        action_scale=scale,
    )
    return env_action, log_prob, raw_action


def compute_gae(rewards, values, dones, next_value, gamma, gae_lambda):
    """GAE over flattened trial time.

    rewards/values/dones: (B, E, T)
    next_value: (B,), typically zeros when collecting complete trials.
    """
    B, E, T = rewards.shape
    R = rewards.reshape(B, E * T)
    V = values.reshape(B, E * T)
    D = dones.reshape(B, E * T)
    advantages = torch.zeros_like(R)
    lastgaelam = torch.zeros(B, device=R.device)
    for t in reversed(range(E * T)):
        if t == E * T - 1:
            nextvalues = next_value
        else:
            nextvalues = V[:, t + 1]
        nextnonterminal = 1.0 - D[:, t]
        delta = R[:, t] + gamma * nextvalues * nextnonterminal - V[:, t]
        lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam
        advantages[:, t] = lastgaelam
    returns = advantages + V
    return advantages.reshape(B, E, T), returns.reshape(B, E, T)




def _select_time(x, positions):
    """Select the same time positions for every env in a minibatch."""
    return x[:, positions]


def _sequence_loss_terms(
    mean_sel,
    log_std_sel,
    values_sel,
    actions_sel,
    old_log_probs_sel,
    adv_sel,
    returns_sel,
    args,
):
    """Return PPO loss terms for one already-selected sequence batch."""
    action_dim = mean_sel.shape[-1]
    mean_flat = mean_sel.reshape(-1, action_dim)
    log_std_flat = log_std_sel.reshape(-1, action_dim)
    actions_flat = actions_sel.reshape(-1, action_dim)
    dist = torch.distributions.Normal(mean_flat, log_std_flat.exp())
    if getattr(args, "squash_actions", False):
        new_log_probs = tanh_squashed_log_prob(
            mean_flat,
            log_std_flat,
            actions_flat,
            eps=getattr(args, "squash_logprob_eps", 1e-6),
            action_scale=getattr(args, "action_scale", 1.0),
        )
        # Differential entropy of the base Gaussian is used as the entropy bonus
        # for a cheap, stable exploration diagnostic/regularizer.
        entropy = dist.entropy().sum(dim=-1).mean()
    else:
        new_log_probs = dist.log_prob(actions_flat).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1).mean()

    old_log_probs_flat = old_log_probs_sel.reshape(-1)
    adv_flat = adv_sel.reshape(-1)
    returns_flat = returns_sel.reshape(-1)
    values_flat = values_sel.reshape(-1)

    ratio = (new_log_probs - old_log_probs_flat).exp()
    surr1 = ratio * adv_flat
    surr2 = torch.clamp(ratio, 1.0 - args.clip_epsilon, 1.0 + args.clip_epsilon) * adv_flat
    policy_loss = -torch.min(surr1, surr2).mean()
    value_loss = nn.functional.mse_loss(values_flat, returns_flat)
    loss = policy_loss + args.vf_coef * value_loss - args.ent_coef * entropy
    return loss, policy_loss, value_loss, entropy


def _grad_norm_from_loss(loss, params):
    """Compute unclipped gradient norm for a diagnostic loss without mutating .grad."""
    grads = torch.autograd.grad(
        loss,
        params,
        retain_graph=True,
        allow_unused=True,
    )
    total_sq = loss.new_tensor(0.0)
    for grad in grads:
        if grad is None:
            continue
        total_sq = total_sq + grad.detach().pow(2).sum()
    return torch.sqrt(total_sq).item()


def _ppo_step_from_sequences(
    model,
    optimizer,
    mean,
    log_std,
    values,
    actions,
    old_log_probs,
    adv,
    returns,
    positions,
    args,
    task_ids=None,
    class_diagnostics=None,
):
    """Compute one PPO step on selected positions from already-forwarded sequences.

    If task_ids and class_diagnostics are provided, also record per-class PPO
    losses and per-class unclipped gradient norms for this optimizer step.
    These diagnostics do not change the actual PPO update.
    """
    if positions is None:
        mean_sel = mean
        log_std_sel = log_std
        values_sel = values
        actions_sel = actions
        old_log_probs_sel = old_log_probs
        adv_sel = adv
        returns_sel = returns
    else:
        mean_sel = _select_time(mean, positions)
        log_std_sel = _select_time(log_std, positions)
        values_sel = _select_time(values, positions)
        actions_sel = _select_time(actions, positions)
        old_log_probs_sel = _select_time(old_log_probs, positions)
        adv_sel = _select_time(adv, positions)
        returns_sel = _select_time(returns, positions)

    loss, policy_loss, value_loss, entropy = _sequence_loss_terms(
        mean_sel,
        log_std_sel,
        values_sel,
        actions_sel,
        old_log_probs_sel,
        adv_sel,
        returns_sel,
        args,
    )

    if task_ids is not None and class_diagnostics is not None:
        params = [p for p in model.parameters() if p.requires_grad]
        task_ids = task_ids.to(device=mean_sel.device, dtype=torch.long)
        if task_ids.ndim != 1 or task_ids.shape[0] != mean_sel.shape[0]:
            raise ValueError(
                f"task_ids must have shape (batch_envs,), got {tuple(task_ids.shape)} "
                f"for sequence batch shape {tuple(mean_sel.shape)}"
            )
        for task_id in torch.unique(task_ids):
            env_mask = task_ids == task_id
            if not env_mask.any():
                continue
            cls_loss, cls_policy_loss, cls_value_loss, cls_entropy = _sequence_loss_terms(
                mean_sel[env_mask],
                log_std_sel[env_mask],
                values_sel[env_mask],
                actions_sel[env_mask],
                old_log_probs_sel[env_mask],
                adv_sel[env_mask],
                returns_sel[env_mask],
                args,
            )
            cls_grad_norm = _grad_norm_from_loss(cls_loss, params)
            class_diagnostics.append(
                {
                    "task_id": int(task_id.item()),
                    "num_envs": int(env_mask.sum().item()),
                    "num_samples": int(env_mask.sum().item() * adv_sel.shape[1]),
                    "loss": float(cls_loss.detach().item()),
                    "policy_loss": float(cls_policy_loss.detach().item()),
                    "value_loss": float(cls_value_loss.detach().item()),
                    "entropy": float(cls_entropy.detach().item()),
                    "grad_norm": float(cls_grad_norm),
                }
            )

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
    optimizer.step()

    return loss.item(), policy_loss.item(), value_loss.item(), entropy.item(), float(grad_norm)


def _concat_episode_prefix(x, env_idx, ep_idx, step_end):
    """Return (mb_envs, ep_idx*T + step_end, ...) for episodes before ep plus current prefix."""
    parts = []
    if ep_idx > 0:
        mb = x[env_idx].shape[0]
        trailing_shape = x.shape[3:]
        parts.append(x[env_idx, :ep_idx].reshape(mb, ep_idx * x.shape[2], *trailing_shape))
    parts.append(x[env_idx, ep_idx, :step_end])
    return torch.cat(parts, dim=1)


def _concat_episode_prefix_local(x, ep_idx, step_end):
    """Return (mb_envs, ep_idx*T + step_end, ...) from an already-selected env batch."""
    parts = []
    mb = x.shape[0]
    trailing_shape = x.shape[3:]
    if ep_idx > 0:
        parts.append(x[:, :ep_idx].reshape(mb, ep_idx * x.shape[2], *trailing_shape))
    parts.append(x[:, ep_idx, :step_end])
    return torch.cat(parts, dim=1)


def _sample_previous_episodes(ep_idx, sample_count, device, mode="uniform"):
    """Sample previous episode indices and return them in chronological order."""
    if sample_count is None or sample_count <= 0 or ep_idx <= 0:
        return None
    k = min(sample_count, ep_idx)
    mode = str(mode or "uniform")
    if mode == "last":
        sampled = torch.arange(ep_idx - k, ep_idx, device=device)
    elif mode == "uniform":
        sampled = torch.randperm(ep_idx, device=device)[:k].sort().values
    elif mode == "recent":
        weights = torch.arange(1, ep_idx + 1, device=device, dtype=torch.float32)
        sampled = torch.multinomial(weights, num_samples=k, replacement=False).sort().values
    else:
        raise ValueError("context_episode_sample_mode must be one of: uniform, recent, last")
    return [int(x.item()) for x in sampled]


def _unpack_ppo_rollouts(rollouts):
    """Unpack PPO rollout tuple with optional valid mask and task-class ids.

    Supported forms:
      6: (inputs, states, actions, old_log_probs, adv, returns)
      7: above + b_valid
      8: above + b_valid + b_task_ids
    """
    if len(rollouts) == 8:
        b_inputs, b_states, b_actions, b_old_log_probs, b_adv, b_returns, b_valid, b_task_ids = rollouts
    elif len(rollouts) == 7:
        b_inputs, b_states, b_actions, b_old_log_probs, b_adv, b_returns, b_valid = rollouts
        b_task_ids = None
    elif len(rollouts) == 6:
        b_inputs, b_states, b_actions, b_old_log_probs, b_adv, b_returns = rollouts
        b_valid = torch.ones_like(b_adv)
        b_task_ids = None
    else:
        raise ValueError(f"Expected PPO rollouts tuple length 6, 7, or 8, got {len(rollouts)}")
    return b_inputs, b_states, b_actions, b_old_log_probs, b_adv, b_returns, b_valid, b_task_ids


def _normalize_advantages_tensor(b_adv, b_valid, b_task_ids=None, by_class=False, device=None):
    """Normalize an advantage tensor over valid positions."""
    valid = b_valid > 0.0
    if not valid.any():
        return b_adv

    if not by_class:
        adv_mean = b_adv[valid].mean()
        adv_std = b_adv[valid].std(unbiased=False)
        return (b_adv - adv_mean) / (adv_std + 1e-8)

    if b_task_ids is None:
        raise ValueError(
            "Per-class advantage normalization requires task class ids in the PPO rollout tuple."
        )
    if not torch.is_tensor(b_task_ids):
        b_task_ids = torch.as_tensor(b_task_ids, device=device, dtype=torch.long)
    else:
        b_task_ids = b_task_ids.to(device=device, dtype=torch.long)
    if b_task_ids.ndim != 1 or b_task_ids.shape[0] != b_adv.shape[0]:
        raise ValueError(
            f"b_task_ids must have shape (B,), got {tuple(b_task_ids.shape)} for b_adv shape {tuple(b_adv.shape)}"
        )

    b_adv_norm = b_adv.clone()
    for task_id in torch.unique(b_task_ids):
        env_mask = b_task_ids == task_id
        class_mask = valid & env_mask[:, None, None]
        if not class_mask.any():
            continue
        class_adv = b_adv[class_mask]
        class_mean = class_adv.mean()
        class_std = class_adv.std(unbiased=False)
        b_adv_norm[class_mask] = (b_adv[class_mask] - class_mean) / (class_std + 1e-8)
    return b_adv_norm



def _summarize_class_diagnostics(records):
    """Aggregate per-step per-class PPO diagnostics over one PPO update."""
    if not records:
        return []
    by_task = {}
    for row in records:
        task_id = int(row["task_id"])
        by_task.setdefault(task_id, []).append(row)

    summaries = []
    for task_id, rows in sorted(by_task.items()):
        total_samples = sum(max(1, int(r.get("num_samples", 1))) for r in rows)

        def weighted_mean(key):
            return sum(float(r[key]) * max(1, int(r.get("num_samples", 1))) for r in rows) / max(1, total_samples)

        grad_norms = [float(r["grad_norm"]) for r in rows]
        summaries.append(
            {
                "task_id": task_id,
                "num_records": len(rows),
                "num_samples": int(total_samples),
                "loss": weighted_mean("loss"),
                "policy_loss": weighted_mean("policy_loss"),
                "value_loss": weighted_mean("value_loss"),
                "entropy": weighted_mean("entropy"),
                "grad_norm_mean": sum(grad_norms) / max(1, len(grad_norms)),
                "grad_norm_max": max(grad_norms),
            }
        )
    return summaries


def _train_ppo_sequential(model, optimizer, rollouts, args, device):
    """Chronological chunk PPO update.

    This is the only PPO update path. For each ordered chunk, it forwards only
    the causal prefix needed for that chunk: previous complete episodes plus the
    current episode prefix. The loss is computed only on the current chunk.
    """
    b_inputs, b_states, b_actions, b_old_log_probs, b_adv, b_returns, b_valid, b_task_ids = _unpack_ppo_rollouts(rollouts)
    b_adv = _normalize_advantages_tensor(
        b_adv,
        b_valid,
        b_task_ids=b_task_ids,
        by_class=getattr(args, "normalize_advantage_by_class", False),
        device=device,
    )

    num_envs, num_eps, ep_len = b_adv.shape
    mb_envs = getattr(args, "ppo_minibatch_envs", 0) or num_envs
    mb_envs = min(mb_envs, num_envs)
    mb_steps = getattr(args, "ppo_minibatch_steps", 0) or ep_len
    mb_steps = min(mb_steps, ep_len)
    context_sample = getattr(args, "ppo_context_episode_sample", 0)

    total_policy_loss = 0.0
    total_value_loss = 0.0
    total_entropy = 0.0
    total_loss = 0.0
    total_minibatches = 0
    last_norm = 0.0
    log_class_diagnostics = bool(getattr(args, "log_ppo_class_diagnostics", False))
    class_diagnostics = [] if log_class_diagnostics else None

    for _ in range(args.ppo_epochs):
        env_perm = torch.randperm(num_envs, device=device)
        for start_idx in range(0, num_envs, mb_envs):
            env_idx = env_perm[start_idx : start_idx + mb_envs]
            b_adv_mb = b_adv[env_idx]
            mb_task_ids = b_task_ids[env_idx] if b_task_ids is not None else None

            for ep_idx in range(num_eps):
                for step_start in range(0, ep_len, mb_steps):
                    step_end = min(step_start + mb_steps, ep_len)
                    context_indices = _sample_previous_episodes(
                        ep_idx,
                        context_sample,
                        device,
                        mode=getattr(args, "context_episode_sample_mode", "uniform"),
                    )

                    outputs = model.forward_prefix_flat(
                        b_inputs[env_idx],
                        b_states[env_idx],
                        last_episode=ep_idx,
                        last_step=step_end - 1,
                        context_episode_indices=context_indices,
                        return_dict=True,
                    )
                    mean, log_std = outputs.policy
                    values = outputs.value

                    if context_indices is None:
                        actions_seq = _concat_episode_prefix(b_actions, env_idx, ep_idx, step_end)
                        old_seq = _concat_episode_prefix(b_old_log_probs[..., None], env_idx, ep_idx, step_end).squeeze(-1)
                        adv_seq = _concat_episode_prefix_local(b_adv_mb[..., None], ep_idx, step_end).squeeze(-1)
                        returns_seq = _concat_episode_prefix(b_returns[..., None], env_idx, ep_idx, step_end).squeeze(-1)
                        pos = torch.arange(ep_idx * ep_len + step_start, ep_idx * ep_len + step_end, device=device)
                    else:
                        actions_seq = b_actions[env_idx, ep_idx, :step_end]
                        old_seq = b_old_log_probs[env_idx, ep_idx, :step_end]
                        adv_seq = b_adv_mb[:, ep_idx, :step_end]
                        returns_seq = b_returns[env_idx, ep_idx, :step_end]
                        pos = torch.arange(step_start, step_end, device=device)

                    loss, p_loss, v_loss, ent, last_norm = _ppo_step_from_sequences(
                        model,
                        optimizer,
                        mean,
                        log_std,
                        values,
                        actions_seq,
                        old_seq,
                        adv_seq,
                        returns_seq,
                        pos,
                        args,
                        task_ids=mb_task_ids if log_class_diagnostics else None,
                        class_diagnostics=class_diagnostics,
                    )

                    total_policy_loss += p_loss
                    total_value_loss += v_loss
                    total_entropy += ent
                    total_loss += loss
                    total_minibatches += 1

    denom = max(1, total_minibatches)
    class_diag_summary = _summarize_class_diagnostics(class_diagnostics or [])
    print(
        f"PPO Update -> mode=sequential scope=chunk | "
        f"Grad Norm: {float(last_norm):.2f} | optimizer_steps={total_minibatches}"
    )
    return (
        total_loss / denom,
        total_policy_loss / denom,
        total_value_loss / denom,
        total_entropy / denom,
        class_diag_summary,
    )


def train_ppo(model, optimizer, rollouts, args, device):
    return _train_ppo_sequential(model, optimizer, rollouts, args, device)
