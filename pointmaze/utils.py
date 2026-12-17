# ---- quiet third-party startup noise (must run before JAX/Brax imports) ----
import os

# By default, keep the small Brax/MJX PointMaze physics on CPU.
# This avoids JAX CUDA plugin/fork warnings and is usually faster for this
# PyTorch-driven step-by-step training loop. Override with, e.g.:
#   POINTMAZE_JAX_PLATFORM=gpu python train.py ...
_pointmaze_jax_platform = os.environ.get("POINTMAZE_JAX_PLATFORM")
if _pointmaze_jax_platform:
    os.environ["JAX_PLATFORMS"] = _pointmaze_jax_platform
else:
    os.environ.setdefault("JAX_PLATFORMS", "cpu")

# Reduce XLA/TensorFlow-style C++ backend logs.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import warnings
import logging
import multiprocessing as mp
import traceback

# Hide the Brax deprecation warning.  Some Brax versions misspell
# "pipelines" as "piplines", so match only the stable part.
warnings.filterwarnings(
    "ignore",
    message=r".*Brax System.*",
    category=UserWarning,
)

# Also reduce noisy JAX backend/plugin logger output.
logging.getLogger("jax").setLevel(logging.CRITICAL)
logging.getLogger("jax._src.xla_bridge").setLevel(logging.CRITICAL)
try:
    from absl import logging as absl_logging
    absl_logging.set_verbosity(absl_logging.ERROR)
except Exception:
    pass
# -------------------------------------------------------------------------
import contextlib
import json

import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym
from dataclasses import dataclass

# PointMaze defaults to a lightweight NumPy backend.  This avoids the JAX/Brax/MJX
# CPU JIT memory issue seen as:
#   LLVM compilation error: Cannot allocate memory
#   Failed to materialize symbols ... reduce-window.*_kernel
# The MJX backend is still available with --pointmaze_backend mjx, but it is
# imported lazily only when requested so ordinary PointMaze runs do not import
# Brax/MuJoCo-Warp and do not print optional "warp" import warnings.
_quiet_imports = os.environ.get("POINTMAZE_QUIET_IMPORTS", "1").lower() not in {"0", "false", "no"}
_POINTMAZE_IMPORT_ERROR = None
jax = None
jp = None
PointMaze = None


def _ensure_pointmaze_mjx_import():
    global jax, jp, PointMaze, _POINTMAZE_IMPORT_ERROR
    if PointMaze is not None and jax is not None and jp is not None:
        return
    try:
        if _quiet_imports:
            with open(os.devnull, "w") as _devnull:
                with contextlib.redirect_stdout(_devnull), contextlib.redirect_stderr(_devnull):
                    import jax as _jax
                    from jax import numpy as _jp
                    from point_maze_physics import PointMaze as _PointMaze
        else:
            import jax as _jax
            from jax import numpy as _jp
            from point_maze_physics import PointMaze as _PointMaze
        jax = _jax
        jp = _jp
        PointMaze = _PointMaze
        _POINTMAZE_IMPORT_ERROR = None
    except Exception as exc:  # Allows Meta-World / NumPy PointMaze runs without JAX/Brax installed.
        _POINTMAZE_IMPORT_ERROR = exc
        jax = None
        jp = None
        PointMaze = None
        raise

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


class MetaWorldTaskSamplerEnv(gym.Env):
    """A single env that samples Meta-World task classes/variations like ECET.

    It can switch between ML10/ML45 classes because those tasks share spaces.
    """
    metadata = {"render_modes": []}

    def __init__(self, classes, tasks, seed=None, mask_goal=True, render_kwargs=None):
        super().__init__()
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

    def _make_env(self, env_name):
        env_cls = self.classes[env_name]
        env = env_cls(**self.render_kwargs)
        if self.mask_goal:
            env = GoalMaskedEnv(env)
        return env

    def sample_new_task(self, env_name=None):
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
        out = self.env.reset(**kwargs)

        if isinstance(out, tuple) and len(out) == 2:
            obs, info = out
        else:
            obs, info = out, {}

        return obs, info

    def step(self, action):
        out = self.env.step(action)

        if isinstance(out, tuple) and len(out) == 5:
            return out

        if isinstance(out, tuple) and len(out) == 4:
            obs, reward, done, info = out
            terminated = bool(done)
            truncated = False
            return obs, reward, terminated, truncated, info

        raise RuntimeError(f"Unexpected step return format: {type(out)} / {out}")

    def render(self):
        return self.env.render()

    def close(self):
        if self.env is not None:
            self.env.close()

POINTMAZE_TASK_SETS = {"POINTMAZE", "POINTMAZE_POS", "POINTMAZE_WALLS"}


def is_pointmaze_task_set(task_set):
    return str(task_set).upper() in POINTMAZE_TASK_SETS


@dataclass(frozen=True)
class PointMazeTask:
    """Finite PointMaze variation used by the meta-RL sampler."""

    task_id: int
    env_name: str
    split: str
    layout_name: str
    layout: tuple
    start_cell: tuple
    goal_cell: tuple
    is_pointmaze_task: bool = True


def _as_layout(rows):
    layout = tuple(tuple(int(c) for c in row) for row in rows)
    if not layout or len({len(r) for r in layout}) != 1:
        raise ValueError("PointMaze layouts must be non-empty rectangles.")
    return layout


# Fixed-layout task set. This is ML1-like: one hand-designed maze, finite
# train/test start-goal variations.
POINTMAZE_POSITION_LAYOUTS = {
    "rooms9": _as_layout(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 0, 0, 0, 1, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 1, 0, 0, 0, 1],
            [1, 1, 0, 1, 1, 1, 0, 1, 1],
            [1, 0, 0, 0, 1, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 1, 0, 0, 0, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
        ]
    ),
    "open9": _as_layout(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
        ]
    ),
    "cross9": _as_layout(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 0, 0, 0, 1, 0, 0, 0, 1],
            [1, 0, 0, 0, 1, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 1, 1, 1, 0, 1, 1, 1, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 1, 0, 0, 0, 1],
            [1, 0, 0, 0, 1, 0, 0, 0, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
        ]
    ),
}


# Hand-designed wall variants for the harder task set. These are deliberately
# structured layouts (rooms, bottlenecks, ladders, corridors), not random wall
# points.
POINTMAZE_WALL_LAYOUTS = {
    "four_rooms_a": POINTMAZE_POSITION_LAYOUTS["rooms9"],
    "four_rooms_b": _as_layout(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 0, 0, 0, 1, 0, 0, 0, 1],
            [1, 0, 0, 0, 1, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 1, 1, 0, 1, 0, 1, 1, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 1, 0, 0, 0, 1],
            [1, 0, 0, 0, 1, 0, 0, 0, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
        ]
    ),
    "bottleneck_a": _as_layout(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 0, 1, 1, 1, 0, 1, 0, 1],
            [1, 0, 0, 0, 1, 0, 1, 0, 1],
            [1, 1, 1, 0, 0, 0, 1, 0, 1],
            [1, 0, 0, 0, 1, 0, 1, 0, 1],
            [1, 0, 1, 1, 1, 0, 1, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
        ]
    ),
    "ladder_a": _as_layout(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 1, 1, 0, 1, 0, 1, 1, 1],
            [1, 0, 0, 0, 1, 0, 0, 0, 1],
            [1, 0, 1, 1, 1, 1, 1, 0, 1],
            [1, 0, 0, 0, 1, 0, 0, 0, 1],
            [1, 1, 1, 0, 1, 0, 1, 1, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
        ]
    ),
    "umaze_a": _as_layout(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 1, 1, 1, 1, 1, 0, 0, 1],
            [1, 1, 1, 1, 1, 1, 0, 0, 1],
            [1, 1, 1, 1, 1, 1, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
        ]
    ),
    "pillars_a": _as_layout(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 1, 1, 0, 1, 1, 1],
            [1, 0, 0, 1, 1, 0, 1, 1, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 1, 1, 0, 1, 1, 0, 0, 1],
            [1, 1, 1, 0, 1, 1, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
        ]
    ),
}


DEFAULT_POINTMAZE_WALL_TRAIN_LAYOUTS = (
    "four_rooms_a",
    "four_rooms_b",
    "bottleneck_a",
    "ladder_a",
    "umaze_a",
)
DEFAULT_POINTMAZE_WALL_TEST_LAYOUTS = ("pillars_a",)


def _parse_pointmaze_layout_list(value, default_names, available, arg_name):
    """Parse a comma-separated list of PointMaze wall layout names."""
    if value is None or str(value).strip() == "":
        names = list(default_names)
    else:
        raw = str(value).strip()
        if raw.lower() == "all":
            names = list(available)
        else:
            names = [x.strip() for x in raw.split(",") if x.strip()]
    if not names:
        raise ValueError(f"{arg_name} must contain at least one layout name.")
    unknown = [name for name in names if name not in available]
    if unknown:
        raise ValueError(
            f"Unknown layout(s) in {arg_name}: {unknown}. "
            f"Available: {sorted(available)}"
        )
    # Preserve order but remove duplicates.
    deduped = list(dict.fromkeys(names))
    return deduped


def _select_pointmaze_wall_layout_items(args):
    """Return disjoint train/test wall-layout class lists for POINTMAZE_WALLS."""
    available = POINTMAZE_WALL_LAYOUTS
    train_names = _parse_pointmaze_layout_list(
        getattr(args, "pointmaze_wall_train_layouts", None),
        DEFAULT_POINTMAZE_WALL_TRAIN_LAYOUTS,
        available,
        "--pointmaze_wall_train_layouts",
    )
    test_names = _parse_pointmaze_layout_list(
        getattr(args, "pointmaze_wall_test_layouts", None),
        DEFAULT_POINTMAZE_WALL_TEST_LAYOUTS,
        available,
        "--pointmaze_wall_test_layouts",
    )
    overlap = sorted(set(train_names).intersection(test_names))
    if overlap:
        raise ValueError(
            "POINTMAZE_WALLS train/test wall classes must be disjoint. "
            f"Overlapping layout(s): {overlap}"
        )
    return (
        [(name, available[name]) for name in train_names],
        [(name, available[name]) for name in test_names],
    )


class PointMazeSuite:
    """Small MetaWorld-like container with disjoint train/test task pools."""

    def __init__(self, train_tasks, test_tasks, task_set_name, plusplus=False):
        self.train_tasks = list(train_tasks)
        self.test_tasks = list(test_tasks)
        train_names = sorted({task.env_name for task in self.train_tasks})
        test_names = sorted({task.env_name for task in self.test_tasks})
        self.train_classes = {name: name for name in train_names}
        self.test_classes = {name: name for name in test_names}
        self.task_set_name = task_set_name
        self.plusplus = bool(plusplus)


def _free_cells(layout):
    return [(i, j) for i, row in enumerate(layout) for j, cell in enumerate(row) if int(cell) == 0]


def _cell_center(cell):
    i, j = cell
    return np.asarray([j + 0.5, i + 0.5], dtype=np.float32)


def _shortest_path_len(layout, start, goal):
    if start == goal:
        return 0
    h, w = len(layout), len(layout[0])
    q = [(start, 0)]
    seen = {start}
    head = 0
    while head < len(q):
        (i, j), d = q[head]
        head += 1
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ni, nj = i + di, j + dj
            if ni < 0 or ni >= h or nj < 0 or nj >= w:
                continue
            if layout[ni][nj] == 1 or (ni, nj) in seen:
                continue
            if (ni, nj) == goal:
                return d + 1
            seen.add((ni, nj))
            q.append(((ni, nj), d + 1))
    return None


ROOM_SEPARATED_POINTMAZE_LAYOUTS = {"rooms9", "four_rooms_a", "four_rooms_b", "cross9"}
HARD_MINLEN_POINTMAZE_LAYOUTS = {"bottleneck_a", "ladder_a", "umaze_a", "pillars_a"}


def _pointmaze_base_layout_name(layout_name):
    name = str(layout_name)
    if name.endswith("_2x"):
        name = name[:-3]
    return name


def _pointmaze_layout_min_path_len(layout_name, user_min_path_len):
    """Return the effective shortest-path threshold for a layout class.

    Room-style layouts use a separate-room constraint and at least path length
    5.  The harder bottleneck/ladder/U/pillars layouts always require at least
    path length 10.  A larger user-provided --pointmaze_min_path_len still wins.
    """
    base = _pointmaze_base_layout_name(layout_name)
    user_min_path_len = int(user_min_path_len)
    if base in HARD_MINLEN_POINTMAZE_LAYOUTS:
        return max(user_min_path_len, 10)
    if base in ROOM_SEPARATED_POINTMAZE_LAYOUTS:
        return max(user_min_path_len, 5)
    return user_min_path_len


def _pointmaze_room_label(layout_name, cell):
    """Quadrant room label used by the room/cross 9x9 layouts.

    Doorway/corridor/center cells intentionally return None so generated tasks
    start and end inside actual rooms.
    """
    base = _pointmaze_base_layout_name(layout_name)
    if base not in ROOM_SEPARATED_POINTMAZE_LAYOUTS:
        return None
    i, j = cell
    if 1 <= i <= 3 and 1 <= j <= 3:
        return "top_left"
    if 1 <= i <= 3 and 5 <= j <= 7:
        return "top_right"
    if 5 <= i <= 7 and 1 <= j <= 3:
        return "bottom_left"
    if 5 <= i <= 7 and 5 <= j <= 7:
        return "bottom_right"
    return None


def _pointmaze_pair_allowed(layout_name, start, goal):
    """Layout-specific task-generation constraint for start/goal cells."""
    base = _pointmaze_base_layout_name(layout_name)
    if base in ROOM_SEPARATED_POINTMAZE_LAYOUTS:
        start_room = _pointmaze_room_label(base, start)
        goal_room = _pointmaze_room_label(base, goal)
        return start_room is not None and goal_room is not None and start_room != goal_room
    return True


def _candidate_pairs(layout, min_path_len=5, layout_name=None):
    effective_min_path_len = (
        _pointmaze_layout_min_path_len(layout_name, min_path_len)
        if layout_name is not None
        else int(min_path_len)
    )
    free = _free_cells(layout)
    pairs = []
    for start in free:
        for goal in free:
            if start == goal:
                continue
            if layout_name is not None and not _pointmaze_pair_allowed(layout_name, start, goal):
                continue
            d = _shortest_path_len(layout, start, goal)
            if d is not None and d >= effective_min_path_len:
                pairs.append((start, goal, d))
    pairs.sort(key=lambda x: (x[2], x[0], x[1]))
    return pairs


def _upscale_layout(layout, factor=2):
    factor = int(factor)
    if factor <= 1:
        return layout
    rows = []
    for row in layout:
        expanded = []
        for cell in row:
            expanded.extend([cell] * factor)
        for _ in range(factor):
            rows.append(tuple(expanded))
    return tuple(rows)


def _upscale_cell(cell, factor=2):
    i, j = cell
    factor = int(factor)
    return (i * factor + factor // 2, j * factor + factor // 2)


def _make_pointmaze_task(record, env_name, split, local_id, offset, plusplus=False, env_name_by_layout=False):
    layout_name, layout, start, goal, _dist = record
    base_layout_name = layout_name
    task_env_name = base_layout_name if env_name_by_layout else env_name
    if plusplus:
        layout = _upscale_layout(layout, factor=2)
        start = _upscale_cell(start, factor=2)
        goal = _upscale_cell(goal, factor=2)
        layout_name = f"{layout_name}_2x"
    return PointMazeTask(
        task_id=offset + local_id,
        env_name=task_env_name,
        split=split,
        layout_name=layout_name,
        layout=layout,
        start_cell=start,
        goal_cell=goal,
    )


def _split_random_disjoint_tasks_from_layouts(
    layout_items,
    env_name,
    train_count,
    test_count,
    rng,
    min_path_len,
    test_plusplus=False,
    env_name_by_layout=False,
):
    """Original shuffled-pair split. Kept as a fallback when goals_per_start <= 1."""
    records = []
    for layout_name, layout in layout_items:
        pairs = _candidate_pairs(layout, min_path_len=min_path_len, layout_name=layout_name)
        for start, goal, dist in pairs:
            records.append((layout_name, layout, start, goal, dist))
    if len(records) < train_count + test_count:
        raise ValueError(
            f"Need {train_count + test_count} disjoint PointMaze tasks for {env_name}, "
            f"but only {len(records)} are available."
        )
    order = rng.permutation(len(records))
    records = [records[int(i)] for i in order]
    train_records = records[:train_count]
    test_records = records[train_count : train_count + test_count]
    train_tasks = [
        _make_pointmaze_task(rec, env_name, "train", i, 0, False, env_name_by_layout=env_name_by_layout)
        for i, rec in enumerate(train_records)
    ]
    test_tasks = [
        _make_pointmaze_task(rec, env_name, "test", i, 10_000, test_plusplus, env_name_by_layout=env_name_by_layout)
        for i, rec in enumerate(test_records)
    ]
    return train_tasks, test_tasks


def _split_multigoal_tasks_from_layouts(
    layout_items,
    env_name,
    train_count,
    test_count,
    rng,
    min_path_len,
    goals_per_start=5,
    test_plusplus=False,
    env_name_by_layout=False,
):
    """Build train/test pools with several possible goals per start cell.

    This is intentionally *not* a strict "exactly N train and N test goals for
    every start" splitter.  Strict blocks fail for useful settings such as
    open9 with a larger min_path_len: many starts have several valid goals, but
    not enough to provide a full train+test block of size goals_per_start each.

    Instead, goals_per_start is treated as a target/soft cap.  The splitter:
      1. groups candidate start-goal pairs by (layout, start_cell),
      2. when train/test share the same layout pool, reserves held-out test
         goals from as many starts as possible,
      3. fills the train pool with disjoint goals from those same starts,
      4. if necessary, relaxes the per-start cap to satisfy the requested count.

    Important: for POINTMAZE_WALLS the wall layout is the task class.  The
    caller builds train and test pools from disjoint wall-layout lists, so a
    test-only wall layout should be allowed to use *all* of its valid
    start-goal pairs; it must not reserve one pair per start for a train split
    that does not exist in that wall class.

    This keeps the important property for POINTMAZE_POS: start position alone
    should not identify the goal, because each selected start can have multiple
    train goals and, when possible, held-out test goals too.
    """
    goals_per_start = int(goals_per_start)
    if goals_per_start <= 1:
        return _split_random_disjoint_tasks_from_layouts(
            layout_items,
            env_name,
            train_count,
            test_count,
            rng,
            min_path_len,
            test_plusplus=test_plusplus,
            env_name_by_layout=env_name_by_layout,
        )

    # Collect candidates by layout/start.  The layout is part of the key so that
    # POINTMAZE_WALLS does not mix goals across different wall configurations.
    groups = {}
    for layout_name, layout in layout_items:
        pairs = _candidate_pairs(layout, min_path_len=min_path_len, layout_name=layout_name)
        for start, goal, dist in pairs:
            key = (layout_name, start)
            groups.setdefault(key, []).append((layout_name, layout, start, goal, dist))

    if not groups:
        raise ValueError(f"No valid PointMaze tasks found for {env_name}.")

    shuffled_groups = []
    for key, records in groups.items():
        order = rng.permutation(len(records))
        shuffled_records = [records[int(i)] for i in order]
        shuffled_groups.append((key, shuffled_records))
    group_order = rng.permutation(len(shuffled_groups))
    shuffled_groups = [shuffled_groups[int(i)] for i in group_order]

    total_available = sum(len(records) for _, records in shuffled_groups)
    if total_available < train_count + test_count:
        max_goals = max((len(v) for v in groups.values()), default=0)
        raise ValueError(
            f"Could not build disjoint multi-goal PointMaze tasks for {env_name}: "
            f"requested train+test={train_count + test_count}, but only "
            f"{total_available} valid start-goal pairs are available with "
            f"min_path_len={min_path_len}. There are {len(groups)} start groups, "
            f"and max valid goals for any start is {max_goals}. Lower "
            f"--pointmaze_min_path_len or reduce the requested task counts."
        )

    # Quotas are indexed by group position in shuffled_groups.
    #
    # If train_count > 0 and test_count > 0, train and test are being split
    # inside the same layout pool (POINTMAZE_POS).  In that case, reserve test
    # goals while leaving at least one train goal in a shared start group.
    #
    # If either side is zero, the caller is building only one side from this
    # layout pool.  This is the POINTMAZE_WALLS case: wall layouts themselves
    # are already disjoint between train and test, so a test-only held-out wall
    # class may use all valid start-goal pairs.
    test_quota = [0 for _ in shuffled_groups]
    train_quota = [0 for _ in shuffled_groups]
    shared_layout_split = train_count > 0 and test_count > 0

    def max_test_for_group(records, soft_cap=True):
        reserve_for_train = 1 if shared_layout_split else 0
        cap = max(0, len(records) - reserve_for_train)
        if soft_cap:
            cap = min(goals_per_start, cap)
        return cap

    # Prefer to give one held-out test goal to as many groups as possible.
    # For shared splits, this requires a second goal to remain for train.
    # For test-only wall classes, a single valid pair is enough.
    remaining_test = int(test_count)
    for i, (_, records) in enumerate(shuffled_groups):
        if remaining_test <= 0:
            break
        if max_test_for_group(records, soft_cap=False) >= 1:
            test_quota[i] = 1
            remaining_test -= 1

    # Add more test goals round-robin up to the soft cap.
    made_progress = True
    while remaining_test > 0 and made_progress:
        made_progress = False
        for i, (_, records) in enumerate(shuffled_groups):
            if remaining_test <= 0:
                break
            max_test_here = max_test_for_group(records, soft_cap=True)
            if test_quota[i] < max_test_here:
                test_quota[i] += 1
                remaining_test -= 1
                made_progress = True

    # If test_count is still not filled, relax the per-start test cap.  This is
    # rare, but better than failing when many valid goals exist in a few starts.
    # In a test-only held-out wall class this can consume every valid pair.
    made_progress = True
    while remaining_test > 0 and made_progress:
        made_progress = False
        for i, (_, records) in enumerate(shuffled_groups):
            if remaining_test <= 0:
                break
            max_test_here = max_test_for_group(records, soft_cap=False)
            if test_quota[i] < max_test_here:
                test_quota[i] += 1
                remaining_test -= 1
                made_progress = True

    if remaining_test > 0:
        max_goals = max((len(v) for v in groups.values()), default=0)
        raise ValueError(
            f"Could not reserve {test_count} held-out PointMaze test tasks for {env_name}; "
            f"reserved only {test_count - remaining_test}. With min_path_len={min_path_len}, "
            f"there are {len(groups)} start groups and max valid goals per start is {max_goals}."
        )

    # Fill train quotas under the soft cap first.  A group that has test goals is
    # prioritized because it directly prevents start->goal memorization: the same
    # start appears with multiple train goals and held-out test goals.
    remaining_train = int(train_count)
    preferred_indices = [i for i, q in enumerate(test_quota) if q > 0]
    other_indices = [i for i, q in enumerate(test_quota) if q == 0]
    fill_order = preferred_indices + other_indices

    made_progress = True
    while remaining_train > 0 and made_progress:
        made_progress = False
        for i in fill_order:
            if remaining_train <= 0:
                break
            _, records = shuffled_groups[i]
            max_train_here = min(goals_per_start, max(0, len(records) - test_quota[i]))
            if train_quota[i] < max_train_here:
                train_quota[i] += 1
                remaining_train -= 1
                made_progress = True

    # If the requested train pool is larger than the soft cap allows, relax the
    # cap while keeping train/test disjoint.
    made_progress = True
    while remaining_train > 0 and made_progress:
        made_progress = False
        for i in fill_order:
            if remaining_train <= 0:
                break
            _, records = shuffled_groups[i]
            max_train_here = max(0, len(records) - test_quota[i])
            if train_quota[i] < max_train_here:
                train_quota[i] += 1
                remaining_train -= 1
                made_progress = True

    if remaining_train > 0:
        max_goals = max((len(v) for v in groups.values()), default=0)
        raise ValueError(
            f"Could not build enough train PointMaze tasks for {env_name}: "
            f"requested train={train_count}, test={test_count}, "
            f"goals_per_start={goals_per_start}, min_path_len={min_path_len}, "
            f"but selected train={train_count - remaining_train}, test={sum(test_quota)}. "
            f"There are {len(groups)} start groups, total valid pairs={total_available}, "
            f"and max valid goals for any start is {max_goals}. Lower "
            f"--pointmaze_min_path_len or reduce the requested task counts."
        )

    train_records = []
    test_records = []
    for i, (_, records) in enumerate(shuffled_groups):
        tq = test_quota[i]
        rq = train_quota[i]
        if tq <= 0 and rq <= 0:
            continue
        # Test gets the first shuffled slice; train gets a disjoint subsequent
        # slice from the same start group.
        test_records.extend(records[:tq])
        train_records.extend(records[tq : tq + rq])

    if len(train_records) != train_count or len(test_records) != test_count:
        raise RuntimeError(
            f"Internal PointMaze task allocation error for {env_name}: "
            f"got train={len(train_records)}, test={len(test_records)}, "
            f"expected train={train_count}, test={test_count}."
        )

    # Shuffle final task order so adjacent vector envs do not all get the same
    # start when class/task balancing is used.
    train_order = rng.permutation(len(train_records))
    test_order = rng.permutation(len(test_records))
    train_records = [train_records[int(i)] for i in train_order]
    test_records = [test_records[int(i)] for i in test_order]

    train_tasks = [
        _make_pointmaze_task(rec, env_name, "train", i, 0, False, env_name_by_layout=env_name_by_layout)
        for i, rec in enumerate(train_records)
    ]
    test_tasks = [
        _make_pointmaze_task(rec, env_name, "test", i, 10_000, test_plusplus, env_name_by_layout=env_name_by_layout)
        for i, rec in enumerate(test_records)
    ]
    return train_tasks, test_tasks


# Backwards-compatible name used by older patches/docs.
def _split_disjoint_tasks_from_layouts(layout_items, env_name, train_count, test_count, rng, min_path_len, test_plusplus=False):
    return _split_multigoal_tasks_from_layouts(
        layout_items,
        env_name,
        train_count,
        test_count,
        rng,
        min_path_len,
        goals_per_start=5,
        test_plusplus=test_plusplus,
    )

def build_pointmaze_suite(args):
    """Create finite train/test PointMaze task pools from command-line args.

    POINTMAZE / POINTMAZE_POS:
        Fixed wall layout; train/test differ only in finite start-goal pairs.
    POINTMAZE_WALLS:
        Finite tasks vary over start, goal, and one of several hand-designed
        wall layouts. Train/test pools are disjoint.
    --pointmaze_plusplus:
        Only test tasks are upscaled by 2x in both grid dimensions.
    """
    task_set = str(args.task_set).upper()
    if task_set == "POINTMAZE":
        task_set = "POINTMAZE_POS"

    rng = np.random.default_rng(int(getattr(args, "pointmaze_task_seed", 0)))
    train_count = int(getattr(args, "pointmaze_train_tasks", 50))
    test_count = int(getattr(args, "pointmaze_test_tasks", 50))
    min_path_len = int(getattr(args, "pointmaze_min_path_len", 5))
    plusplus = bool(getattr(args, "pointmaze_plusplus", False))
    goals_per_start = int(getattr(args, "pointmaze_goals_per_start", 5))

    if task_set == "POINTMAZE_POS":
        layout_name = str(getattr(args, "pointmaze_pos_layout", "rooms9"))
        if layout_name not in POINTMAZE_POSITION_LAYOUTS:
            raise ValueError(
                f"Unknown --pointmaze_pos_layout={layout_name}. "
                f"Available: {sorted(POINTMAZE_POSITION_LAYOUTS)}"
            )
        train_tasks, test_tasks = _split_multigoal_tasks_from_layouts(
            [(layout_name, POINTMAZE_POSITION_LAYOUTS[layout_name])],
            env_name="pointmaze_pos",
            train_count=train_count,
            test_count=test_count,
            rng=rng,
            min_path_len=min_path_len,
            goals_per_start=goals_per_start,
            test_plusplus=plusplus,
        )
    elif task_set == "POINTMAZE_WALLS":
        # In the harder ML10-style setting, the wall layout is the task class.
        # Train and test must therefore split by wall class, not merely by
        # start/goal pairs within the same wall layouts.  By default, train
        # uses five wall types and test uses one completely held-out wall type.
        train_layout_items, test_layout_items = _select_pointmaze_wall_layout_items(args)
        train_tasks, _ = _split_multigoal_tasks_from_layouts(
            train_layout_items,
            env_name="pointmaze_walls",
            train_count=train_count,
            test_count=0,
            rng=rng,
            min_path_len=min_path_len,
            goals_per_start=goals_per_start,
            test_plusplus=False,
            env_name_by_layout=True,
        )
        _, test_tasks = _split_multigoal_tasks_from_layouts(
            test_layout_items,
            env_name="pointmaze_walls",
            train_count=0,
            test_count=test_count,
            rng=rng,
            min_path_len=min_path_len,
            goals_per_start=goals_per_start,
            test_plusplus=plusplus,
            env_name_by_layout=True,
        )
    else:
        raise ValueError(f"Unknown PointMaze task set: {args.task_set}")

    return PointMazeSuite(train_tasks, test_tasks, task_set_name=task_set, plusplus=plusplus)


class KinematicPointMazeGymEnv(gym.Env):
    """Lightweight NumPy PointMaze backend.

    This backend is intentionally simple and deterministic enough for fast
    meta-RL baselines.  It keeps the same task interface, observations, rewards,
    success logic, and wall layouts as the Brax/MJX adapter, but it avoids JAX
    compilation completely.  Use --pointmaze_backend mjx only if you explicitly
    want the Brax/MJX physics.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        task,
        max_episode_steps=500,
        include_goal=True,
        success_threshold=0.5,
        start_goal_noise=0.25,
        reward_type="sparse",
        success_mode="terminate",
        seed=None,
        action_scale=1.0,
        dt=0.20,
        accel=0.45,
        damping=0.80,
        max_speed=2.5,
    ):
        super().__init__()
        if reward_type not in ("sparse", "dense"):
            raise ValueError("pointmaze_reward_type must be 'sparse' or 'dense'.")
        if success_mode not in ("terminate", "continue"):
            raise ValueError("pointmaze_success_mode must be 'terminate' or 'continue'.")

        self.task = task
        self.max_episode_steps = int(max_episode_steps or 500)
        self.include_goal = bool(include_goal)
        self.success_threshold = float(success_threshold)
        self.start_goal_noise = float(start_goal_noise)
        self.reward_type = str(reward_type)
        self.success_mode = str(success_mode)
        self.action_scale = float(action_scale)
        self.dt = float(dt)
        self.accel = float(accel)
        self.damping = float(damping)
        self.max_speed = float(max_speed)
        self.rng = np.random.default_rng(seed)
        self.step_count = 0
        self._episode_ended = False
        self._last_obs = None
        self.pos = np.zeros(2, dtype=np.float32)
        self.vel = np.zeros(2, dtype=np.float32)
        self.goal = np.zeros(2, dtype=np.float32)

        obs_dim = 6 if self.include_goal else 4
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

    def has_same_layout(self, task):
        return tuple(tuple(row) for row in task.layout) == tuple(tuple(row) for row in self.task.layout)

    def set_task_same_layout(self, task):
        if not self.has_same_layout(task):
            raise ValueError("set_task_same_layout called with a different wall layout.")
        self.task = task

    def _cell_to_xy(self, cell):
        i, j = cell
        h, w = len(self.task.layout), len(self.task.layout[0])
        x = (j - (w - 1) / 2.0)
        y = ((h - 1) / 2.0 - i)
        return np.asarray([x, y], dtype=np.float32)

    def _xy_to_cell(self, xy):
        x, y = float(xy[0]), float(xy[1])
        h, w = len(self.task.layout), len(self.task.layout[0])
        j = int(round(x + (w - 1) / 2.0))
        i = int(round((h - 1) / 2.0 - y))
        return i, j

    def _is_free_xy(self, xy):
        i, j = self._xy_to_cell(xy)
        layout = self.task.layout
        if i < 0 or i >= len(layout) or j < 0 or j >= len(layout[0]):
            return False
        return int(layout[i][j]) == 0

    def _sample_near_cell(self, cell):
        xy = self._cell_to_xy(cell)
        if self.start_goal_noise > 0:
            xy = xy + self.rng.uniform(
                -self.start_goal_noise,
                self.start_goal_noise,
                size=2,
            ).astype(np.float32)
        return xy.astype(np.float32)

    def _obs_full(self):
        return np.concatenate([self.pos, self.vel, self.goal]).astype(np.float32)

    def _format_obs(self):
        obs = self._obs_full()
        if self.include_goal:
            return obs
        return obs[:4].copy()

    def _success_and_dist(self):
        dist = float(np.linalg.norm(self.pos - self.goal))
        return bool(dist <= self.success_threshold), dist

    def _info(self, success_override=None, episode_done=None, absorbing=False):
        success, dist = self._success_and_dist()
        if success_override is not None:
            success = bool(success_override)
        if episode_done is None:
            episode_done = bool(self._episode_ended)
        return {
            "success": success,
            "is_success": success,
            "episode_done": bool(episode_done),
            "absorbing_after_success": bool(absorbing),
            "dist": float(dist),
            "task_id": self.task.task_id,
            "env_name": self.task.env_name,
            "layout_name": self.task.layout_name,
            "agent_xy": self.pos.copy(),
            "goal_xy": self.goal.copy(),
            "layout": self.task.layout,
            "start_cell": self.task.start_cell,
            "goal_cell": self.task.goal_cell,
        }

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.step_count = 0
        self._episode_ended = False
        self.pos = self._sample_near_cell(self.task.start_cell)
        self.goal = self._sample_near_cell(self.task.goal_cell)
        self.vel = np.zeros(2, dtype=np.float32)
        obs = self._format_obs()
        self._last_obs = obs.copy()
        return obs, self._info(episode_done=False, absorbing=False)

    def step(self, action):
        if self.success_mode == "terminate" and self._episode_ended:
            self.step_count += 1
            truncated = self.step_count >= self.max_episode_steps
            obs = self._last_obs if self._last_obs is not None else self._format_obs()
            return obs, 0.0, False, bool(truncated), self._info(
                success_override=True,
                episode_done=True,
                absorbing=True,
            )

        action = np.asarray(action, dtype=np.float32).reshape(2)
        action = np.clip(action, -1.0, 1.0) * self.action_scale
        self.vel = self.damping * self.vel + self.accel * action
        speed = float(np.linalg.norm(self.vel))
        if speed > self.max_speed:
            self.vel = self.vel / max(speed, 1e-8) * self.max_speed

        old_pos = self.pos.copy()
        proposal = self.pos + self.dt * self.vel
        if self._is_free_xy(proposal):
            self.pos = proposal.astype(np.float32)
        else:
            # Try axis-wise sliding instead of stopping completely.
            proposal_x = np.asarray([proposal[0], old_pos[1]], dtype=np.float32)
            proposal_y = np.asarray([old_pos[0], proposal[1]], dtype=np.float32)
            moved = False
            if self._is_free_xy(proposal_x):
                self.pos[0] = proposal_x[0]
                self.vel[1] = 0.0
                moved = True
            if self._is_free_xy(proposal_y):
                self.pos[1] = proposal_y[1]
                self.vel[0] = 0.0
                moved = True
            if not moved:
                self.pos = old_pos
                self.vel[:] = 0.0

        self.step_count += 1
        success, dist = self._success_and_dist()
        reward = float(np.exp(-dist)) if self.reward_type == "dense" else float(success)
        truncated = self.step_count >= self.max_episode_steps

        if self.success_mode == "terminate" and success:
            self._episode_ended = True
            episode_done = True
            terminated = False
        else:
            episode_done = bool(truncated) if self.success_mode == "terminate" else False
            terminated = False

        obs = self._format_obs()
        self._last_obs = obs.copy()
        return obs, reward, terminated, bool(truncated), self._info(
            success_override=success or self._episode_ended,
            episode_done=episode_done or bool(truncated),
            absorbing=False,
        )

    def render(self):
        return None

    def close(self):
        pass


class PhysicsPointMazeGymEnv(gym.Env):
    """Gymnasium wrapper around the supplied Brax/MJX PointMaze mechanics.

    This does not implement its own dynamics. Actions are clipped by the Brax
    PointMaze and passed into pipeline_step through MuJoCo motor actuators.
    The underlying observation before optional masking is exactly:
        [ball_x, ball_y, ball_vx, ball_vy, goal_x, goal_y]
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        task,
        max_episode_steps=500,
        include_goal=True,
        success_threshold=0.5,
        start_goal_noise=0.25,
        reward_type="sparse",
        success_mode="terminate",
        backend="mjx",
        seed=None,
        action_scale=1.0,
    ):
        super().__init__()
        try:
            _ensure_pointmaze_mjx_import()
        except Exception:
            pass
        if PointMaze is None or jax is None or jp is None:
            raise ImportError(
                "The MJX PointMaze backend requires jax, brax, mujoco, and their dependencies. "
                "Use the default --pointmaze_backend numpy to avoid JAX/Brax, or install the "
                "MJX dependencies before using --pointmaze_backend mjx."
            ) from _POINTMAZE_IMPORT_ERROR
        if reward_type not in ("sparse", "dense"):
            raise ValueError("pointmaze_reward_type must be 'sparse' or 'dense'.")
        if success_mode not in ("terminate", "continue"):
            raise ValueError("pointmaze_success_mode must be 'terminate' or 'continue'.")

        self.success_mode = str(success_mode)
        self._jax = jax
        self._jp = jp
        self.task = task
        self.max_episode_steps = int(max_episode_steps or 500)
        self.include_goal = bool(include_goal)
        self.step_count = 0
        self.rng = np.random.default_rng(seed)
        self.state = None
        self._episode_ended = False
        self._last_obs = None

        self.action_scale = float(action_scale)

        self.env = PointMaze(
            maze_layout=task.layout,
            reset_cells=[task.start_cell],
            goal_cells=[task.goal_cell],
            reward_type=reward_type,
            continuing_task=False,
            goal_threshold=float(success_threshold),
            reset_noise_scale=float(start_goal_noise),
            backend=backend,
        )

        # JIT the exact same Brax/MJX mechanics from PointMaze.  Without this,
        # every reset/step is executed through Python/JAX eager dispatch, which
        # is extremely slow, especially when JAX_PLATFORMS=cpu is used.
        # These functions are recreated only when the wall layout changes.
        self._reset_fn = self._jax.jit(self.env.reset)
        self._step_fn = self._jax.jit(self.env.step)

        obs_dim = 6 if self.include_goal else 4
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

    def has_same_layout(self, task):
        return tuple(tuple(row) for row in task.layout) == tuple(tuple(row) for row in self.task.layout)

    def set_task_same_layout(self, task):
        """Switch start/goal without rebuilding the MuJoCo/Brax system.

        This is the fast path for POINTMAZE_POS: the walls are identical and
        only the finite start/goal variation changes.  The physics system and
        jitted reset/step functions are kept intact; only the reset/goal cell
        arrays used by PointMaze.reset are updated.
        """
        if not self.has_same_layout(task):
            raise ValueError("set_task_same_layout called with a different wall layout.")
        h, w = len(task.layout), len(task.layout[0])
        cell_size = float(getattr(self.env, "_cell_size", 1.0))

        def center(cell):
            i, j = cell
            x = (j - (w - 1) / 2.0) * cell_size
            y = ((h - 1) / 2.0 - i) * cell_size
            return x, y

        self.task = task
        self.env._reset_xy = self._jp.array([center(task.start_cell)], dtype=self._jp.float32)
        self.env._goal_xy = self._jp.array([center(task.goal_cell)], dtype=self._jp.float32)

    def _next_key(self):
        seed = int(self.rng.integers(0, 2_147_483_647))
        return self._jax.random.PRNGKey(seed)

    def _format_obs(self, obs):
        obs_np = np.asarray(obs, dtype=np.float32)
        if self.include_goal:
            return obs_np
        return obs_np[:4]

    def _info(self, success_override=None, episode_done=None, absorbing=False):
        metrics = self.state.metrics
        success = bool(float(metrics.get("success", 0.0)) > 0.0)
        if success_override is not None:
            success = bool(success_override)
        dist = float(metrics.get("dist", np.nan))
        if episode_done is None:
            episode_done = bool(self._episode_ended)
        raw_obs = np.asarray(self.state.obs, dtype=np.float32)
        return {
            "success": success,
            "is_success": success,
            "episode_done": bool(episode_done),
            "absorbing_after_success": bool(absorbing),
            "dist": dist,
            "task_id": self.task.task_id,
            "env_name": self.task.env_name,
            "layout_name": self.task.layout_name,
            # Extra metadata used only for evaluation trajectory plots.
            # This does not affect observations, rewards, dynamics, or PPO.
            "agent_xy": raw_obs[:2].copy(),
            "goal_xy": raw_obs[4:6].copy(),
            "layout": self.task.layout,
            "start_cell": self.task.start_cell,
            "goal_cell": self.task.goal_cell,
        }

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.step_count = 0
        self._episode_ended = False
        self.state = self._reset_fn(self._next_key())
        obs = self._format_obs(self.state.obs)
        self._last_obs = obs.copy()
        return obs, self._info(episode_done=False, absorbing=False)

    def step(self, action):
        # In terminate mode, after first success the logical episode is over.
        # Keep returning a fixed absorbing observation with zero reward instead
        # of doing more Brax/MJX physics.  PPO masks these later steps out, so
        # rollout tensors stay fixed-size without training on fake data.
        if self.success_mode == "terminate" and self._episode_ended:
            self.step_count += 1
            truncated = self.step_count >= self.max_episode_steps
            obs = self._last_obs if self._last_obs is not None else self._format_obs(self.state.obs)
            return obs, 0.0, False, bool(truncated), self._info(
                success_override=True,
                episode_done=True,
                absorbing=True,
            )

        action = np.asarray(action, dtype=np.float32).reshape(2)
        if self.action_scale != 1.0:
            action = self.action_scale * action
        self.state = self._step_fn(self.state, self._jp.asarray(action, dtype=self._jp.float32))
        self.step_count += 1

        reward = float(self.state.reward)
        success = bool(float(self.state.metrics.get("success", 0.0)) > 0.0)
        truncated = self.step_count >= self.max_episode_steps

        if self.success_mode == "terminate" and success:
            self._episode_ended = True
            episode_done = True
            # Return terminated=False to prevent Gymnasium vector envs from
            # auto-resetting this env before the trainer has finished masking
            # the rest of the fixed-size rollout.  The trainer uses
            # info["episode_done"] as the logical terminal signal.
            terminated = False
        else:
            episode_done = bool(truncated) if self.success_mode == "terminate" else False
            terminated = False

        obs = self._format_obs(self.state.obs)
        self._last_obs = obs.copy()
        return obs, reward, terminated, bool(truncated), self._info(
            success_override=success or self._episode_ended,
            episode_done=episode_done or bool(truncated),
            absorbing=False,
        )

    def render(self):
        return None

    def close(self):
        pass


class PointMazeTaskSamplerEnv(gym.Env):
    """Meta-RL adapter for finite custom PointMaze task pools.

    A task is a fixed (layout, start cell, goal cell) triple. sample_new_task()
    is called once per trial, then reset() reuses that same task for every
    episode in the trial. The underlying environment is the supplied Brax/MJX
    PointMaze, not a hand-written kinematic approximation.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        classes,
        tasks,
        seed=None,
        max_episode_steps=None,
        include_goal=True,
        success_threshold=0.5,
        start_goal_noise=0.25,
        reward_type="sparse",
        success_mode="terminate",
        backend=None,
        action_scale=1.0,
    ):
        super().__init__()
        self.classes = dict(classes)
        self.tasks = list(tasks)
        if not self.tasks:
            raise ValueError("PointMazeTaskSamplerEnv requires a non-empty finite task list.")
        self.tasks_by_env = {}
        for task in self.tasks:
            self.tasks_by_env.setdefault(task.env_name, []).append(task)
        self.env_names = list(self.classes.keys()) or sorted(self.tasks_by_env)
        self.rng = np.random.default_rng(seed)
        self.seed_value = seed
        self.max_episode_steps = int(max_episode_steps or 500)
        self.include_goal = bool(include_goal)
        self.success_threshold = float(success_threshold)
        self.start_goal_noise = float(start_goal_noise)
        self.reward_type = str(reward_type)
        self.success_mode = str(success_mode)
        self.backend = str(backend or os.environ.get("POINTMAZE_BACKEND", "numpy")).lower()
        self.action_scale = float(action_scale)
        self.env_name = None
        self.current_task = None
        self.env = None
        self.sample_new_task(self.env_names[0])
        self.action_space = self.env.action_space
        self.observation_space = self.env.observation_space

    def _make_env(self, task):
        if self.backend in {"numpy", "np", "kinematic", "simple"}:
            return KinematicPointMazeGymEnv(
                task=task,
                max_episode_steps=self.max_episode_steps,
                include_goal=self.include_goal,
                success_threshold=self.success_threshold,
                start_goal_noise=self.start_goal_noise,
                reward_type=self.reward_type,
                success_mode=self.success_mode,
                seed=self.seed_value,
                action_scale=self.action_scale,
            )
        if self.backend in {"mjx", "brax"}:
            return PhysicsPointMazeGymEnv(
                task=task,
                max_episode_steps=self.max_episode_steps,
                include_goal=self.include_goal,
                success_threshold=self.success_threshold,
                start_goal_noise=self.start_goal_noise,
                reward_type=self.reward_type,
                success_mode=self.success_mode,
                backend="mjx",
                seed=self.seed_value,
                action_scale=self.action_scale,
            )
        raise ValueError(
            f"Unknown --pointmaze_backend {self.backend!r}. "
            "Use 'numpy' for the no-JAX backend or 'mjx' for Brax/MJX."
        )

    def sample_new_task(self, env_name=None):
        if env_name is None:
            env_name = self.env_names[int(self.rng.integers(len(self.env_names)))]
        if env_name not in self.tasks_by_env:
            raise ValueError(f"Unknown PointMaze env_name {env_name}. Available: {sorted(self.tasks_by_env)}")
        task_list = self.tasks_by_env[env_name]
        task = task_list[int(self.rng.integers(len(task_list)))]
        self.env_name = env_name
        if self.env is None:
            self.env = self._make_env(task)
        elif self.env.has_same_layout(task):
            # Fast path: same walls, new finite start/goal variation.  This
            # avoids reparsing XML, rebuilding the Brax system, and recompiling
            # jitted reset/step functions every update.
            self.env.set_task_same_layout(task)
        else:
            # Wall-layout-changing task set: rebuilding is required because the
            # MuJoCo XML/geoms genuinely changed.
            self.env.close()
            self.env = self._make_env(task)

        self.current_task = task
        self.action_space = self.env.action_space
        self.observation_space = self.env.observation_space
        return env_name

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    def step(self, action):
        return self.env.step(action)

    def render(self):
        return self.env.render()

    def close(self):
        if self.env is not None:
            self.env.close()


# -----------------------------------------------------------------------------
# Shared multicore vector-environment helpers
# -----------------------------------------------------------------------------

def _combine_vector_infos(info_list):
    """Convert a list of per-env info dicts into a Gymnasium vector-style info dict."""
    if not info_list:
        return {}
    keys = set()
    for info in info_list:
        keys.update((info or {}).keys())
    out = {}
    for key in keys:
        values = [(info or {}).get(key) for info in info_list]
        try:
            out[key] = np.asarray(values)
        except Exception:
            out[key] = values
    return out


def make_single_task_sampler_env(
    classes,
    tasks,
    seed=None,
    mask_goal=True,
    args=None,
    max_episode_steps=None,
):
    """Create one Meta-World or custom PointMaze sampler env with shared args.

    This is the single-env factory used by both SyncVectorEnv and the subprocess
    vector env.  Keeping it in utils avoids each baseline having to duplicate
    the PointMaze branch.
    """
    if getattr(args, "_pointmaze_eval_base_seed", None) is not None and getattr(args, "pointmaze_eval_manifest", None):
        from eval_protocol import fixed_sampler_from_manifest
        return fixed_sampler_from_manifest(PointMazeTaskSamplerEnv, classes, tasks, seed, args, max_episode_steps)
    if tasks is not None and len(tasks) > 0 and getattr(tasks[0], "is_pointmaze_task", False):
        return PointMazeTaskSamplerEnv(
            classes=classes,
            tasks=tasks,
            seed=seed,
            max_episode_steps=(
                max_episode_steps
                if max_episode_steps is not None
                else getattr(args, "rollout_steps", 500)
            ),
            include_goal=getattr(args, "pointmaze_include_goal", True),
            success_threshold=getattr(args, "pointmaze_success_threshold", 0.5),
            start_goal_noise=getattr(args, "pointmaze_start_goal_noise", 0.25),
            reward_type=getattr(args, "pointmaze_reward_type", "sparse"),
            success_mode=getattr(args, "pointmaze_success_mode", "terminate"),
            action_scale=getattr(args, "pointmaze_action_scale", 1.0),
            backend=getattr(args, "pointmaze_backend", os.environ.get("POINTMAZE_BACKEND", "numpy")),
        )
    return MetaWorldTaskSamplerEnv(classes, tasks, seed=seed, mask_goal=mask_goal)


def _env_worker(
    remote,
    parent_remote,
    classes,
    tasks,
    base_seed,
    mask_goal,
    env_indices,
    args_dict,
    max_episode_steps=None,
):
    """Worker process for a shard of task-sampler envs."""
    parent_remote.close()
    envs = []
    try:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
        try:
            torch.set_num_threads(1)
        except Exception:
            pass

        # Reconstruct a tiny args-like object in the worker.  Avoid passing the
        # full argparse Namespace because some scripts attach non-picklable fields.
        from types import SimpleNamespace
        worker_args = SimpleNamespace(**(args_dict or {}))
        envs = [
            make_single_task_sampler_env(
                classes,
                tasks,
                seed=base_seed + int(env_idx),
                mask_goal=mask_goal,
                args=worker_args,
                max_episode_steps=max_episode_steps,
            )
            for env_idx in env_indices
        ]

        while True:
            cmd, data = remote.recv()
            if cmd == "get_spaces":
                env0 = envs[0]
                remote.send((env0.action_space, env0.observation_space))

            elif cmd == "sample":
                if len(data) != len(envs):
                    raise ValueError(f"Worker expected {len(envs)} task assignments, got {len(data)}")
                labels = [env.sample_new_task(env_name=env_name) for env, env_name in zip(envs, data)]
                remote.send(labels)

            elif cmd == "reset":
                obs_list = []
                info_list = []
                for env in envs:
                    obs, info = env.reset()
                    obs_list.append(obs)
                    info_list.append(info)
                remote.send((np.stack(obs_list, axis=0), info_list))

            elif cmd == "reset_indices":
                local_indices = [int(i) for i in data]
                obs_list = []
                info_list = []
                for local_idx in local_indices:
                    obs, info = envs[local_idx].reset()
                    obs_list.append(obs)
                    info_list.append(info)
                if obs_list:
                    remote.send((local_indices, np.stack(obs_list, axis=0), info_list))
                else:
                    remote.send((local_indices, None, info_list))

            elif cmd == "step":
                if len(data) != len(envs):
                    raise ValueError(f"Worker expected {len(envs)} actions, got {len(data)}")
                obs_list = []
                rewards = []
                terminated = []
                truncated = []
                info_list = []
                for env, action in zip(envs, data):
                    obs, reward, term, trunc, info = env.step(action)
                    obs_list.append(obs)
                    rewards.append(reward)
                    terminated.append(term)
                    truncated.append(trunc)
                    info_list.append(info)
                remote.send(
                    (
                        np.stack(obs_list, axis=0),
                        np.asarray(rewards, dtype=np.float32),
                        np.asarray(terminated, dtype=bool),
                        np.asarray(truncated, dtype=bool),
                        info_list,
                    )
                )

            elif cmd == "close":
                for env in envs:
                    env.close()
                remote.close()
                break

            else:
                raise RuntimeError(f"Unknown worker command: {cmd}")

    except KeyboardInterrupt:
        pass
    except Exception:
        tb = traceback.format_exc()
        try:
            remote.send(("__error__", tb))
        except Exception:
            pass
    finally:
        for env in envs:
            try:
                env.close()
            except Exception:
                pass


class SubprocTaskVectorEnv:
    """Vector env that runs N task-sampler envs across fewer worker processes.

    Each worker owns a shard of envs and steps that shard serially.  Shards step
    in parallel across worker processes.  It exposes the small subset of the
    Gymnasium vector API used by the baseline trainers.
    """

    def __init__(
        self,
        classes,
        tasks,
        num_envs,
        base_seed,
        mask_goal=True,
        num_workers=1,
        start_method="fork",
        args=None,
        max_episode_steps=None,
    ):
        self.num_envs = int(num_envs)
        if self.num_envs <= 0:
            raise ValueError("num_envs must be positive")
        self.num_workers = self._resolve_num_workers(num_workers, self.num_envs)
        self.closed = False
        self.ctx = mp.get_context(start_method)
        all_indices = np.arange(self.num_envs)
        self.worker_indices = [chunk.astype(int).tolist() for chunk in np.array_split(all_indices, self.num_workers)]
        self.worker_indices = [chunk for chunk in self.worker_indices if len(chunk) > 0]
        self.num_workers = len(self.worker_indices)

        args_dict = {}
        if args is not None:
            for key in [
                "rollout_steps",
                "pointmaze_include_goal",
                "pointmaze_success_threshold",
                "pointmaze_start_goal_noise",
                "pointmaze_reward_type",
                "pointmaze_success_mode",
                "pointmaze_action_scale",
                "pointmaze_backend",
                "pointmaze_eval_manifest",
                "_pointmaze_eval_base_seed",
            ]:
                if hasattr(args, key):
                    args_dict[key] = getattr(args, key)

        self.remotes, self.work_remotes = zip(*[self.ctx.Pipe() for _ in range(self.num_workers)])
        self.processes = []
        for remote, work_remote, env_indices in zip(self.remotes, self.work_remotes, self.worker_indices):
            proc = self.ctx.Process(
                target=_env_worker,
                args=(
                    work_remote,
                    remote,
                    classes,
                    tasks,
                    base_seed,
                    mask_goal,
                    env_indices,
                    args_dict,
                    max_episode_steps,
                ),
                daemon=True,
            )
            proc.start()
            work_remote.close()
            self.processes.append(proc)

        self.remotes[0].send(("get_spaces", None))
        action_space, observation_space = self._recv(self.remotes[0])
        self.single_action_space = action_space
        self.single_observation_space = observation_space
        # Convenience aliases for code that expects a non-vector env-like API.
        self.action_space = action_space
        self.observation_space = observation_space

    @staticmethod
    def _resolve_num_workers(num_workers, num_envs):
        requested = int(num_workers or 0)
        if requested < 0:
            cpu_count = os.cpu_count() or 1
            slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
            if slurm_cpus:
                try:
                    cpu_count = int(slurm_cpus)
                except ValueError:
                    pass
            requested = cpu_count
        if requested == 0:
            requested = 1
        return max(1, min(int(num_envs), requested))

    def _recv(self, remote):
        msg = remote.recv()
        if (
            isinstance(msg, tuple)
            and len(msg) == 2
            and isinstance(msg[0], str)
            and msg[0] == "__error__"
        ):
            raise RuntimeError("Environment worker failed:\n" + msg[1])
        return msg

    def _shard_sequence(self, values):
        return [[values[i] for i in env_indices] for env_indices in self.worker_indices]

    def sample_new_tasks(self, assigned_classes=None):
        if assigned_classes is None:
            assigned_classes = [None] * self.num_envs
        if len(assigned_classes) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} assigned classes, got {len(assigned_classes)}")
        for remote, shard in zip(self.remotes, self._shard_sequence(assigned_classes)):
            remote.send(("sample", shard))
        shard_labels = [self._recv(remote) for remote in self.remotes]
        labels = [None] * self.num_envs
        for env_indices, local_labels in zip(self.worker_indices, shard_labels):
            for env_idx, label in zip(env_indices, local_labels):
                labels[env_idx] = label
        return labels

    def reset(self):
        for remote in self.remotes:
            remote.send(("reset", None))
        results = [self._recv(remote) for remote in self.remotes]
        obs_parts = []
        info_list = []
        for obs, local_infos in results:
            obs_parts.append(obs)
            info_list.extend(local_infos)
        return np.concatenate(obs_parts, axis=0), _combine_vector_infos(info_list)

    def reset_indices(self, indices):
        indices = sorted(set(int(i) for i in indices))
        if len(indices) == 0:
            return {}
        index_set = set(indices)
        for remote, env_indices in zip(self.remotes, self.worker_indices):
            local_positions = [local_pos for local_pos, global_idx in enumerate(env_indices) if global_idx in index_set]
            remote.send(("reset_indices", local_positions))
        results = [self._recv(remote) for remote in self.remotes]
        reset_obs = {}
        for env_indices, (local_positions, obs_array, _info_list) in zip(self.worker_indices, results):
            if obs_array is None:
                continue
            for row_idx, local_pos in enumerate(local_positions):
                reset_obs[int(env_indices[local_pos])] = obs_array[row_idx]
        return reset_obs

    def step(self, actions):
        actions = np.asarray(actions)
        if len(actions) != self.num_envs:
            raise ValueError(f"Expected actions for {self.num_envs} envs, got {len(actions)}")
        for remote, env_indices in zip(self.remotes, self.worker_indices):
            remote.send(("step", actions[env_indices]))
        results = [self._recv(remote) for remote in self.remotes]
        obs_parts = []
        reward_parts = []
        terminated_parts = []
        truncated_parts = []
        info_list = []
        for obs, rewards, terminated, truncated, local_infos in results:
            obs_parts.append(obs)
            reward_parts.append(rewards)
            terminated_parts.append(terminated)
            truncated_parts.append(truncated)
            info_list.extend(local_infos)
        return (
            np.concatenate(obs_parts, axis=0),
            np.concatenate(reward_parts, axis=0).astype(np.float32),
            np.concatenate(terminated_parts, axis=0).astype(bool),
            np.concatenate(truncated_parts, axis=0).astype(bool),
            _combine_vector_infos(info_list),
        )

    def close(self):
        if self.closed:
            return
        for remote in self.remotes:
            try:
                remote.send(("close", None))
            except Exception:
                pass
        for proc in self.processes:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.terminate()
        self.closed = True


def _get_num_env_workers(args, eval_env=False, default=0):
    attr = "eval_num_env_workers" if eval_env else "num_env_workers"
    return int(getattr(args, attr, default) or 0)


def make_task_vector_env(
    classes,
    tasks,
    num_envs,
    base_seed,
    mask_goal=True,
    args=None,
    eval_env=False,
    num_workers=None,
    start_method=None,
    max_episode_steps=None,
):
    """Create either SyncVectorEnv or SubprocTaskVectorEnv.

    For the newly patched baselines, the default is unchanged: single-process
    SyncVectorEnv.  Pass --num_env_workers N or --eval_num_env_workers N with
    N > 1 to enable subprocess stepping.  Pass -1 for automatic worker count.
    """
    if eval_env and getattr(args, "pointmaze_eval_manifest", None):
        import copy
        from eval_protocol import load_manifest
        manifest, _ = load_manifest(args.pointmaze_eval_manifest)
        if int(num_envs) != len(manifest["samples"]):
            raise ValueError("eval_num_tasks must equal the number of manifest samples")
        args = copy.copy(args)
        args._pointmaze_eval_base_seed = int(base_seed)
    if num_workers is None:
        num_workers = _get_num_env_workers(args, eval_env=eval_env, default=0)
    start_method = start_method or getattr(args, "env_start_method", "fork")
    if int(num_workers or 0) != 0 and int(num_workers) != 1:
        return SubprocTaskVectorEnv(
            classes=classes,
            tasks=tasks,
            num_envs=num_envs,
            base_seed=base_seed,
            mask_goal=mask_goal,
            num_workers=num_workers,
            start_method=start_method,
            args=args,
            max_episode_steps=max_episode_steps,
        )

    def thunk(i):
        return lambda: make_single_task_sampler_env(
            classes,
            tasks,
            seed=base_seed + int(i),
            mask_goal=mask_goal,
            args=args,
            max_episode_steps=max_episode_steps,
        )

    return gym.vector.SyncVectorEnv([thunk(i) for i in range(int(num_envs))])


def sample_vector_env_tasks(envs, assigned_classes=None):
    """Sample/switch tasks for either SubprocTaskVectorEnv or SyncVectorEnv."""
    if hasattr(envs, "sample_new_tasks"):
        return envs.sample_new_tasks(assigned_classes)
    if assigned_classes is None:
        return [env.sample_new_task() for env in envs.envs]
    labels = []
    for env, env_name in zip(envs.envs, assigned_classes):
        labels.append(env.sample_new_task(env_name=env_name))
    return labels


def reset_vector_env_indices(envs, indices):
    """Reset selected vector-env indices and return {env_index: raw_obs}."""
    indices = [int(i) for i in indices]
    if len(indices) == 0:
        return {}
    if hasattr(envs, "reset_indices"):
        return envs.reset_indices(indices)
    reset_obs = {}
    for idx in indices:
        raw_obs, _ = envs.envs[idx].reset()
        reset_obs[idx] = raw_obs
    return reset_obs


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
    successes = info.get(
        "success",
        info.get(
            "_success",
            info.get(
                "is_success",
                info.get("_is_success", np.zeros(num_envs, dtype=bool)),
            ),
        ),
    )

    if isinstance(successes, list):
        successes = np.array(successes)

    if np.isscalar(successes):
        successes = np.full(num_envs, bool(successes))

    return successes.astype(bool)


def get_episode_done_array(info, terminated, truncated, num_envs):
    """Return logical episode-done flags, honoring PointMaze absorbing mode.

    Gymnasium terminated/truncated are physical/vector-env terminal flags.  For
    PointMaze terminate-on-success we intentionally keep terminated=False so the
    vector env does not auto-reset early; the logical terminal signal is carried
    through info["episode_done"].
    """
    done = np.logical_or(terminated, truncated).astype(bool)
    if isinstance(info, dict) and "episode_done" in info:
        ep_done = info.get("episode_done")
        if isinstance(ep_done, list):
            ep_done = np.array(ep_done)
        if np.isscalar(ep_done):
            ep_done = np.full(num_envs, bool(ep_done))
        ep_done = np.asarray(ep_done, dtype=bool)
        if ep_done.shape[0] == num_envs:
            done = np.logical_or(done, ep_done)
    return done.astype(bool)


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
    valid_sel=None,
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

    if valid_sel is not None:
        valid_flat = valid_sel.reshape(-1) > 0.0
        if not valid_flat.any():
            zero = mean_flat.sum() * 0.0
            return zero, zero, zero, zero
        new_log_probs = new_log_probs[valid_flat]
        old_log_probs_flat = old_log_probs_flat[valid_flat]
        adv_flat = adv_flat[valid_flat]
        returns_flat = returns_flat[valid_flat]
        values_flat = values_flat[valid_flat]
        entropy_terms = dist.entropy().sum(dim=-1)[valid_flat]
        entropy = entropy_terms.mean()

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
    valid=None,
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
        valid_sel = valid
    else:
        mean_sel = _select_time(mean, positions)
        log_std_sel = _select_time(log_std, positions)
        values_sel = _select_time(values, positions)
        actions_sel = _select_time(actions, positions)
        old_log_probs_sel = _select_time(old_log_probs, positions)
        adv_sel = _select_time(adv, positions)
        returns_sel = _select_time(returns, positions)
        valid_sel = _select_time(valid, positions) if valid is not None else None

    loss, policy_loss, value_loss, entropy = _sequence_loss_terms(
        mean_sel,
        log_std_sel,
        values_sel,
        actions_sel,
        old_log_probs_sel,
        adv_sel,
        returns_sel,
        args,
        valid_sel=valid_sel,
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
                valid_sel=valid_sel[env_mask] if valid_sel is not None else None,
            )
            cls_grad_norm = _grad_norm_from_loss(cls_loss, params)
            class_diagnostics.append(
                {
                    "task_id": int(task_id.item()),
                    "num_envs": int(env_mask.sum().item()),
                    "num_samples": int((valid_sel[env_mask] > 0.0).sum().item()) if valid_sel is not None else int(env_mask.sum().item() * adv_sel.shape[1]),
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


def _max_valid_prefix_length(valid_ep, fallback_length):
    """Max last-valid prefix length across a minibatch for one episode."""
    if valid_ep is None:
        return int(fallback_length)
    valid = valid_ep[:, :fallback_length] > 0.0
    step_has_valid = valid.any(dim=0)
    if not bool(step_has_valid.any().item()):
        return 1
    return int(torch.nonzero(step_has_valid, as_tuple=False)[-1, 0].item()) + 1


def _effective_chunk_end(valid_chunk, step_start, step_end):
    """Last timestep in a PPO chunk that contains at least one valid env sample."""
    valid = valid_chunk > 0.0
    step_has_valid = valid.any(dim=0)
    if not bool(step_has_valid.any().item()):
        return int(step_start)
    last_rel = int(torch.nonzero(step_has_valid, as_tuple=False)[-1, 0].item())
    return min(int(step_end), int(step_start) + last_rel + 1)


def _concat_episode_prefix(x, env_idx, ep_idx, step_end, valid=None):
    """Return selected env prefix, trimming previous episodes to valid tails.

    Previous episodes are included only up to the max last-valid token in the
    minibatch.  This keeps PPO's recomputed context aligned with terminate-mode
    PointMaze rollouts, where padded/absorbing tokens after success have
    b_valid=0.
    """
    parts = []
    selected = x[env_idx]
    selected_valid = valid[env_idx] if valid is not None else None
    for prev_ep in range(ep_idx):
        length = _max_valid_prefix_length(
            None if selected_valid is None else selected_valid[:, prev_ep, :],
            x.shape[2],
        )
        parts.append(selected[:, prev_ep, :length])
    parts.append(selected[:, ep_idx, :step_end])
    return torch.cat(parts, dim=1)


def _concat_episode_prefix_local(x, ep_idx, step_end, valid=None):
    """Same as _concat_episode_prefix for an already-selected env batch."""
    parts = []
    for prev_ep in range(ep_idx):
        length = _max_valid_prefix_length(
            None if valid is None else valid[:, prev_ep, :],
            x.shape[2],
        )
        parts.append(x[:, prev_ep, :length])
    parts.append(x[:, ep_idx, :step_end])
    return torch.cat(parts, dim=1)


def _concat_prefix_positions(ep_idx, step_start, step_end, ep_len, valid_selected=None, device=None):
    """Positions of current chunk in a possibly trimmed prefix sequence."""
    prefix_len = 0
    for prev_ep in range(ep_idx):
        prefix_len += _max_valid_prefix_length(
            None if valid_selected is None else valid_selected[:, prev_ep, :],
            ep_len,
        )
    return torch.arange(prefix_len + step_start, prefix_len + step_end, device=device)



def _make_context_valid_mask(b_valid: torch.Tensor) -> torch.Tensor:
    """Return mask used only for RL2 episode-context encoding.

    PPO loss/GAE use b_valid: real interaction tokens only.  Episode context
    additionally needs exactly one terminal-feedback token after an early
    termination, because the reward/done produced by action at step t appears
    in the next RL2 input token as prev_reward/prev_done at t+1.

    This keeps absorbing tails out of training while letting later episodes see
    the single "that action succeeded" feedback token.
    """
    b_context_valid = b_valid.clone()
    if b_valid.ndim != 3:
        return b_context_valid
    B, E, T = b_valid.shape
    if T <= 1:
        return b_context_valid
    valid_counts = (b_valid > 0.0).long().sum(dim=2)
    has_extra_slot = (valid_counts > 0) & (valid_counts < T)
    if bool(has_extra_slot.any().item()):
        env_idx = torch.arange(B, device=b_valid.device)[:, None].expand(B, E)
        ep_idx = torch.arange(E, device=b_valid.device)[None, :].expand(B, E)
        terminal_idx = valid_counts
        b_context_valid[env_idx[has_extra_slot], ep_idx[has_extra_slot], terminal_idx[has_extra_slot]] = 1.0
    return b_context_valid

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

    b_context_valid = _make_context_valid_mask(b_valid)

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

                    current_valid = b_valid[env_idx, ep_idx, step_start:step_end]
                    if not (current_valid > 0.0).any():
                        continue

                    context_valid_selected = b_context_valid[env_idx]
                    effective_step_end = _effective_chunk_end(current_valid, step_start, step_end)
                    if effective_step_end <= step_start:
                        continue

                    if getattr(model, "aggregator_type", None) == "none":
                        context_indices = []

                    outputs = model.forward_prefix_flat(
                        b_inputs[env_idx],
                        b_states[env_idx],
                        last_episode=ep_idx,
                        last_step=effective_step_end - 1,
                        context_episode_indices=context_indices,
                        valid_mask=context_valid_selected,
                        return_dict=True,
                    )
                    mean, log_std = outputs.policy
                    values = outputs.value

                    if context_indices is None:
                        actions_seq = _concat_episode_prefix(b_actions, env_idx, ep_idx, effective_step_end, valid=b_context_valid)
                        old_seq = _concat_episode_prefix(b_old_log_probs[..., None], env_idx, ep_idx, effective_step_end, valid=b_context_valid).squeeze(-1)
                        adv_seq = _concat_episode_prefix_local(b_adv_mb[..., None], ep_idx, effective_step_end, valid=context_valid_selected).squeeze(-1)
                        returns_seq = _concat_episode_prefix(b_returns[..., None], env_idx, ep_idx, effective_step_end, valid=b_context_valid).squeeze(-1)
                        valid_seq = _concat_episode_prefix(b_valid[..., None], env_idx, ep_idx, effective_step_end, valid=b_context_valid).squeeze(-1)
                        pos = _concat_prefix_positions(
                            ep_idx,
                            step_start,
                            effective_step_end,
                            ep_len,
                            valid_selected=context_valid_selected,
                            device=device,
                        )
                    else:
                        actions_seq = b_actions[env_idx, ep_idx, :effective_step_end]
                        old_seq = b_old_log_probs[env_idx, ep_idx, :effective_step_end]
                        adv_seq = b_adv_mb[:, ep_idx, :effective_step_end]
                        returns_seq = b_returns[env_idx, ep_idx, :effective_step_end]
                        valid_seq = b_valid[env_idx, ep_idx, :effective_step_end]
                        pos = torch.arange(step_start, effective_step_end, device=device)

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
                        valid=valid_seq,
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


def _vector_info_value(info, key, env_idx=0, default=None):
    """Robustly extract one env's value from Gymnasium/vector info dicts."""
    if not isinstance(info, dict) or key not in info:
        return default
    mask_key = f"_{key}"
    if mask_key in info:
        try:
            if not bool(np.asarray(info[mask_key])[env_idx]):
                return default
        except Exception:
            pass
    value = info.get(key, default)
    try:
        arr = np.asarray(value, dtype=object)
        if arr.ndim >= 1 and arr.shape[0] > env_idx:
            return arr[env_idx]
    except Exception:
        pass
    if isinstance(value, (list, tuple)) and len(value) > env_idx:
        return value[env_idx]
    return value


def _cell_center_for_plot(i, j, h, w, cell_size=1.0):
    x = (j - (w - 1) / 2.0) * cell_size
    y = ((h - 1) / 2.0 - i) * cell_size
    return x, y


def _clean_layout_for_plot(layout):
    if layout is None:
        return None
    arr = np.asarray(layout, dtype=object)
    # Vectorized Gym info can wrap one layout as object arrays. Squeeze harmless
    # singleton dimensions, but avoid destroying the actual HxW shape.
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    try:
        rows = []
        for row in arr.tolist():
            rows.append([int(x) for x in row])
        if rows and len({len(r) for r in rows}) == 1:
            return rows
    except Exception:
        pass
    return None


def _path_data_json_safe(value):
    """Convert small plotting metadata values to JSON-serializable objects."""
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, tuple):
        return [_path_data_json_safe(v) for v in value]
    if isinstance(value, list):
        return [_path_data_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _path_data_json_safe(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return _path_data_json_safe(value.tolist())
    try:
        return value.item()
    except Exception:
        return str(value)


def save_pointmaze_eval_paths_data(
    trajectories,
    save_path,
    *,
    layout=None,
    episode_starts=None,
    episode_goals=None,
    title=None,
    task_info=None,
    update_idx=None,
    global_timesteps=None,
    png_path=None,
    episode_success=None,
    episode_first_success_steps=None,
):
    """Save raw PointMaze eval trajectory data next to the PNG plot.

    The .npz file is intentionally self-contained enough to reproduce the plot:
      - trajectories: [num_episodes, max_path_length, 2], NaN padded
      - episode_lengths: real length of each path before padding
      - episode_starts / episode_goals: [num_episodes, 2], NaN if unavailable
      - episode_success: int8 flags (-1 means unavailable in legacy calls)
      - episode_first_success_steps: transition index (1-based); -1 failure, -2 unknown
      - layout: integer wall grid, where 1 means wall

    A small .json sidecar is also written with human-readable metadata.  This is
    diagnostics-only and does not affect training/evaluation.
    """
    if not trajectories:
        return None

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    paths = []
    lengths = []
    for path in trajectories:
        arr = np.asarray(path, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] < 2 or arr.shape[0] == 0:
            continue
        arr = arr[:, :2].astype(np.float32, copy=False)
        paths.append(arr)
        lengths.append(arr.shape[0])

    if not paths:
        return None

    num_eps = len(paths)
    max_len = int(max(lengths))
    padded = np.full((num_eps, max_len, 2), np.nan, dtype=np.float32)
    for i, path in enumerate(paths):
        padded[i, : path.shape[0], :] = path
    lengths_arr = np.asarray(lengths, dtype=np.int32)

    starts = np.full((num_eps, 2), np.nan, dtype=np.float32)
    if episode_starts is not None:
        for i, start in enumerate(list(episode_starts)[:num_eps]):
            try:
                start_arr = np.asarray(start, dtype=np.float32).reshape(-1)
                if start_arr.shape[0] >= 2:
                    starts[i] = start_arr[:2]
            except Exception:
                pass

    goals = np.full((num_eps, 2), np.nan, dtype=np.float32)
    goal_valid = np.zeros((num_eps,), dtype=bool)
    if episode_goals is not None:
        for i, goal in enumerate(list(episode_goals)[:num_eps]):
            if goal is None:
                continue
            try:
                goal_arr = np.asarray(goal, dtype=np.float32).reshape(-1)
                if goal_arr.shape[0] >= 2:
                    goals[i] = goal_arr[:2]
                    goal_valid[i] = True
            except Exception:
                pass

    clean_layout = _clean_layout_for_plot(layout)
    if clean_layout is None:
        layout_arr = np.zeros((0, 0), dtype=np.int8)
    else:
        layout_arr = np.asarray(clean_layout, dtype=np.int8)

    metadata = {
        "format": "pointmaze_eval_paths_v2",
        "title": title,
        "png_path": png_path,
        "npz_path": save_path,
        "update_idx": None if update_idx is None else int(update_idx),
        "global_timesteps": None if global_timesteps is None else int(global_timesteps),
        "num_episodes": int(num_eps),
        "episode_lengths": [int(x) for x in lengths],
        "arrays": {
            "trajectories": "float32 [num_episodes, max_path_length, 2], NaN padded",
            "episode_lengths": "int32 [num_episodes]",
            "episode_starts": "float32 [num_episodes, 2], NaN if unavailable",
            "episode_goals": "float32 [num_episodes, 2], NaN if unavailable",
            "episode_goal_valid": "bool [num_episodes]",
            "layout": "int8 [H, W], 1 means wall, 0 means free",
        },
        "task_info": _path_data_json_safe(task_info or {}),
    }

    np.savez_compressed(
        save_path,
        trajectories=padded,
        episode_lengths=lengths_arr,
        episode_starts=starts,
        episode_goals=goals,
        episode_goal_valid=goal_valid,
        layout=layout_arr,
        metadata_json=np.asarray(json.dumps(metadata, indent=2)),
        episode_success=(np.full(num_eps, -1, np.int8) if episode_success is None else np.asarray(episode_success, np.int8)),
        episode_first_success_steps=(np.full(num_eps, -2, np.int32) if episode_first_success_steps is None else np.asarray(episode_first_success_steps, np.int32)),
    )

    json_path = os.path.splitext(save_path)[0] + ".json"
    try:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
    except Exception as exc:
        print(f"Saved PointMaze eval path data but could not write metadata JSON: {exc}")

    return save_path


def plot_pointmaze_eval_paths(
    trajectories,
    save_path,
    *,
    layout=None,
    episode_starts=None,
    episode_goals=None,
    title=None,
):
    """Save one PointMaze evaluation figure with all episode paths overlaid.

    This is intentionally a diagnostics-only utility. It does not affect the
    training/evaluation rollout, task sampling, rewards, or model updates.
    """
    if not trajectories:
        return None

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
    except Exception as exc:
        print(f"Skipping PointMaze path plot because matplotlib could not be imported: {exc}")
        return None

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.0, 7.0))

    clean_layout = _clean_layout_for_plot(layout)
    if clean_layout is not None:
        h, w = len(clean_layout), len(clean_layout[0])
        for i, row in enumerate(clean_layout):
            for j, cell in enumerate(row):
                if int(cell) == 1:
                    x, y = _cell_center_for_plot(i, j, h, w)
                    ax.add_patch(
                        Rectangle(
                            (x - 0.5, y - 0.5),
                            1.0,
                            1.0,
                            alpha=0.25,
                            linewidth=0.5,
                            edgecolor="black",
                            facecolor="gray",
                        )
                    )
        ax.set_xlim(-w / 2.0, w / 2.0)
        ax.set_ylim(-h / 2.0, h / 2.0)

    for ep_idx, path in enumerate(trajectories):
        path = np.asarray(path, dtype=np.float32)
        if path.ndim != 2 or path.shape[1] < 2 or path.shape[0] == 0:
            continue
        ax.plot(path[:, 0], path[:, 1], linewidth=1.8, label=f"ep {ep_idx + 1}")
        ax.scatter(path[0, 0], path[0, 1], marker="o", s=24)
        ax.scatter(path[-1, 0], path[-1, 1], marker="x", s=30)

    if episode_goals:
        for ep_idx, goal in enumerate(episode_goals):
            if goal is None:
                continue
            goal = np.asarray(goal, dtype=np.float32).reshape(-1)
            if goal.shape[0] >= 2:
                ax.scatter(goal[0], goal[1], marker="*", s=90, label=f"goal ep {ep_idx + 1}")

    if episode_starts:
        # Starts are already marked by each path's first point; keep this hook in
        # case future users want to inspect jittered reset locations.
        pass

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title or "PointMaze evaluation trajectory")
    ax.grid(True, alpha=0.2)
    if len(trajectories) <= 12:
        ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)
    return save_path


def pointmaze_task_plot_info_from_env(env):
    """Best-effort plotting metadata from a local PointMazeTaskSamplerEnv."""
    task = getattr(env, "current_task", None)
    if task is None:
        return {}
    return {
        "layout": getattr(task, "layout", None),
        "start_cell": getattr(task, "start_cell", None),
        "goal_cell": getattr(task, "goal_cell", None),
        "task_id": getattr(task, "task_id", None),
        "layout_name": getattr(task, "layout_name", None),
        "env_name": getattr(task, "env_name", None),
    }


def pointmaze_task_plot_info_from_vector_info(info, env_idx=0):
    """Best-effort plotting metadata from vectorized env info."""
    return {
        "layout": _vector_info_value(info, "layout", env_idx),
        "start_cell": _vector_info_value(info, "start_cell", env_idx),
        "goal_cell": _vector_info_value(info, "goal_cell", env_idx),
        "task_id": _vector_info_value(info, "task_id", env_idx),
        "layout_name": _vector_info_value(info, "layout_name", env_idx),
        "env_name": _vector_info_value(info, "env_name", env_idx),
        "agent_xy": _vector_info_value(info, "agent_xy", env_idx),
        "goal_xy": _vector_info_value(info, "goal_xy", env_idx),
        "sample_id": _vector_info_value(info, "sample_id", env_idx),
        "reset_seed": _vector_info_value(info, "reset_seed", env_idx),
        "eval_manifest_sha256": _vector_info_value(info, "eval_manifest_sha256", env_idx),
        "fixed_eval": _vector_info_value(info, "fixed_eval", env_idx),
    }
