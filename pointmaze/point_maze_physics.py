"""Brax/MJX PointMaze environment used by the custom task sampler.

This file intentionally keeps the mechanics from the user-provided
point_maze.py: MuJoCo XML walls, slide joints, motor actuators, Brax
PipelineEnv, pipeline_step dynamics, qd clipping, and the same reward/done
logic. The only additions are direct custom-layout support and fixed
reset/goal cells so meta-RL train/test task pools can be finite and explicit.
"""

from typing import List, Optional, Sequence, Tuple

from brax.envs.base import PipelineEnv, State
from brax.io import mjcf
import jax
from jax import numpy as jp
import mujoco


RESET = R = "r"
GOAL = G = "g"
COMBINED = C = "c"


# Official/default sample layouts retained for compatibility.
U_MAZE = [
    [1, 1, 1, 1, 1],
    [1, 0, 0, 0, 1],
    [1, 1, 1, 0, 1],
    [1, 0, 0, 0, 1],
    [1, 1, 1, 1, 1],
]

OPEN = [
    [1, 1, 1, 1, 1, 1, 1],
    [1, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 1],
    [1, 1, 1, 1, 1, 1, 1],
]

MEDIUM = [
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 0, 0, 1, 1, 0, 0, 1],
    [1, 0, 0, 1, 0, 0, 0, 1],
    [1, 1, 0, 0, 0, 1, 1, 1],
    [1, 0, 0, 1, 0, 0, 0, 1],
    [1, 0, 1, 0, 0, 1, 0, 1],
    [1, 0, 0, 0, 1, 0, 0, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
]

LARGE = [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1],
    [1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1],
    [1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1],
    [1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1],
    [1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1],
    [1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
]


def _get_layout(name: str):
    layouts = {
        "u_maze": U_MAZE,
        "open": OPEN,
        "medium": MEDIUM,
        "large": LARGE,
    }
    if name not in layouts:
        raise ValueError(f"Unknown point-maze layout: {name}")
    return layouts[name]


def _cell_center(i: int, j: int, h: int, w: int, cell_size: float) -> Tuple[float, float]:
    x = (j - (w - 1) / 2.0) * cell_size
    y = ((h - 1) / 2.0 - i) * cell_size
    return x, y


def _collect_reset_goal_cells(layout) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    reset_cells: List[Tuple[int, int]] = []
    goal_cells: List[Tuple[int, int]] = []
    free_cells: List[Tuple[int, int]] = []

    for i, row in enumerate(layout):
        for j, cell in enumerate(row):
            if cell != 1:
                free_cells.append((i, j))
            if cell == RESET:
                reset_cells.append((i, j))
            elif cell == GOAL:
                goal_cells.append((i, j))
            elif cell == COMBINED:
                reset_cells.append((i, j))
                goal_cells.append((i, j))

    if not reset_cells:
        reset_cells = free_cells
    if not goal_cells:
        goal_cells = free_cells

    return reset_cells, goal_cells


def _validate_layout(layout) -> Tuple[Tuple[object, ...], ...]:
    rows = tuple(tuple(row) for row in layout)
    if not rows or len({len(row) for row in rows}) != 1:
        raise ValueError("PointMaze layout must be a non-empty rectangle.")
    return rows


def _build_xml(
    layout,
    cell_size: float = 1.0,
    wall_height: float = 0.4,
    ball_radius: float = 0.15,
) -> str:
    h, w = len(layout), len(layout[0])
    floor_half_x = max(4.0, w * cell_size)
    floor_half_y = max(4.0, h * cell_size)

    wall_geoms = []
    for i, row in enumerate(layout):
        for j, cell in enumerate(row):
            if cell == 1:
                x, y = _cell_center(i, j, h, w, cell_size)
                wall_geoms.append(
                    f"""
                    <geom
                        name="wall_{i}_{j}"
                        type="box"
                        pos="{x} {y} {wall_height / 2.0}"
                        size="{cell_size / 2.0} {cell_size / 2.0} {wall_height / 2.0}"
                        rgba="0.7 0.5 0.3 1.0"
                        contype="1"
                        conaffinity="1"
                    />
                    """
                )

    wall_xml = "\n".join(wall_geoms)

    return f"""
<mujoco model="point_maze">
  <option timestep="0.01" gravity="0 0 0" iterations="10" integrator="Euler"/>

  <default>
    <joint limited="false" damping="0.1"/>
    <geom friction="1 0.005 0.0001"/>
  </default>

  <worldbody>
    <geom
        name="floor"
        type="plane"
        pos="0 0 0"
        size="{floor_half_x} {floor_half_y} 0.1"
        rgba="0.95 0.95 0.95 1.0"
    />

    {wall_xml}

    <body name="ball" pos="0 0 {ball_radius}">
      <joint name="ball_x" type="slide" axis="1 0 0"/>
      <joint name="ball_y" type="slide" axis="0 1 0"/>
      <geom
          name="ball_geom"
          type="sphere"
          size="{ball_radius}"
          mass="1.0"
          rgba="0.2 0.8 0.2 1.0"
      />
    </body>

    <body name="target" pos="0 0 {ball_radius}">
      <joint name="target_x" type="slide" axis="1 0 0"/>
      <joint name="target_y" type="slide" axis="0 1 0"/>
      <geom
          name="target_geom"
          type="sphere"
          size="{0.8 * ball_radius}"
          mass="1e-6"
          contype="0"
          conaffinity="0"
          rgba="0.9 0.2 0.2 0.8"
      />
    </body>
  </worldbody>

  <actuator>
    <motor name="motor_x" joint="ball_x" ctrlrange="-1 1" gear="1"/>
    <motor name="motor_y" joint="ball_y" ctrlrange="-1 1" gear="1"/>
  </actuator>
</mujoco>
"""


class PointMaze(PipelineEnv):
    def __init__(
        self,
        maze_layout_name: str = "u_maze",
        maze_layout: Optional[Sequence[Sequence[object]]] = None,
        reset_cells: Optional[Sequence[Tuple[int, int]]] = None,
        goal_cells: Optional[Sequence[Tuple[int, int]]] = None,
        reward_type: str = "sparse",
        continuing_task: bool = False,
        goal_threshold: float = 0.5,
        reset_noise_scale: float = 0.25,
        cell_size: float = 1.0,
        backend: str = "mjx",
        **kwargs,
    ):
        if reward_type not in ("sparse", "dense"):
            raise ValueError(f"Unknown reward_type: {reward_type}")

        layout = _validate_layout(maze_layout) if maze_layout is not None else _get_layout(maze_layout_name)
        self._layout = layout
        self._reward_type = reward_type
        self._continuing_task = continuing_task
        self._goal_threshold = goal_threshold
        self._reset_noise_scale = reset_noise_scale
        self._cell_size = cell_size

        inferred_reset_cells, inferred_goal_cells = _collect_reset_goal_cells(layout)
        if reset_cells is None:
            reset_cells = inferred_reset_cells
        if goal_cells is None:
            goal_cells = inferred_goal_cells

        h, w = len(layout), len(layout[0])
        self._reset_xy = jp.array(
            [_cell_center(i, j, h, w, cell_size) for (i, j) in reset_cells],
            dtype=jp.float32,
        )
        self._goal_xy = jp.array(
            [_cell_center(i, j, h, w, cell_size) for (i, j) in goal_cells],
            dtype=jp.float32,
        )

        xml_string = _build_xml(layout, cell_size=cell_size)
        sys = mjcf.loads(xml_string)

        n_frames = 10

        if backend == "mjx":
            sys = sys.tree_replace(
                {
                    "opt.solver": mujoco.mjtSolver.mjSOL_NEWTON,
                    "opt.disableflags": mujoco.mjtDisableBit.mjDSBL_EULERDAMP,
                    "opt.iterations": 1,
                    "opt.ls_iterations": 4,
                }
            )

        kwargs["n_frames"] = kwargs.get("n_frames", n_frames)
        super().__init__(sys=sys, backend=backend, **kwargs)

    def _sample_xy(self, rng: jax.Array, choices: jax.Array) -> jax.Array:
        idx = jax.random.randint(rng, (), 0, choices.shape[0])
        return choices[idx]

    def _sample_noisy_goal_xy(self, rng: jax.Array) -> jax.Array:
        rng, goal_key, noise_key = jax.random.split(rng, 3)[0:3]
        goal_xy = self._sample_xy(goal_key, self._goal_xy)
        goal_xy = goal_xy + jax.random.uniform(
            noise_key,
            (2,),
            minval=-self._reset_noise_scale,
            maxval=self._reset_noise_scale,
        )
        return goal_xy.astype(jp.float32)

    def _get_obs(self, pipeline_state) -> jax.Array:
        q = pipeline_state.q
        qd = pipeline_state.qd
        ball_xy = q[:2]
        ball_vel = qd[:2]
        goal_xy = q[2:4]
        return jp.concatenate([ball_xy, ball_vel, goal_xy])

    def reset(self, rng: jax.Array) -> State:
        rng, reset_key, goal_key, reset_noise_key, goal_noise_key, seed_key = jax.random.split(rng, 6)

        reset_xy = self._sample_xy(reset_key, self._reset_xy)
        goal_xy = self._sample_xy(goal_key, self._goal_xy)

        reset_xy = reset_xy + jax.random.uniform(
            reset_noise_key,
            (2,),
            minval=-self._reset_noise_scale,
            maxval=self._reset_noise_scale,
        )
        goal_xy = goal_xy + jax.random.uniform(
            goal_noise_key,
            (2,),
            minval=-self._reset_noise_scale,
            maxval=self._reset_noise_scale,
        )

        q = jp.concatenate([reset_xy, goal_xy]).astype(jp.float32)
        qd = jp.zeros((4,), dtype=jp.float32)

        pipeline_state = self.pipeline_init(q, qd)
        obs = self._get_obs(pipeline_state)

        zero = jp.array(0.0, dtype=jp.float32)
        metrics = {
            "reward": zero,
            "success": zero,
            "success_easy": zero,
            "dist": zero,
            "distance_from_origin": zero,
        }

        state = State(pipeline_state, obs, zero, zero, metrics)

        seed = jax.random.randint(
            seed_key,
            (),
            minval=0,
            maxval=2_147_483_647,
            dtype=jp.int32,
        )
        state.info.update({"seed": seed})
        return state

    def step(self, state: State, action: jax.Array) -> State:
        action = jp.clip(action, -1.0, 1.0)

        pipeline_state = self.pipeline_step(state.pipeline_state, action)

        q = pipeline_state.q
        qd = pipeline_state.qd
        qd = qd.at[:2].set(jp.clip(qd[:2], -5.0, 5.0))
        qd = qd.at[2:4].set(0.0)

        # Avoid calling pipeline_init every environment step. On CPU/MJX this can
        # trigger repeated XLA materialization and LLVM memory errors for small
        # step-by-step RL rollouts.  Replacing qd is enough here because we only
        # clamp velocity and keep the target joints fixed.
        try:
            pipeline_state = pipeline_state.replace(qd=qd)
        except AttributeError:
            pipeline_state = pipeline_state.tree_replace({"qd": qd})

        obs_before_goal_reset = self._get_obs(pipeline_state)

        ball_xy = obs_before_goal_reset[:2]
        goal_xy = obs_before_goal_reset[4:6]
        dist = jp.linalg.norm(ball_xy - goal_xy)
        success = jp.array(dist <= self._goal_threshold, dtype=jp.float32)
        success_easy = jp.array(dist < 2.0, dtype=jp.float32)

        if self._reward_type == "dense":
            reward = jp.exp(-dist)
        else:
            reward = success

        if "steps" in state.info.keys():
            seed = state.info["seed"] + jp.where(state.info["steps"], 0, 1)
        else:
            seed = state.info["seed"] + 1

        if self._continuing_task:
            goal_rng = jax.random.PRNGKey(seed)
            new_goal_xy = self._sample_noisy_goal_xy(goal_rng)
            q_after = pipeline_state.q
            q_after = q_after.at[2:4].set(
                jp.where(success > 0, new_goal_xy, q_after[2:4])
            )
            qd_after = pipeline_state.qd.at[2:4].set(0.0)
            try:
                pipeline_state = pipeline_state.replace(q=q_after, qd=qd_after)
            except AttributeError:
                pipeline_state = pipeline_state.tree_replace({"q": q_after, "qd": qd_after})
            obs = self._get_obs(pipeline_state)
            done = jp.array(0.0, dtype=jp.float32)
        else:
            obs = obs_before_goal_reset
            done = success

        state.metrics.update(
            reward=reward,
            success=success,
            success_easy=success_easy,
            dist=dist,
            distance_from_origin=jp.linalg.norm(ball_xy),
        )
        state.info.update({"seed": seed})

        return state.replace(
            pipeline_state=pipeline_state,
            obs=obs,
            reward=reward,
            done=done,
        )
