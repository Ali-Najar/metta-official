"""Exact pre-success exploration metrics, independent of policy and plotting.

Positions include reset (t=0). For success at transition s, the primary metric
uses positions 0,...,s-1; for failure it uses all positions through termination.
Both episode-local and trial-before-first-success coverage are retained.
No absorbing padding, wall cells, or observations after success enter coverage.
"""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np


def xy_to_cell(xy, layout):
    # Match KinematicPointMazeGymEnv._xy_to_cell, including tie-to-even rounding.
    h, w = np.asarray(layout).shape
    x, y = map(float, xy)
    return int(round((h - 1) / 2.0 - y)), int(round(x + (w - 1) / 2.0))


def reachable_free_cells(layout, start):
    a = np.asarray(layout)
    free = set(map(tuple, np.argwhere(a == 0)))
    if start not in free:
        raise ValueError('Reset position does not map to a traversable cell')
    reached, queue = {start}, [start]
    for r, c in queue:
        for p in [(r-1,c), (r+1,c), (r,c-1), (r,c+1)]:
            if p in free and p not in reached:
                reached.add(p); queue.append(p)
    return free, reached


def path_metrics(path, layout, first_success_step=-1):
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or path.shape[1] != 2 or len(path) == 0 or not np.isfinite(path).all():
        raise ValueError('Path must be non-empty, finite, and Nx2')
    if first_success_step != -1 and not 1 <= first_success_step < len(path):
        raise ValueError('first_success_step must be -1 or a recorded transition index')
    raw_cells = [xy_to_cell(p, layout) for p in path]
    free, reachable = reachable_free_cells(layout, raw_cells[0])

    # The original NumPy PointMaze collision code can very rarely accept a
    # diagonal position that maps to a wall: it checks the x-only and y-only
    # slide proposals independently, then applies both coordinates.  Changing
    # the environment dynamics here would make new ablations incomparable with
    # already-completed paper/control runs.  Exploration metrics are auxiliary,
    # so treat such a sample as no movement to a new traversable cell: carry the
    # last valid cell forward.  Wall/out-of-bounds cells never contribute to
    # coverage or trajectory overlap, and we record how often this occurred.
    cells = []
    invalid_cell_samples = 0
    last_valid = raw_cells[0]
    for cell in raw_cells:
        if cell in free:
            last_valid = cell
        else:
            invalid_cell_samples += 1
        cells.append(last_valid)

    stop = first_success_step if first_success_step >= 0 else len(path)
    seen, curve = set(), []
    for t, cell in enumerate(cells):
        if t < stop:
            seen.add(cell)
        curve.append(len(seen)/len(free))
    return dict(cells=cells, raw_cells=raw_cells, visited=seen, free=free, reachable=reachable,
                coverage=curve, coverage_fraction=len(seen)/len(free),
                reachable_coverage_fraction=len(seen)/len(reachable),
                inclusive_coverage_fraction=len(set(cells[:stop+1]))/len(free),
                invalid_cell_samples=invalid_cell_samples,
                stop_step=stop-1)


def overlaps(previous, current, start=None):
    if previous is None:
        return float('nan'), float('nan')
    a, b = set(previous), set(current)
    if start is not None:
        a.discard(start); b.discard(start)
    union = a | b
    # Empty non-start exploration is undefined, not perfect overlap or zero overlap.
    jaccard = len(a & b)/len(union) if union else float('nan')
    containment = len(a & b)/len(b) if b else float('nan')
    return jaccard, containment


def append_csv(path, rows):
    if not rows:
        return
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open('a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if not exists: w.writeheader()
        w.writerows(rows)


class ExplorationRecorder:
    def __init__(self, args, n, update_idx, global_timesteps, plot_dir):
        self.args, self.n = args, n
        self.update_idx, self.global_timesteps = update_idx, global_timesteps
        if plot_dir is None:
            raise ValueError('Exploration metrics require an output directory')
        self.output_dir = Path(plot_dir).parent
        self.previous, self.trial_seen, self.trial_succeeded, self.trial_steps = {}, {}, {}, {}
        self.episode_rows, self.step_rows = [], []
        self.success_records = {}

    def begin_episode(self, positions, task_infos, trial, episode):
        self.trial, self.episode, self.task_infos = int(trial), int(episode), task_infos
        self.paths = [[np.asarray(p[:2], np.float32).copy()] for p in positions]
        self.first_success = np.full(self.n, -1, dtype=int)
        for i in range(self.n):
            key = (self.trial, i)
            self.previous.setdefault(key, None)
            self.trial_seen.setdefault(key, set())
            self.trial_succeeded.setdefault(key, False)
            self.trial_steps.setdefault(key, 0)

    def step(self, positions, successes, active_before):
        for i in np.flatnonzero(active_before):
            self.paths[i].append(np.asarray(positions[i, :2], np.float32).copy())
            if bool(successes[i]) and self.first_success[i] < 0:
                self.first_success[i] = len(self.paths[i])-1

    def end_episode(self):
        for i, path in enumerate(self.paths):
            info, key = self.task_infos[i], (self.trial, i)
            m = path_metrics(path, info['layout'], int(self.first_success[i]))
            prev = self.previous[key]
            jac, contain = overlaps(prev, m['visited'])
            jac_no_start, contain_no_start = overlaps(prev, m['visited'], m['cells'][0])
            before_trial_success = not self.trial_succeeded[key]
            eligible_pair = prev is not None and before_trial_success
            old_trial_seen = set(self.trial_seen[key])
            trial_seen = set(old_trial_seen)
            base = dict(timestep=self.global_timesteps, update=self.update_idx, seed=self.args.seed,
                        eval_round=self.trial, env_index=i, task_id=info.get('task_id'),
                        sample_id=(info.get('sample_id') or f'env{i}'),
                        manifest_sha256=info.get('eval_manifest_sha256', ''), episode=self.episode+1)
            for t, cell in enumerate(m['cells']):
                if before_trial_success and t <= m['stop_step']:
                    trial_seen.add(cell)
                self.step_rows.append(dict(base, interaction_step=t,
                    trial_interaction_step=self.trial_steps[key]+t,
                    coverage_fraction=m['coverage'][t],
                    trial_coverage_fraction=len(trial_seen)/len(m['free']),
                    invalid_cell_sample=int(m['raw_cells'][t] != cell),
                    pre_success=int(t <= m['stop_step']),
                    pre_trial_success=int(before_trial_success and t <= m['stop_step']),
                    episode_success=int(self.first_success[i]>=0)))
            row = dict(base, success=int(self.first_success[i]>=0),
                       first_success_step=int(self.first_success[i]), termination_step=len(path)-1,
                       unique_cells=len(m['visited']), free_cells=len(m['free']),
                       reachable_cells=len(m['reachable']), invalid_cell_samples=m['invalid_cell_samples'],
                       coverage_fraction=m['coverage_fraction'],
                       reachable_coverage_fraction=m['reachable_coverage_fraction'],
                       inclusive_coverage_fraction=m['inclusive_coverage_fraction'],
                       trial_coverage_fraction=len(trial_seen)/len(m['free']),
                       consecutive_jaccard=jac, consecutive_containment=contain,
                       consecutive_jaccard_no_start=jac_no_start,
                       consecutive_containment_no_start=contain_no_start,
                       pre_trial_success_pair=int(eligible_pair),
                       before_first_trial_success=int(before_trial_success))
            self.episode_rows.append(row)
            self.trial_seen[key] = trial_seen
            self.trial_succeeded[key] |= self.first_success[i]>=0
            self.trial_steps[key] += len(path)-1
            self.previous[key] = m['visited']
            self.success_records[(self.trial, i, self.episode)] = int(self.first_success[i])

    def decorate_plot_records(self, records, episodes):
        for i, record in records.items():
            record['episode_first_success_steps'] = [self.success_records[(0,i,e)] for e in range(episodes)]
            record['episode_success'] = [x >= 0 for x in record['episode_first_success_steps']]

    def save(self):
        append_csv(self.output_dir/'exploration_episodes.csv', self.episode_rows)
        append_csv(self.output_dir/'exploration_timesteps.csv', self.step_rows)


def make_recorder(args, n, update_idx, global_timesteps, plot_dir):
    if not getattr(args, 'pointmaze_exploration_metrics', False):
        return None
    if not str(args.task_set).startswith('POINTMAZE'):
        raise ValueError('--pointmaze_exploration_metrics is only valid for PointMaze')
    return ExplorationRecorder(args, n, update_idx, global_timesteps, plot_dir)
