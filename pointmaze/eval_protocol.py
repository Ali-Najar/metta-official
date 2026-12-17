"""Pinned task/reset protocol shared by METTA, ECET and TrMRL evaluation only."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np


def load_manifest(path):
    raw = Path(path).read_bytes()
    manifest = json.loads(raw)
    if manifest.get('format') != 'metta_pointmaze_eval_v1' or not manifest.get('samples'):
        raise ValueError('Invalid or empty PointMaze evaluation manifest')
    return manifest, hashlib.sha256(raw).hexdigest()


def fixed_sampler_from_manifest(sampler_cls, classes, tasks, seed, args, max_episode_steps):
    manifest, digest = load_manifest(args.pointmaze_eval_manifest)
    index = int(seed) - int(args._pointmaze_eval_base_seed)
    if not 0 <= index < len(manifest['samples']):
        raise ValueError('Evaluation worker index is outside the manifest')
    rec = manifest['samples'][index]
    found = [t for t in tasks if int(t.task_id) == int(rec['task_id'])]
    if len(found) != 1:
        raise ValueError('Manifest task is absent or ambiguous in the configured held-out task pool')
    task = found[0]
    for key in ['layout', 'start_cell', 'goal_cell']:
        if np.asarray(getattr(task, key)).tolist() != rec[key]:
            raise ValueError('Manifest/task mismatch: '+key)
    for key in ['pointmaze_backend', 'pointmaze_start_goal_noise', 'pointmaze_success_threshold',
                'pointmaze_include_goal', 'pointmaze_reward_type', 'pointmaze_success_mode', 'pointmaze_action_scale']:
        if getattr(args, key) != manifest['environment'][key]:
            raise ValueError('Manifest/environment mismatch: '+key)

    if int(max_episode_steps or args.rollout_steps) != int(manifest['environment']['rollout_steps']):
        raise ValueError('Manifest/environment mismatch: rollout_steps')

    class FixedSampler(sampler_cls):
        def sample_new_task(self, env_name=None):
            # Ignore random class assignment: this worker is pinned to a named task.
            return super().sample_new_task(task.env_name)

        def reset(self, **kwargs):
            kwargs['seed'] = int(rec['reset_seed'])
            obs, info = self.env.reset(**kwargs)
            for key, expected in [('agent_xy', 'start_xy'), ('goal_xy', 'goal_xy')]:
                if not np.allclose(info[key], rec[expected], rtol=0, atol=1e-6):
                    raise RuntimeError('Fixed evaluation reset disagrees with manifest: '+key)
            info.update(eval_manifest_sha256=digest, sample_id=rec['sample_id'],
                        reset_seed=int(rec['reset_seed']), fixed_eval=True)
            return obs, info

    return FixedSampler(
        classes={task.env_name: classes[task.env_name]}, tasks=[task], seed=int(rec['reset_seed']),
        max_episode_steps=max_episode_steps or args.rollout_steps,
        include_goal=args.pointmaze_include_goal, success_threshold=args.pointmaze_success_threshold,
        start_goal_noise=args.pointmaze_start_goal_noise, reward_type=args.pointmaze_reward_type,
        success_mode=args.pointmaze_success_mode, backend=args.pointmaze_backend,
        action_scale=getattr(args, 'pointmaze_action_scale', 1.0))


def add_protocol_args(parser):
    parser.add_argument('--pointmaze_eval_manifest', type=str, default=None,
                        help='Pin eval tasks and exact reset coordinates to a shared JSON manifest. Training is unchanged.')
    parser.add_argument('--pointmaze_exploration_metrics', action='store_true',
                        help='Record pre-success coverage and consecutive-episode overlap for every evaluation task.')
    return parser
