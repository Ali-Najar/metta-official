from eval_protocol import add_protocol_args
import argparse


def parse_hidden_sizes(value):
    """Parse hidden-size CLI strings.

    Examples:
      --policy_hidden_sizes 64,64  -> (64, 64)
      --policy_hidden_sizes 64     -> (64,)
      --policy_hidden_sizes 0      -> ()   # linear head
      --policy_hidden_sizes none   -> ()   # linear head
    """
    if value is None:
        return ()
    value = str(value).strip().lower()
    if value in ["", "0", "none", "linear", "[]", "()"]:
        return ()
    return tuple(int(x.strip()) for x in value.split(",") if x.strip())


def parse_int_list(value):
    """Parse comma-separated integer lists, e.g. 5,25."""
    if value is None:
        return None
    value = str(value).strip().lower()
    if value in ["", "none", "0"]:
        return None
    return tuple(int(x.strip()) for x in value.split(",") if x.strip())


def get_args():
    parser = argparse.ArgumentParser(description="TTT-ECET PPO Training")

    parser.add_argument(
        "--task_set",
        type=str,
        default="ML1",
        choices=["ML1", "ML10", "ML45", "POINTMAZE", "POINTMAZE_POS", "POINTMAZE_WALLS"],
        help=(
            "MetaWorld benchmark or custom PointMaze benchmark. "
            "POINTMAZE is an alias for POINTMAZE_POS."
        ),
    )

    parser.add_argument(
        "--env_name",
        type=str,
        default="push-v3",
        help=(
            "MetaWorld env name. Ignored for custom PointMaze task sets; "
            "use --pointmaze_pos_layout for the fixed-layout PointMaze set."
        ),
    )

    if hasattr(argparse, "BooleanOptionalAction"):
        parser.add_argument(
            "--pointmaze_include_goal",
            action=argparse.BooleanOptionalAction,
            default=True,
            help=(
                "For custom PointMaze, keep the goal position in observations, matching "
                "the supplied Brax/MJX point_maze.py. Use --no-pointmaze_include_goal "
                "to mask the last two goal coordinates."
            ),
        )
    else:
        parser.add_argument(
            "--pointmaze_include_goal",
            dest="pointmaze_include_goal",
            action="store_true",
            default=True,
            help="Keep the goal position in PointMaze observations. This is the default.",
        )
        parser.add_argument(
            "--no-pointmaze_include_goal",
            dest="pointmaze_include_goal",
            action="store_false",
            help="Mask the last two goal coordinates from PointMaze observations.",
        )

    parser.add_argument(
        "--pointmaze_train_tasks",
        type=int,
        default=50,
        help="Number of finite custom PointMaze train variations.",
    )
    parser.add_argument(
        "--pointmaze_test_tasks",
        type=int,
        default=50,
        help="Number of finite custom PointMaze test variations disjoint from train.",
    )
    parser.add_argument(
        "--pointmaze_task_seed",
        type=int,
        default=0,
        help="Seed used only for deterministic custom PointMaze train/test task splits.",
    )
    parser.add_argument(
        "--pointmaze_pos_layout",
        type=str,
        default="rooms9",
        choices=["rooms9", "open9", "cross9"],
        help="Fixed hand-designed layout for POINTMAZE_POS / POINTMAZE.",
    )
    parser.add_argument(
        "--pointmaze_wall_train_layouts",
        type=str,
        default="four_rooms_a,four_rooms_b,bottleneck_a,ladder_a,umaze_a",
        help=(
            "Comma-separated wall layout classes used for POINTMAZE_WALLS training. "
            "Default uses five seen wall types. Use 'all' only for debugging; "
            "train/test wall classes must be disjoint."
        ),
    )
    parser.add_argument(
        "--pointmaze_wall_test_layouts",
        type=str,
        default="pillars_a",
        help=(
            "Comma-separated held-out wall layout classes used for POINTMAZE_WALLS evaluation. "
            "Default is one unseen wall type: pillars_a."
        ),
    )
    parser.add_argument(
        "--pointmaze_plusplus",
        action="store_true",
        help="Use the ++ benchmark: train on base grids, but evaluate on 2x upscaled test grids.",
    )
    parser.add_argument(
        "--pointmaze_min_path_len",
        type=int,
        default=5,
        help="Minimum shortest-path cell distance for generated start-goal variations.",
    )
    parser.add_argument(
        "--pointmaze_goals_per_start",
        type=int,
        default=5,
        help=(
            "Generate multiple valid goal positions for each selected PointMaze start cell. "
            "Default 5 means a 50-task train split uses about 10 starts with 5 goals each, "
            "so start position alone cannot identify the hidden goal. Use 1 for the old random pair split."
        ),
    )
    parser.add_argument(
        "--pointmaze_reward_type",
        type=str,
        default="sparse",
        choices=["sparse", "dense"],
        help="Custom PointMaze reward: sparse success reward or dense exp(-distance).",
    )
    parser.add_argument(
        "--pointmaze_success_mode",
        type=str,
        default="terminate",
        choices=["terminate", "continue"],
        help=(
            "PointMaze success handling. 'terminate': first success gives reward once, "
            "then the env enters an absorbing no-physics state and PPO masks later steps. "
            "'continue': episode continues and the agent can receive follow-up reward while near the same goal."
        ),
    )
    parser.add_argument(
        "--pointmaze_success_threshold",
        type=float,
        default=0.5,
        help="Distance threshold used to create success metrics and sparse reward for custom PointMaze.",
    )
    parser.add_argument(
        "--pointmaze_start_goal_noise",
        type=float,
        default=0.25,
        help="Uniform reset/goal noise scale passed to the Brax/MJX PointMaze reset, matching the sample default.",
    )

    parser.add_argument(
        "--pointmaze_backend",
        type=str,
        default="numpy",
        choices=["numpy", "mjx"],
        help=(
            "PointMaze backend. The default 'numpy' backend avoids JAX/Brax/MJX "
            "compilation and the optional MuJoCo-Warp import warnings. Use 'mjx' "
            "only when you explicitly want the Brax/MJX physics backend."
        ),
    )
    parser.add_argument(
        "--pointmaze_action_scale",
        type=float,
        default=1.0,
        help="Optional extra scale applied inside PointMazeTaskSamplerEnv for older probe scripts. Keep 1.0 for the main trainer.",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--num_envs", type=int, default=50, help="Number of parallel environments during training.")
    parser.add_argument(
        "--num_env_workers",
        type=int,
        default=0,
        help=(
            "Number of subprocess workers for train_multicore.py. Each worker owns a batch "
            "of envs. Use 0 for auto based on SLURM_CPUS_PER_TASK/os.cpu_count. "
            "Ignored by train.py."
        ),
    )
    parser.add_argument(
        "--eval_num_env_workers",
        type=int,
        default=0,
        help=(
            "Number of subprocess workers for evaluation in train_multicore.py. Use 0 for auto. "
            "Set this lower than --eval_num_tasks to avoid launching too many processes."
        ),
    )
    parser.add_argument(
        "--env_start_method",
        type=str,
        default="fork",
        choices=["fork", "spawn", "forkserver"],
        help="Multiprocessing start method used by train_multicore.py.",
    )
    parser.add_argument("--trial_length", type=int, default=5, help="Episodes per trial and episode-memory slots.")
    parser.add_argument("--rollout_steps", type=int, default=500, help="Steps per episode.")
    parser.add_argument("--random_task_sample", action="store_true", help="Sample training task classes independently instead of balancing per update.")

    parser.add_argument("--agent_mode", type=str, default="agent_rl2", choices=["agent_v1", "agent_v2", "agent_rl2"])

    parser.add_argument(
        "--sequence_model",
        type=str,
        default="ttt",
        choices=["ttt", "gru", "mamba", "linear_transformer"],
        help=(
            "Sequence modeling block inside the main agent. "
            "ttt keeps the existing TTT block; gru replaces only the within-episode "
            "sequence encoder with a GRU for ablation while keeping the rest of the "
            "policy, value head, episode aggregation, PPO rollout format, and inputs unchanged."
        ),
    )
    parser.add_argument("--disable_ttt_online_update", "--no_ttt_online_update",
                        dest="ttt_online_updates", action="store_false", default=True,
                        help="Disable fast-weight writes in BOTH training and evaluation; keep slow weights trainable.")
    parser.add_argument("--mamba_backend", choices=["auto", "cuda", "torch"], default="auto")
    parser.add_argument("--mamba_d_state", type=int, default=16)
    parser.add_argument("--mamba_d_conv", type=int, default=4)
    parser.add_argument("--mamba_expand", type=int, default=2)

    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--num_hidden_layers", type=int, default=2)
    parser.add_argument("--num_attention_heads", type=int, default=1)
    parser.add_argument("--mini_batch_size", type=int, default=4)
    parser.add_argument("--ttt_layer_type", type=str, default="mlp", choices=["linear", "mlp"])

    parser.add_argument(
        "--context_episode_sample_mode",
        type=str,
        default="uniform",
        choices=["uniform", "recent", "last"],
        help=(
            "How to choose previous episodes when --ppo_context_episode_sample > 0. "
            "uniform = random previous episodes; recent = higher probability for newer episodes; "
            "last = use the most recent K previous episodes. Sampled indices are sorted chronologically."
        ),
    )

    parser.add_argument(
        "--policy_hidden_sizes",
        type=parse_hidden_sizes,
        default=(64,64),
        help="Comma-separated actor hidden sizes. Use 0/none/linear for a linear policy mean head.",
    )
    parser.add_argument(
        "--value_hidden_sizes",
        type=parse_hidden_sizes,
        default=(64,64),
        help="Comma-separated critic hidden sizes. Use 0/none/linear for a linear value head.",
    )
    parser.add_argument(
        "--aggregator_type",
        type=str,
        default="attn",
        choices=["ema", "attn", "linear_attn", "none"],
        help=(
            "ema = recency-weighted EMA over previous episode finals plus current hidden; "
            "attn = current-hidden query attention over previous episode finals."
        ),
    )
    parser.add_argument(
        "--ema_beta",
        type=float,
        default=0.5,
        help="EMA decay for --aggregator_type ema. Higher values keep longer memory.",
    )
    parser.add_argument(
        "--episode_attn_heads",
        type=int,
        default=1,
        help="Number of attention heads for --aggregator_type attn.",
    )
    parser.add_argument(
        "--no_state_proj",
        action="store_false",
        dest="use_state_proj",
        help="Disable ECET-style current-state projection concatenated into the policy/value heads.",
    )
    parser.set_defaults(use_state_proj=True)

    parser.add_argument("--target_env_steps", type=int, default=0,
                        help="Optional valid-transition budget; stop after first complete update reaching it (0 keeps num_updates).")
    parser.add_argument("--num_updates", type=int, default=400)
    parser.add_argument("--ppo_epochs", type=int, default=10)
    parser.add_argument("--ppo_minibatch_envs", type=int, default=10, help="Number of trials/envs per PPO minibatch.")
    parser.add_argument(
        "--ppo_minibatch_steps",
        type=int,
        default=0,
        help="Number of ordered timesteps per PPO optimizer step. Use 0 to train on the whole episode chunk.",
    )
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument(
        "--normalize_advantage_by_class",
        action="store_true",
        help=(
            "Normalize PPO advantages separately within each sampled task class instead of using one global "
            "rollout mean/std. Labels are used only for loss scaling, not as policy inputs."
        ),
    )
    parser.add_argument(
        "--normalize_reward_by_class",
        action="store_true",
        help=(
            "Normalize rewards for PPO training targets with one running reward normalizer per task class. "
            "The policy/TTT prev_reward input still uses the raw environment reward."
        ),
    )

    parser.add_argument(
        "--log_rollout_learning_signal",
        action="store_true",
        help=(
            "Log per-task rollout learning-signal diagnostics to "
            "rollout_task_learning_signal.csv and print the compact signal table. "
            "Disabled by default because it adds CSV I/O and extra CPU work."
        ),
    )
    parser.add_argument("--clip_epsilon", type=float, default=0.2)
    parser.add_argument("--ent_coef", type=float, default=0.0)
    parser.add_argument("--vf_coef", type=float, default=0.5)
    parser.add_argument("--max_grad_norm", type=float, default=10.0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--log_ppo_class_diagnostics",
        action="store_true",
        help=(
            "Log per-task-class PPO loss and diagnostic gradient norms to "
            "ppo_task_class_diagnostics.csv. This is disabled by default because "
            "it adds extra autograd calls and CSV I/O."
        ),
    )
    parser.add_argument("--min_std", type=float, default=0.1)
    parser.add_argument("--max_std", type=float, default=1.5)
    parser.add_argument("--init_std", type=float, default=0.5)
    parser.add_argument(
        "--squash_actions",
        action="store_true",
        help=(
            "Use tanh-squashed Gaussian actions for PPO. The environment receives "
            "tanh(raw_action), while PPO stores raw pre-tanh actions and uses the "
            "correct tanh log-probability correction."
        ),
    )
    parser.add_argument(
        "--squash_logprob_eps",
        type=float,
        default=1e-6,
        help="Numerical epsilon for tanh-squashed Gaussian log-prob correction.",
    )
    parser.add_argument(
        "--action_scale",
        type=float,
        default=1.0,
        help=(
            "Scale applied after tanh when --squash_actions is set: "
            "env_action = action_scale * tanh(raw_action). Use <= 1.0."
        ),
    )

    parser.add_argument("--eval_interval", type=int, default=5, help="Evaluate every N updates.")
    parser.add_argument("--eval_num_tasks", type=int, default=100, help="Sample this many eval variations.")
    parser.add_argument("--eval_num_trials", type=int, default=1, help="Number of evaluation trials per vectorized eval worker.")
    parser.add_argument(
        "--eval_trial_length",
        type=int,
        default=25,
        help="Number of episodes to run per evaluation trial. If omitted, uses --trial_length.",
    )
    parser.add_argument(
        "--eval_report_lengths",
        type=parse_int_list,
        default=(5,25),
        help="Comma-separated prefix lengths to summarize from one eval rollout, e.g. 5,25.",
    )

    if hasattr(argparse, "BooleanOptionalAction"):
        parser.add_argument(
            "--eval_plot_paths",
            action=argparse.BooleanOptionalAction,
            default=True,
            help=(
                "For PointMaze evaluation, save one trajectory figure per eval showing "
                "all episodes from one sampled trial on the same axes. Use "
                "--no-eval_plot_paths to disable."
            ),
        )
    else:
        parser.add_argument(
            "--eval_plot_paths",
            dest="eval_plot_paths",
            action="store_true",
            default=True,
            help="Save PointMaze evaluation trajectory plots. This is the default.",
        )
        parser.add_argument(
            "--no-eval_plot_paths",
            dest="eval_plot_paths",
            action="store_false",
            help="Disable PointMaze evaluation trajectory plots.",
        )
    parser.add_argument(
        "--eval_plot_env_idx",
        type=int,
        default=0,
        help="First eval vector-env index to plot for PointMaze trajectory diagnostics.",
    )
    parser.add_argument(
        "--eval_plot_num_tasks",
        type=int,
        default=1,
        help=(
            "Number of PointMaze eval task samples to plot each eval. "
            "Plots env indices eval_plot_env_idx ... eval_plot_env_idx+N-1."
        ),
    )
    parser.add_argument(
        "--num_save_rollout_path",
        type=int,
        default=0,
        help=(
            "For PointMaze training, save one actual training-rollout trajectory plot "
            "per task class every N updates. Use 0 to disable."
        ),
    )

    parser.add_argument("--comment", type=str, default="")

    parser.add_argument("--run_root", type=str, default="csv_outputs", help="Root directory for numbered run folders.")
    parser.add_argument("--run_name", type=str, default="", help="Optional base name for this run.")

    parser.add_argument(
        "--ppo_context_episode_sample",
        type=int,
        default=0,
        help=(
            "If >0, sample this many previous episodes as context for a current chunk instead of "
            "forwarding all previous episodes. Use 0 to use all previous episodes."
        ),
    )

    add_protocol_args(parser)
    args = parser.parse_args()

    if args.eval_trial_length is None:
        args.eval_trial_length = args.trial_length

    if args.eval_report_lengths is None:
        args.eval_report_lengths = (args.eval_trial_length,)
    else:
        seen = set()
        cleaned = []
        for length in args.eval_report_lengths:
            if length <= 0:
                raise ValueError("All --eval_report_lengths must be positive.")
            if length not in seen:
                seen.add(length)
                cleaned.append(length)
        args.eval_report_lengths = tuple(cleaned)

    if max(args.eval_report_lengths) > args.eval_trial_length:
        raise ValueError(
            f"max(eval_report_lengths)={max(args.eval_report_lengths)} is larger than "
            f"eval_trial_length={args.eval_trial_length}. Increase --eval_trial_length."
        )

    if not (0.0 <= args.ema_beta <= 1.0):
        raise ValueError("--ema_beta must be between 0 and 1 inclusive.")
    if args.episode_attn_heads <= 0:
        raise ValueError("--episode_attn_heads must be positive.")
    if args.ppo_context_episode_sample < 0:
        raise ValueError("--ppo_context_episode_sample must be non-negative.")
    if args.pointmaze_train_tasks <= 0 or args.pointmaze_test_tasks <= 0:
        raise ValueError("--pointmaze_train_tasks and --pointmaze_test_tasks must be positive.")
    if args.pointmaze_min_path_len <= 0:
        raise ValueError("--pointmaze_min_path_len must be positive.")
    if args.pointmaze_goals_per_start <= 0:
        raise ValueError("--pointmaze_goals_per_start must be positive.")
    if args.pointmaze_success_threshold <= 0.0:
        raise ValueError("--pointmaze_success_threshold must be positive.")
    if args.pointmaze_start_goal_noise < 0.0:
        raise ValueError("--pointmaze_start_goal_noise must be non-negative.")
    if args.eval_plot_env_idx < 0:
        raise ValueError("--eval_plot_env_idx must be non-negative.")
    if args.eval_plot_num_tasks <= 0:
        raise ValueError("--eval_plot_num_tasks must be positive.")
    if args.target_env_steps < 0:
        raise ValueError("--target_env_steps must be non-negative.")
    if args.num_save_rollout_path < 0:
        raise ValueError("--num_save_rollout_path must be non-negative.")

    if min(args.mamba_d_state, args.mamba_d_conv, args.mamba_expand) <= 0:
        raise ValueError("Mamba dimensions must be positive")
    if args.sequence_model != "ttt" and not args.ttt_online_updates:
        raise ValueError("TTT online-update ablation requires --sequence_model ttt")
    return args
