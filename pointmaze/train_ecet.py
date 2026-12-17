import argparse
import math
from reference_meta_ppo_common import add_common_args, train_reference_meta_ppo

if __name__ == "__main__":
    parser = add_common_args(argparse.ArgumentParser("Reference-equivalent native PyTorch ECET RL2PPO"))
    # Defaults copied from ECET-main/examples/torch/transformer_ep_s.py.
    # episode_per_task=25 controls the RL2 trial length.
    # num_episodes=5 controls ECET cross-episode memory length in that script.
    parser.set_defaults(
        num_envs=None,
        num_updates=None,
        episodes_per_trial=5,
        ecet_num_memory_episodes=25,
        rollout_steps=500,
        d_model=32,
        nhead=4,
        dim_feedforward=128,
        discount=0.99,
        gae_lambda=0.95,
        lr_clip_range=0.2,
        policy_lr=5e-5,
        vf_lr=5e-5,
        minibatch_size=32,
        max_opt_epochs=10,
        center_adv=False,
        positive_adv=False,
        policy_ent_coeff=0.02,
        entropy_method="regularized",
        learn_std=False,
        tfixup=False,
        remove_ln=False,
        eval_report_lengths=(5, 25),
        sampler_chunk_size=0,
        value_grad_clip=0.0,
    )
    parser.add_argument("--target_total_steps", type=int, default=0,
                        help="Optional convenience override: if >0 and --num_updates is omitted, choose updates to reach about this many Meta-World steps. The reference ECET script uses n_epochs=5000, so the default here is 0.")
    parser.add_argument("--paper_ecet_memory", action="store_true",
                        help="Use ECET paper-style E=25 memory episodes. Off by default because the supplied reference script defaults to num_episodes=5.")
    args = parser.parse_args()

    # ECET paper/reference setup for Meta-World: meta-batch 100 for ML1/ML10 and 180 for ML45.
    # Users can still override --num_envs explicitly for cheaper debug runs.
    if args.num_envs is None:
        args.num_envs = 180 if args.task_set == "ML45" else 50

    if args.paper_ecet_memory:
        args.ecet_num_memory_episodes = 25

    if args.num_updates is None:
        if args.target_total_steps and args.target_total_steps > 0:
            steps_per_update = int(args.num_envs) * int(args.episodes_per_trial) * int(args.rollout_steps)
            args.num_updates = max(1, int(math.ceil(args.target_total_steps / steps_per_update)))
        else:
            args.num_updates = 5000

    train_reference_meta_ppo("ecet", args)
