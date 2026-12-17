import argparse
import math
from reference_meta_ppo_common import add_common_args, train_reference_meta_ppo

if __name__ == "__main__":
    parser = add_common_args(argparse.ArgumentParser("Paper-matched native PyTorch TrMRL RL2PPO"))
    # Defaults matched to the official transformers-metarl README command for
    # MetaWorld TrMRL and the paper's training description. The older uploaded
    # ECET fork has a separate transformer_mem.py with different defaults; those
    # are still available by overriding CLI flags manually.
    parser.set_defaults(
        num_envs=50,
        num_updates=5000,
        episodes_per_trial=5,
        rollout_steps=500,
        d_model=32,
        nhead=4,
        num_encoder_layers=4,
        dim_feedforward=128,
        dropout=0.0,
        obs_horizon=5,
        discount=0.99,
        gae_lambda=0.95,
        lr_clip_range=0.2,
        policy_lr=5e-5,
        vf_lr=5e-5,
        minibatch_size=32,
        max_opt_epochs=10,
        center_adv=False,
        positive_adv=False,
        policy_ent_coeff=0.0,
        entropy_method="regularized",
        use_softplus_entropy=True,
        learn_std=True,
        tfixup=True,
        remove_ln=True,
        output_weights_scale=0.01,
        eval_report_lengths=(1, 5, 10),
        sampler_chunk_size=0,
        value_grad_clip=0.0,
    )
    parser.add_argument("--target_total_steps", type=int, default=0,
                        help="Optional convenience override: if >0 and --num_updates is omitted, choose updates to reach about this many Meta-World steps. The reference TrMRL script uses n_epochs=5000, so the default here is 0.")
    args = parser.parse_args()

    # Optional convenience override if you want to specify a target step budget.
    # The official paper/source command otherwise uses n_epochs=5000 and
    # meta_batch_size=25 for MetaWorld.
    if args.num_updates is None:
        if args.target_total_steps and args.target_total_steps > 0:
            steps_per_update = int(args.num_envs) * int(args.episodes_per_trial) * int(args.rollout_steps)
            args.num_updates = max(1, int(math.ceil(args.target_total_steps / steps_per_update)))
        else:
            args.num_updates = 5000

    train_reference_meta_ppo("trmrl", args)
