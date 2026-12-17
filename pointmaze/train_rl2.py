import argparse
from reference_meta_ppo_common import add_common_args, train_reference_meta_ppo

if __name__ == "__main__":
    parser = add_common_args(argparse.ArgumentParser("Closest native PyTorch RL2 PPO to reference implementation TF GaussianGRUPolicy"))
    # Defaults copied from ECET-main/examples/tf/rl2_ppo_metaworld_ml10.py.
    # The implementation is PyTorch, so it uses the native Gaussian GRU port in
    # reference_meta_ppo_common.py, not TensorFlow/reference implementation internals.
    parser.set_defaults(
        num_envs=50,
        episodes_per_trial=10,
        rollout_steps=500,
        rl2_hidden_dim=64,
        discount=0.99,
        gae_lambda=0.95,
        lr_clip_range=0.2,
        policy_lr=2.5e-4,
        vf_lr=2.5e-4,
        minibatch_size=32,
        max_opt_epochs=10,
        center_adv=False,
        positive_adv=False,
        policy_ent_coeff=0.02,
        entropy_method="max",
        stop_entropy_gradient=True,
        learn_std=True,
        tfixup=False,
        remove_ln=False,
        eval_report_lengths=(5, 10),
    )
    args = parser.parse_args()
    train_reference_meta_ppo("rl2", args)
