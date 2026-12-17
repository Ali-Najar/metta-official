import argparse
from rl2_ppo import add_rl2_ppo_args, train_rl2_ppo

if __name__ == "__main__":
    parser = add_rl2_ppo_args(argparse.ArgumentParser("PyTorch RL2 PPO to Garage TF GaussianGRUPolicy"))
    # Defaults copied from ECET-main/examples/tf/rl2_ppo_metaworld_ml10.py.
    # The implementation is PyTorch, so it uses the PyTorch Gaussian GRU port in
    # rl2_ppo.py, not TensorFlow/Garage internals.
    parser.set_defaults(
        num_envs=50,
        episodes_per_trial=5,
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
        eval_report_lengths=(5, 25),
    )
    args = parser.parse_args()
    train_rl2_ppo("rl2", args)
