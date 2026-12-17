# METTA: Memory-Enhanced Test-Time Adaptation for Meta-Reinforcement Learning

Official implementation of **METTA (ICLR 2027)**.

[Paper (arXiv)](https://arxiv.org/abs/2610.31656) · [OpenReview](https://openreview.net/forum?id=3cwBYY7fmm)

Ali Najar, Hosein Hasani, Amir Kooshan Fattah, Yasamin Rajabi, and Mahdieh Soleymani Baghshah

## Repository structure

Each experiment folder is self-contained. Run training commands from the corresponding folder so that local imports resolve correctly.

| Folder | Benchmarks |
| --- | --- |
| `metaworld/` | Meta-World: `ML1`, `ML10`, `ML45` |
| `pointmaze/` | sparse-reward PointMaze: `POINTMAZE_POS`, `POINTMAZE_WALLS` |
| `mujoco/` | MuJoCo: `HalfCheetahVel` |

## Training METTA

Use `train.py` for the main method. Where available, `train_multicore.py` provides a multiprocessing version of the Meta-World/PointMaze training interface.

### Meta-World

```bash
# ML10
python train.py --task_set ML10 --seed 1 --run_root ../runs/metaworld

# ML1 (Push)
python train.py --task_set ML1 --env_name push-v3 --seed 1 --run_root ../runs/ml1_push
```

Use `--task_set ML45` for ML45. The `--env_name` argument is primarily used with ML1.

### PointMaze

```bash
# Goal-position generalization
python train.py \
  --task_set POINTMAZE_POS \
  --pointmaze_pos_layout rooms9 \
  --pointmaze_backend numpy \
  --seed 1 \
  --run_root ../runs/pointmaze \
  --no-pointmaze_include_goal \
  --no-eval_plot_paths
```

### MuJoCo

```bash
python train.py --task_set HalfCheetahVel --seed 1 --run_root ../runs/halfcheetah_vel
```

## Model variants and ablations

In `metaworld/` and `pointmaze/`, append the following arguments to the training command to configure the memory architecture or aggregation mechanism.

| Variant | Arguments |
| --- | --- |
| TTT-MLP | `--sequence_model ttt --ttt_layer_type mlp` |
| TTT-Linear | `--sequence_model ttt --ttt_layer_type linear` |
| TTT without online updates | `--sequence_model ttt --disable_ttt_online_update` |
| GRU | `--sequence_model gru` |
| Mamba | `--sequence_model mamba` |
| Linear Transformer | `--sequence_model linear_transformer` |
| No cross-episode aggregation | `--aggregator_type none` |
| EMA aggregation | `--aggregator_type ema` |
| Attention aggregation | `--aggregator_type attn` |
| Disable current-state projection | `--no_state_proj` |

## Citation

```bibtex
@article{najar2026metta,
  title   = {METTA: Memory-Enhanced Test-Time Adaptation for Meta-Reinforcement Learning},
  author  = {Najar, Ali and Hasani, Hosein and Fattah, Amir Kooshan and Rajabi, Yasamin and Soleymani Baghshah, Mahdieh},
  journal = {arXiv preprint arXiv:2610.31656},
  year    = {2026},
  url     = {https://arxiv.org/abs/2610.31656}
}
```
