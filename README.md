# Robotics RL System

Production-grade robotics learning system combining imitation learning, reinforcement learning, and ensemble world models.

## Overview

This system implements a three-stage pipeline for training robot policies:

1. **Behavior Cloning (BC)** — Learn an initial policy from demonstrations via supervised learning
2. **PPO Fine-Tuning** — Improve the BC policy through reinforcement learning
3. **World Model** — Train an ensemble dynamics model for uncertainty estimation and safety analysis

The system runs entirely on CPU using MuJoCo state-based environments (Reacher, Pusher).

## Quick Start

```bash
# Install dependencies (requires Python 3.10+)
uv sync --extra dev

# Verify everything works
uv run python scripts/verify_install.py

# Run all tests
uv run pytest tests/
```

## Pipeline

Run the scripts in order. Use `--fast` for quick smoke tests.

```bash
# 1. Generate demonstration data
uv run python scripts/01_generate_demos.py --fast
# Default demo policy is scripted (use --policy random for smoke-only baselines)

# 2. Train BC policy
uv run python scripts/02_train_bc.py --fast

# 3. Train PPO from scratch (baseline comparison)
uv run python scripts/03_train_ppo_scratch.py --fast

# 4. Fine-tune BC policy with PPO
uv run python scripts/04_finetune_bc_to_ppo.py --fast

# 5. Collect transitions from trained policy
uv run python scripts/05_collect_transitions.py --checkpoint checkpoints/ppo_finetuned.zip --fast
# (also supports BC checkpoints, e.g. checkpoints/bc_policy.pt)

# 6. Train ensemble world model
uv run python scripts/06_train_world_model.py --fast

# 7. Evaluate policy with statistical metrics
uv run python scripts/07_evaluate_policy.py --checkpoint checkpoints/ppo_finetuned.zip --fast
# (also supports BC checkpoints, e.g. checkpoints/bc_policy.pt)

# 8. Analyze world model predictions & uncertainty
uv run python scripts/08_analyze_world_model.py

# 9. Export to ONNX and benchmark inference latency
uv run python scripts/09_export_onnx.py --checkpoint checkpoints/ppo_finetuned.zip --benchmark
# (supports both BC .pt and PPO .zip checkpoints)
```

Drop `--fast` for full-scale training runs. All scripts support `--help`.

## Project Structure

```
src/
├── envs/           # Environment factory and wrappers
├── data/           # Datasets, normalization, data collectors
├── policies/       # BC policy network and trainer
├── world_model/    # Ensemble dynamics model, training, rollout, uncertainty
├── evaluation/     # Metrics, statistical tests, regression, visualization
├── deployment/     # ONNX export, inference, latency benchmarking
└── utils/          # Seed management, Hydra config, W&B logging

configs/            # Hydra YAML configs (env, policy, world_model, eval)
scripts/            # Numbered entry-point scripts
tests/              # pytest suite (22 tests, ~5s on CPU)
```

## Configuration

All experiments are configured via Hydra YAML files in `configs/`. Override any parameter from the CLI:

```bash
uv run python scripts/02_train_bc.py --epochs 100 --lr 1e-4 --hidden-size 512
```

## Key Design Decisions

- **MSE loss** for world model (Gaussian NLL deferred to Phase 2)
- **Ensemble of 5 MLPs** with SiLU activation and LayerNorm for dynamics modeling
- **Bootstrap CI, paired t-test, Cohen's d** for rigorous policy comparison
- **ONNX Runtime** for deployment with p50/p95 latency benchmarking
- Safety gating module deferred to Phase 2

See [CHANGELOG.md](CHANGELOG.md) for all deviations from the original spec documents.

## Tech Stack

- PyTorch 2.x, Gymnasium, MuJoCo, Stable-Baselines3
- Hydra (config), W&B (logging), h5py (data)
- ONNX + ONNX Runtime (deployment)
- pytest, black, ruff, pre-commit (dev tooling)
- **uv** for package management

## License

MIT
