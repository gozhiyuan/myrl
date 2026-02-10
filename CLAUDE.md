# AGENTS.md

## Project Overview

Robotics RL system: BC → PPO → World Model pipeline with evaluation and ONNX deployment.
MuJoCo state-based environments (Reacher-v4, Pusher-v4), CPU-only.

## Commands

```bash
# Install
uv sync --extra dev

# Run tests
uv run pytest tests/

# Run single test file
uv run pytest tests/test_bc_training.py -x

# Lint
uv run ruff check src/

# Format
uv run black src/ tests/ scripts/
```

## Architecture

- `src/` — All source code (package installed as `robotics-rl-system`)
  - `envs/` — `make_env()` factory, `TransitionLoggerWrapper`, `NormalizeObservationWrapper`
  - `data/` — `BCDataset`, `TransitionDataset` (HDF5), `generate_demos()`, `collect_rollouts()`
  - `policies/` — `BCPolicy` (MLP with Tanh output), `BCTrainer`, `transfer_weights_to_sb3()`
  - `world_model/` — `EnsembleDynamicsModel` (K MLPs predicting state deltas), MSE loss, `multistep_rollout()`
  - `evaluation/` — `bootstrap_ci()`, `paired_t_test()`, `cohens_d()`, `compare_policies()`
  - `deployment/` — `export_to_onnx()`, `PolicyInference` (ONNX Runtime), `benchmark_latency()`
  - `utils/` — `set_global_seed()`, Hydra config loader, W&B wrapper
- `configs/` — Hydra YAML files (env, policy, world_model, eval)
- `scripts/` — Numbered entry points (`01_generate_demos.py` through `09_export_onnx.py`)
- `tests/` — 22 pytest tests, ~5s on CPU

## Key Conventions

- Package manager: **uv** (not pip)
- Build backend: `setuptools.build_meta`
- Script names use numeric prefixes for pipeline ordering
- `--fast` flag on all scripts for smoke testing (fewer episodes/epochs)
- `01_generate_demos.py` defaults to `--policy scripted` (`--policy random` is available for quick baselines)
- `05_collect_transitions.py`, `07_evaluate_policy.py`, and `09_export_onnx.py` support both BC checkpoints (`.pt`) and PPO checkpoints (`.zip`)
- PRD is the original spec; code is source of truth when they conflict
- Deviations from docs recorded in `CHANGELOG.md`
- MSE loss for world model (Gaussian NLL deferred to Phase 2)
- Safety gating deferred to Phase 2
- `torch.onnx.export` requires `onnxscript` package (torch >= 2.10)
- Reacher-v4 shows deprecation warning for v5 — this is expected

## Data Flow

```
demos (HDF5) → BC training → BC checkpoint (.pt)
                                    ↓
                              PPO fine-tuning → PPO checkpoint (.zip)
                                    ↓
                            transition collection (HDF5)
                                    ↓
                          world model training → WM checkpoint (.pt)
                                    ↓
                           evaluation / ONNX export
```

## Test Patterns

- Shared fixtures in `tests/conftest.py` (auto-seeds every test with seed=42)
- `reacher_env` fixture uses Reacher-v4 when available, otherwise falls back to Pendulum-v1 for portability
- `demo_h5` / `transition_h5` fixtures generate small HDF5 files in tmp dirs
- `bc_policy` / `ensemble_model` fixtures use hidden_size=64, ensemble_size=2 for speed
- Training tests assert loss decreases over a few epochs
- Deployment tests assert ONNX output matches PyTorch output within atol=1e-5
