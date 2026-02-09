# PRD: Robotics Policy Learning Systems with World Models

## 1. Executive Summary

This repository implements a **production-style robotics learning system** that demonstrates how robotic policies are:

- trained (offline imitation → online RL),
- evaluated reliably,
- monitored for regression,
- augmented with **learned world models** for planning, safety, and analysis,
- and prepared for deployment.

The project intentionally focuses on **systems rigor and correctness**, not algorithm novelty or large-scale compute.

The target audience is robotics and frontier AI teams that need **trustworthy learning pipelines** rather than research-only prototypes.

---

## 2. Motivation

Modern robotics learning systems face three recurring problems:

1. **Policy training is brittle**
   - Performance varies heavily by seed and reward scaling
   - Improvements are often not statistically meaningful

2. **Evaluation is weak**
   - Success metrics are inconsistent
   - Regressions go unnoticed
   - Offline vs online performance diverges

3. **Real-world interaction is expensive**
   - Robots cannot explore freely
   - Unsafe actions must be filtered
   - Simulation is imperfect

This repository addresses these issues by combining:
- model-free RL (BC → PPO),
- strong evaluation and reproducibility practices,
- and **lightweight learned world models** to reason about dynamics, uncertainty, and safety.

---

## 3. Goals and Non-Goals

### 3.1 Goals

- Demonstrate **industry-standard robotics learning pipelines**
- Emphasize **reproducibility, evaluation, and regression detection**
- Use **CPU-friendly**, state-based environments
- Integrate **world models** in a realistic, scoped way
- Provide clean artifacts suitable for code review and interviews

### 3.2 Non-Goals

- No new RL algorithms
- No vision-based or video world models
- No large-scale distributed training
- No real robot hardware deployment
- No attempt to replicate large generative simulators (e.g., Genie-style systems)

---

## 4. Target Use Cases

- Robotics manipulation learning (reach / push style tasks)
- Offline imitation learning
- Model-free vs model-based RL comparison
- Safety gating and uncertainty-aware decision making
- Evaluation tooling for robotics ML teams

---

## 5. System Architecture Overview

```
┌─────────────────────────────┐
│ MuJoCo Simulation Env │
└──────────────┬──────────────┘
│
(s, a, r, s')
│
┌──────────────▼──────────────┐
│ Transition Dataset Logger │
└───────┬─────────┬───────────┘
│ │
│ └──────────────┐
│ │
┌───────▼─────────┐ ┌───────▼─────────┐
│ Policy Learning │ │ World Model │
│ (BC → PPO) │ │ (Dynamics) │
└───────┬─────────┘ └───────┬─────────┘
│ │
└──────────────┬─────────┘
│
┌────────▼────────┐
│ Evaluation & │
│ Regression │
│ Detection │
└─────────────────┘
```


---

## 6. Technology Stack

### 6.1 Core Learning Stack
- Python 3.10+
- PyTorch (CPU)
- Stable-Baselines3 (PPO)
- Gymnasium
- MuJoCo (state-based environments)

### 6.2 Systems & Infrastructure
- Hydra (configuration management)
- Weights & Biases or MLflow (experiment tracking)
- pytest (tests and regression checks)
- black / ruff / pre-commit (code quality)
- Optional: Docker for environment reproducibility

### 6.3 Deployment Demo
- ONNX export
- ONNX Runtime (CPU inference)
- Latency benchmarking scripts

---

## 7. Repository Structure

```
robot-learning-systems/
├── PRD.md
├── README.md
├── pyproject.toml
│
├── configs/ # Hydra configs
│ ├── env/
│ ├── policy/
│ ├── training/
│ ├── eval/
│ └── world_model/
│
├── scripts/
│ ├── generate_demos.py
│ ├── train_bc.py
│ ├── train_ppo.py
│ ├── finetune_bc_to_ppo.py
│ ├── collect_transitions.py
│ ├── train_world_model.py
│ ├── eval_world_model.py
│ ├── evaluate_policy.py
│ └── export_onnx.py
│
├── envs/
│ ├── wrappers.py
│ └── registry.py
│
├── data/
│ ├── transitions/
│ └── dataset_stats.py
│
├── rl/
│ ├── callbacks.py
│ ├── logging.py
│ └── utils.py
│
├── world_model/
│ ├── model_ensemble.py
│ ├── normalization.py
│ ├── rollout.py
│ ├── uncertainty.py
│ └── evaluation.py
│
├── eval/
│ ├── metrics.py
│ ├── regression.py
│ └── reports.py
│
├── tests/
│ ├── test_envs.py
│ ├── test_determinism.py
│ ├── test_training_smoke.py
│ └── test_world_model.py
│
├── reports/
│ ├── plots/
│ └── tables/
│
└── docs/
├── experiment_design.md
├── debugging_rl.md
├── sim_to_real_notes.md
└── world_models.md
```


---

## 8. Policy Learning Pipeline

### 8.1 Task Definition
- MuJoCo reach / push environments
- Low-dimensional state observations
- Continuous action space

### 8.2 Training Stages

#### Stage 1: Behavior Cloning (BC)
- Supervised learning from demonstration data
- Establish stable baseline policy
- Evaluate success rate and variance

#### Stage 2: PPO from Scratch
- Measure learning speed and stability
- Serve as comparison baseline

#### Stage 3: BC → PPO Fine-Tuning
- Initialize PPO from BC weights
- Improve sample efficiency
- Core robotics learning pattern

---

## 9. World Model Design

### 9.1 Purpose

The world model is used to:
- analyze dynamics predictability,
- estimate uncertainty,
- evaluate compounding error,
- and provide safety-aware action confirmation.

It is **not** used to replace simulation or train large generative models.

---

### 9.2 Model Architecture

- Ensemble of K=5 probabilistic MLPs
- Input: concatenated (state, action)
- Output: Gaussian distribution over state delta (Δs)
- Loss: Gaussian negative log likelihood

**Network:**
- Layers: [256, 256, 256]
- Activation: SiLU or ReLU
- LayerNorm between layers

**Training:**
- Optimizer: AdamW
- Learning rate: 1e-3
- Batch size: 512
- Epochs: 30–80 with early stopping
- CPU-only

---

### 9.3 Uncertainty Estimation

Two uncertainty sources:
- Epistemic: ensemble disagreement
- Aleatoric: predicted variance

Combined scalar uncertainty score: u = Var_ensemble(mu) + Mean(predicted_variance)


---

## 10. World Model Integration Points

### 10.1 Data Collection
- All rollouts (BC, PPO, evaluation) log transitions:
  - s_t, a_t, s_{t+1}, r_t, done
  - episode_id, timestep, seed, policy_id

### 10.2 Training Order
1. Generate demos
2. Train BC
3. Collect BC rollouts
4. Train world model
5. PPO fine-tuning with optional safety gating

---

## 11. World Model Use Cases

### 11.1 Rollout Error Analysis
- Predict multi-step rollouts using real actions
- Measure error growth vs horizon
- Correlate error with uncertainty

### 11.2 Safety Gating (Optional)
- Predict next-state distribution before executing action
- If uncertainty > threshold:
  - clip action
  - or fallback to BC policy

---

## 12. Evaluation & Metrics

### 12.1 Policy Metrics
- Mean episodic return
- Success rate
- Constraint violations
- Action saturation
- Variance across seeds

### 12.2 World Model Metrics
- One-step prediction error
- Multi-step rollout error
- Uncertainty vs error correlation

### 12.3 Reporting
- Tables with confidence intervals
- Learning curves with seed bands
- Regression comparison vs previous checkpoints

---

## 13. Reproducibility & Testing

### Determinism
- Global seed control
- Config-driven experiments
- Version-pinned dependencies

### Tests
- Environment sanity tests
- Deterministic rollout tests
- Training smoke tests
- World model loss regression tests

---

## 14. Deployment Demonstration

- Export trained policy to ONNX
- Run inference via ONNX Runtime (CPU)
- Measure p50 / p95 latency
- Demonstrate safety wrapper integration

---

## 15. Development Milestones

### Phase 1 (Week 1): Foundations
- Repo scaffolding
- PPO training on CPU
- Hydra configs

### Phase 2 (Week 2): Imitation Learning
- Demo generation
- BC training
- Evaluation reports

### Phase 3 (Week 3): World Model
- Transition logging
- Dynamics model training
- Rollout error analysis

### Phase 4 (Week 4): Systems Maturity
- Regression detection
- Tests + CI
- Documentation

### Phase 5 (Optional): Deployment
- ONNX export
- Latency benchmarking
- Safety integration notes

---

## 16. Success Criteria

- All experiments reproducible via config
- Clear evaluation artifacts
- CPU-only execution
- Clean, reviewable code
- World model analysis that informs policy behavior

---

## 17. Resume-Ready Summary

> Designed and implemented a reproducible robotics learning system using MuJoCo, imitation learning, PPO, and learned world models, with strong emphasis on evaluation, uncertainty, and deployment-readiness.

---

## 18. Future Extensions

- Offline RL datasets (D4RL / robomimic)
- ROS2 inference node
- Constraint-aware RL
- Multi-task policy learning


