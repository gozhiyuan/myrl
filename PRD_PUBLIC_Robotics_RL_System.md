# PRD: Production-Grade Robotics RL System with World Models

## 1. Executive Summary

This repository implements a **production-quality robotics learning system** that demonstrates:

- End-to-end policy training (BC → PPO fine-tuning)
- Rigorous evaluation and statistical testing
- Learned world models for planning, uncertainty estimation, and safety
- Systems engineering best practices (reproducibility, monitoring, deployment)

**Key Differentiator**: This is not a research prototype. It emphasizes **systems rigor, correctness, and production-readiness** — the skills robotics/AI companies actually need but rarely see in candidates.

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
- Model-free RL (BC → PPO)
- Strong evaluation and reproducibility practices
- Lightweight learned world models for dynamics, uncertainty, and safety

---

## 3. Goals and Non-Goals

### 3.1 Primary Goals

- **Build production-quality RL infrastructure** with proper engineering practices
- **Demonstrate world model integration** for uncertainty and safety
- **Create reviewable code** suitable for technical interviews
- **Stay compute-efficient**: CPU-friendly, can run on laptop
- **Ship incrementally**: Working system at each phase

### 3.2 Explicit Non-Goals

❌ Novel RL algorithms  
❌ Large-scale distributed training  
❌ Vision-based policies or video world models  
❌ Real robot hardware deployment  
❌ Genie/generative simulator replication  
❌ Benchmark SOTA results

---

## 4. System Architecture

```
┌─────────────────────────────┐
│   MuJoCo Environments       │
│   (Reacher, Pusher, etc)    │
└──────────────┬──────────────┘
               │
        (s, a, r, s', done)
               │
┌──────────────▼──────────────┐
│  Data Collection Pipeline   │
│  • Episode logging          │
│  • Transition buffering     │
│  • Dataset versioning       │
└───────┬──────────┬──────────┘
        │          │
        │          └─────────────────┐
        │                            │
┌───────▼──────────┐     ┌──────────▼────────┐
│  Policy Learning │     │   World Model     │
│  • BC baseline   │     │   • Ensemble MLPs │
│  • PPO training  │     │   • Uncertainty   │
│  • Fine-tuning   │     │   • Rollout eval  │
└───────┬──────────┘     └──────────┬────────┘
        │                           │
        └────────────┬──────────────┘
                     │
         ┌───────────▼───────────┐
         │   Evaluation Suite    │
         │   • Success metrics   │
         │   • Statistical tests │
         │   • Regression checks │
         │   • Uncertainty analysis │
         └───────────┬───────────┘
                     │
         ┌───────────▼───────────┐
         │   Deployment Demo     │
         │   • ONNX export       │
         │   • Latency benchmark │
         │   • Safety wrapper    │
         └───────────────────────┘
```

---

## 5. Technical Stack

### 5.1 Core Dependencies
- **Python 3.10+**
- **PyTorch 2.0+** (CPU-first, optional GPU)
- **Gymnasium** (environment interface)
- **MuJoCo** (physics simulation)
- **Stable-Baselines3** (PPO implementation)

### 5.2 Systems & Infrastructure
- **Hydra** (configuration management)
- **Weights & Biases** (experiment tracking)
- **pytest** (testing framework)
- **black + ruff** (code formatting)
- **pre-commit** (code quality hooks)
- **GitHub Actions** (CI/CD)

### 5.3 Deployment
- **ONNX Runtime** (inference)
- **Docker** (optional, for reproducibility)

---

## 6. Repository Structure

```
robotics-rl-system/
├── README.md                    # Clear setup + quick start
├── PRD.md                       # This document
├── pyproject.toml              # Project config (uv, setuptools)
├── requirements.txt            # Pinned dependencies
├── .pre-commit-config.yaml
│
├── configs/                     # Hydra configurations
│   ├── config.yaml             # Base config
│   ├── env/
│   │   ├── reacher.yaml
│   │   └── pusher.yaml
│   ├── policy/
│   │   ├── bc.yaml
│   │   └── ppo.yaml
│   ├── world_model/
│   │   └── ensemble.yaml
│   └── eval/
│       └── default.yaml
│
├── scripts/                     # Executable entry points
│   ├── verify_install.py       # Environment & dependency check
│   ├── 01_generate_demos.py
│   ├── 02_train_bc.py
│   ├── 03_train_ppo_scratch.py
│   ├── 04_finetune_bc_to_ppo.py
│   ├── 05_collect_transitions.py
│   ├── 06_train_world_model.py
│   ├── 07_evaluate_policy.py
│   ├── 08_analyze_world_model.py
│   └── 09_export_onnx.py
│
├── src/
│   ├── envs/
│   │   ├── wrappers.py         # Custom env wrappers
│   │   └── registry.py         # Env factory
│   │
│   ├── data/
│   │   ├── collectors.py       # Rollout data collection
│   │   ├── dataset.py          # PyTorch dataset classes
│   │   └── normalization.py    # State/action normalization
│   │
│   ├── policies/
│   │   ├── bc.py               # Behavior cloning trainer
│   │   ├── networks.py         # Policy network architectures
│   │   └── utils.py            # Weight transfer to SB3
│   │
│   ├── world_model/
│   │   ├── ensemble.py         # Ensemble dynamics model
│   │   ├── training.py         # WM training loop
│   │   ├── rollout.py          # Multi-step prediction
│   │   └── uncertainty.py      # Uncertainty quantification
│   │
│   ├── evaluation/
│   │   ├── metrics.py          # Success rate, returns, etc
│   │   ├── statistical.py      # Bootstrap CI, t-tests
│   │   ├── regression.py       # Compare to baselines
│   │   └── visualization.py    # Plotting utilities
│   │
│   ├── deployment/
│   │   ├── onnx_export.py
│   │   ├── inference.py
│   │   └── benchmark.py
│   │
│   └── utils/
│       ├── logging.py          # W&B integration
│       ├── seed.py             # Reproducibility utils
│       └── config.py           # Hydra helpers
│
├── tests/                       # Unit & integration tests
│
├── data/                        # Generated data artifacts
│   ├── demos/                   # Demonstration episodes (HDF5)
│   └── transitions/            # Collected transitions (HDF5)
│
├── checkpoints/                 # Saved model weights
│
└── outputs/                     # Generated artifacts
    ├── logs/
    ├── figures/
    └── evaluations/
```

---

## 7. Three-Phase Development Plan

### Phase 1: Foundation (Weeks 1-3)
**Goal**: Working BC → PPO pipeline with proper evaluation

**Deliverables**:
- ✅ MuJoCo environment setup
- ✅ Demo generation
- ✅ BC training with proper logging
- ✅ PPO baseline from scratch
- ✅ BC → PPO fine-tuning
- ✅ Statistical evaluation framework
- ✅ Basic tests and CI

### Phase 2: World Models (Weeks 4-6)
**Goal**: Add dynamics modeling and uncertainty estimation

**Deliverables**:
- ✅ Transition dataset collection
- ✅ Ensemble dynamics model
- ✅ Uncertainty quantification (epistemic + aleatoric)
- ✅ Multi-step rollout evaluation
- ✅ Uncertainty vs error analysis
- ✅ Optional: Simple safety gating

### Phase 3: Production Polish (Weeks 7-8)
**Goal**: Make it interview-ready

**Deliverables**:
- ✅ ONNX export and deployment
- ✅ Comprehensive documentation
- ✅ Ablation studies
- ✅ Comparison visualizations
- ✅ Optional: Dreamer-lite latent world model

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
- Analyze dynamics predictability
- Estimate uncertainty
- Evaluate compounding error
- Provide safety-aware action confirmation

It is **not** used to replace simulation or train large generative models.

### 9.2 Model Architecture

- Ensemble of K=5 probabilistic MLPs
- Input: concatenated (state, action)
- Output: Gaussian distribution over state delta (Δs)
- Loss: Gaussian negative log likelihood

> **Phase 1 Note**: The initial scaffold implementation uses MSE loss (mean squared error on predicted Δs) rather than Gaussian NLL. Each ensemble member outputs a single deterministic prediction. Gaussian NLL — where each member outputs (mean, log_var) and the loss becomes the negative log-likelihood of the target under the predicted Gaussian — is deferred to Phase 2, at which point aleatoric uncertainty estimation becomes available.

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

### 9.3 Uncertainty Estimation

Two uncertainty sources:
- **Epistemic**: ensemble disagreement
- **Aleatoric**: predicted variance

Combined scalar uncertainty score:
```
u = Var_ensemble(mu) + Mean(predicted_variance)
```

---

## 10. World Model Integration Points

### 10.1 Data Collection
All rollouts (BC, PPO, evaluation) log transitions:
- s_t, a_t, s_{t+1}, r_t, done
- episode_id, timestep, seed, policy_id

### 10.2 Training Order
1. Generate demos
2. Train BC
3. Collect BC rollouts
4. Train world model
5. PPO fine-tuning with optional safety gating

### 10.3 Use Cases

**Rollout Error Analysis:**
- Predict multi-step rollouts using real actions
- Measure error growth vs horizon
- Correlate error with uncertainty

**Safety Gating (Optional):**
- Predict next-state distribution before executing action
- If uncertainty > threshold:
  - Clip action
  - Or fallback to BC policy

---

## 11. Evaluation & Metrics

### 11.1 Policy Metrics
- Mean episodic return
- Success rate
- Constraint violations
- Action saturation
- Variance across seeds

### 11.2 World Model Metrics
- One-step prediction error
- Multi-step rollout error
- Uncertainty vs error correlation
- Calibration (AUC of uncertainty vs error)

### 11.3 Statistical Testing

All comparisons include:
- **Confidence intervals** (bootstrap, N=10000)
- **Multiple seeds** (minimum 3, preferably 5)
- **Significance testing** (paired t-test, α=0.05)
- **Effect sizes** (Cohen's d)

### 11.4 Reporting
- Tables with confidence intervals
- Learning curves with seed bands
- Regression comparison vs previous checkpoints

---

## 12. Reproducibility & Testing

### 12.1 Determinism
- Global seed control
- Config-driven experiments
- Version-pinned dependencies

### 12.2 Tests
- Environment sanity tests
- Deterministic rollout tests
- Training smoke tests
- World model loss regression tests

### 12.3 Reproducibility Checklist

✅ All experiments use fixed seeds  
✅ Configs checked into git  
✅ Dependencies pinned  
✅ Hardware specs documented  
✅ Random state logged  

---

## 13. Deployment Demonstration

- Export trained policy to ONNX
- Run inference via ONNX Runtime (CPU)
- Measure p50 / p95 latency
- Demonstrate safety wrapper integration

---

## 14. Key Design Decisions

### 14.1 Why MuJoCo State-Based?

**Pros**:
- Fast iteration (no vision complexity)
- CPU-friendly
- Industry standard for control research
- Clear dynamics to model

**Cons**:
- Less impressive visually than vision-based
- **Mitigation**: Still valid for robotics companies, emphasize systems over visuals

### 14.2 Why Ensemble World Models?

**Alternatives considered**:
- Single deterministic model: No uncertainty quantification
- Gaussian processes: Too slow for high-dim
- Diffusion models: Overkill, compute-heavy

**Choice**: Ensemble of MLPs
- Efficient uncertainty via disagreement
- Scalable to continuous spaces
- Well-understood in literature

### 14.3 Why BC → PPO?

**This is the industry pattern:**
- BC provides safe initialization
- RL improves beyond demonstrations
- Shows understanding of both imitation and RL

---

## 15. Metrics Dashboard

### Policy Metrics
| Metric | Target | How to Measure |
|--------|--------|----------------|
| Mean Return | >80% optimal | 100 episodes, 5 seeds |
| Success Rate | >90% | Binary task completion |
| Sample Efficiency | <100K steps | Steps to 90% success |
| Action Smoothness | Low variance | Δa variance over trajectory |

### World Model Metrics
| Metric | Target | How to Measure |
|--------|--------|----------------|
| 1-step MSE | <0.01 | Normalized state space |
| 10-step MSE | <0.1 | Multi-step rollout |
| Uncertainty Calibration | AUC>0.8 | Error vs uncertainty correlation |
| Ensemble Disagreement | Informative | Correlates with hard regions |

### System Metrics
| Metric | Target | How to Measure |
|--------|--------|----------------|
| Training Time | <4 hrs (BC+PPO) | Wall-clock on CPU |
| Inference Latency | <10ms p95 | ONNX Runtime |
| Test Coverage | >80% | pytest-cov |
| Documentation | Complete | All scripts have docstrings |

---

## 16. Extensions (Post-Launch)

Once the core system is complete, consider:

**High-value additions**:
- Offline RL datasets (RoboMimic integration)
- Vision-based policies (add CNN encoder)
- Multi-task learning
- Sim-to-real notes (even without hardware)
- Dreamer-lite latent world model

**Community engagement**:
- Record tutorial video
- Write technical blog posts
- Contribute utilities to upstream projects

---

## 17. Contributing

This project welcomes contributions! Areas where help is appreciated:

- Additional environment wrappers
- Improved visualization utilities
- Documentation improvements
- Bug fixes and tests
- New evaluation metrics

Please see `CONTRIBUTING.md` for guidelines.

---

## 18. Acknowledgments

This project builds on excellent work from:
- **Stable-Baselines3**: RL implementations
- **CleanRL**: Clean, educational RL code
- **Gymnasium**: Environment interface
- **MuJoCo**: Physics simulation

---

## 19. License

MIT License - See `LICENSE` file for details.

---

## 20. Citation

If you use this codebase in your research or projects, please cite:

```bibtex
@software{robotics_rl_system,
  author = {[Your Name]},
  title = {Production-Grade Robotics RL System with World Models},
  year = {2024},
  url = {https://github.com/[your-username]/robotics-rl-system}
}
```

---

## 21. Contact

- GitHub: [@your-username]
- Email: your.email@example.com
- Twitter: @your-handle

For questions or discussions, please open an issue on GitHub.

---

## 22. Implementation Status

### 22.1 Phase 1 Status (Scaffold Complete)

| Component | Status | Notes |
|-----------|--------|-------|
| Project config (pyproject.toml, requirements.txt) | Done | Uses uv, setuptools.build_meta |
| Directory structure | Done | src/ prefix layout per PRD |
| src/utils/ (seed, config, logging) | Done | W&B wrapper is no-op until wandb login |
| Hydra configs | Done | 7 YAML files under configs/ |
| src/envs/ (registry, wrappers) | Done | TransitionLoggerWrapper, NormalizeObservationWrapper |
| src/data/ (dataset, collectors, normalization) | Done | BCDataset, TransitionDataset, HDF5 I/O |
| src/policies/ (networks, bc, utils) | Done | BCPolicy MLP, BCTrainer, transfer_weights_to_sb3 |
| src/world_model/ (ensemble, training, rollout, uncertainty) | Done | MSE loss, early stopping, epistemic uncertainty |
| src/evaluation/ (metrics, statistical, regression, visualization) | Done | Bootstrap CI, paired t-test, Cohen's d |
| src/deployment/ (onnx_export, inference, benchmark) | Done | ONNX export, PolicyInference, latency benchmark |
| Scripts (verify_install + 01-09) | Done | All support --help and --fast |
| Tests (22 tests) | Done | ~5s on CPU, all passing |

### 22.2 Known Deviations from Original Spec

| Item | Spec Says | Implementation | Rationale |
|------|-----------|---------------|-----------|
| Layout | README used flat (envs/, rl/) | src/ prefix | PRD is primary spec |
| Script names | README lacked numeric prefix | 01_ through 09_ prefixes | Explicit ordering |
| Policy module | README said rl/ | src/policies/ | PRD is primary spec |
| World model loss | Gaussian NLL | MSE | Simpler for Phase 1 scaffold |
| Safety gating | Full implementation | Deferred | Phase 2 |
| Demo generator | Scripted expert | Random policy placeholder | Needs scripted expert for real results |
| Package manager | pip | uv | User preference |
| onnxscript | Not mentioned | Required dependency | torch>=2.10 needs it for ONNX export |

### 22.3 Next Steps (Priority Order)

#### High Priority
1. **Write scripted expert policy for Reacher** — Current demo generator uses random actions. Need a goal-directed controller (move toward target) as described in 02_IMITATION_LEARNING.md. This is required for meaningful BC training results.
2. **Full pipeline run** — Run all scripts without --fast (100 demos, 50 BC epochs, 100K PPO timesteps) to validate end-to-end with real training.
3. **Git commit** — All scaffold code is uncommitted.

#### Phase 2
4. **Gaussian NLL loss** — Upgrade world model from MSE to Gaussian negative log-likelihood. Each ensemble member outputs (mean, log_var) and loss becomes NLL. Enables aleatoric uncertainty estimation.
5. **Safety gating module** (`src/world_model/safety.py`) — Implement SafetyGate class following design in 05_SAFETY_GATING.md: constraint checking, uncertainty thresholds, intervention strategies (action blocking, clipping, fallback to BC).
6. **Aleatoric uncertainty** — With Gaussian NLL, combine epistemic (ensemble disagreement) and aleatoric (predicted variance): u = Var_ensemble(mu) + Mean(predicted_variance).

#### Phase 3
7. **GitHub Actions CI** — pytest on push, ruff check, black --check
8. **W&B integration** — Connect logging wrapper to actual W&B runs for experiment tracking
9. **Coverage reporting** — Add pytest-cov, target >80%
10. **Scripted expert for Pusher-v4** — Second environment to validate generalization
11. **Notebooks** — Analysis notebooks (deferred from Phase 1)
12. **Documentation cleanup** — Update guides 00-06 code examples with actual import paths
