# Quick Start Guide (30 Minutes)

Get your robotics learning system running end-to-end in half an hour. This guide walks you through training a robot arm to reach a target using imitation learning, reinforcement learning, and world models.

## What You'll Accomplish

By the end of this guide, you'll have:
- A robot policy trained from demonstrations
- That policy improved through reinforcement learning
- A world model that predicts robot dynamics
- An ONNX export ready for deployment

## Prerequisites

**System Requirements:**
- Python 3.10 or later
- [uv](https://docs.astral.sh/uv/) package manager
- 8GB RAM minimum
- Any CPU (no GPU needed!)
- 2GB free disk space

**Time Required:**
- Setup: 5 minutes
- Training: 20 minutes on CPU
- Evaluation: 5 minutes

## Step 1: Installation (5 minutes)

Clone the repository and install dependencies using `uv`:

```bash
git clone https://github.com/yourusername/robotics-rl-system.git
cd robotics-rl-system
uv sync --extra dev
```

**Verify installation:**
```bash
uv run python scripts/verify_install.py
```

You should see:
```
PyTorch installed (2.x.x)
Gymnasium installed (0.29.x)
MuJoCo installed (3.x.x)
Stable-Baselines3 installed (2.x.x)
All systems ready!
```

## Step 2: Generate Demonstrations (3 minutes)

First, we need some example behavior for the robot to imitate:

```bash
uv run python scripts/01_generate_demos.py --num-episodes 100 --output data/demos/demos.h5
```

**What's happening?** The script runs a policy in the environment and records state-action pairs as training data. Note: the current implementation uses a random policy as a placeholder for an expert. For meaningful learning results, a scripted expert policy is needed (see Phase 2 in the PRD).

Use `--fast` for a quick smoke test (5 episodes):
```bash
uv run python scripts/01_generate_demos.py --fast --output data/demos/demos.h5
```

**Success check:** Your `data/demos/` folder should contain `demos.h5`.

## Step 3: Train Behavior Cloning Policy (4 minutes)

Now teach the robot to imitate those demonstrations:

```bash
uv run python scripts/02_train_bc.py --demo-path data/demos/demos.h5 --epochs 50
```

**What's happening?** The neural network learns to predict actions from states using supervised learning. Think of it like teaching the robot by showing examples.

Use `--fast` for a quick test:
```bash
uv run python scripts/02_train_bc.py --demo-path data/demos/demos.h5 --fast
```

**Success check:** Loss should decrease over training and the checkpoint file should be saved.

## Step 4: Improve with Reinforcement Learning (8 minutes)

Now let the robot practice and improve. There are two options:

### Option A: Train PPO from Scratch

Train a policy using pure reinforcement learning (no demonstrations):

```bash
uv run python scripts/03_train_ppo_scratch.py --total-timesteps 100000
```

**What's happening?** The robot tries actions, gets rewards for reaching targets, and learns entirely from trial-and-error.

Use `--fast` for a quick test.

### Option B: Fine-tune BC with PPO (Recommended)

Start from your BC policy and improve it with RL -- the best of both worlds:

```bash
uv run python scripts/04_finetune_bc_to_ppo.py --total-timesteps 50000
```

**What's happening?** The robot starts with the behavior it learned from demonstrations and then practices to get even better. This typically converges faster than training from scratch.

Use `--fast` for a quick test.

## Step 5: Train World Model (3 minutes)

Train a model that predicts what happens when the robot takes actions. This is a two-step process:

### Step 5a: Collect Transition Data

First, gather experience from the environment:

```bash
uv run python scripts/05_collect_transitions.py --num-episodes 100
```

Use `--fast` for a quick test.

### Step 5b: Train the World Model

Then train the world model on the collected data:

```bash
uv run python scripts/06_train_world_model.py --epochs 50
```

**What's happening?** Neural networks learn to predict the next robot state given the current state and action. Their disagreement tells us when the model is uncertain about its predictions.

Use `--fast` for a quick test.

**Success check:** One-step prediction error should decrease over training.

## Step 6: Evaluate (3 minutes)

Test your trained policy:

```bash
uv run python scripts/07_evaluate_policy.py --num-episodes 50
```

Use `--fast` for a quick test.

**Expected output:** You'll see per-episode rewards and summary statistics showing how well the policy performs.

## Step 7: Analyze and Export (2 minutes)

Analyze the world model and export your policy for deployment:

```bash
uv run python scripts/08_analyze_world_model.py
uv run python scripts/09_export_onnx.py --benchmark
```

Both scripts support the `--fast` flag.

The analysis script examines world model predictions and uncertainty. The export script converts your trained policy to ONNX format and optionally benchmarks inference speed.

## What Just Happened?

You've built a complete robotics learning pipeline:

1. **Imitation Learning (BC):** Robot learned basic behavior from demonstrations
2. **Reinforcement Learning (PPO):** Robot practiced and improved through trial-and-error
3. **World Models:** Robot can now predict outcomes of its actions
4. **Deployment Ready:** Policy exported to ONNX for fast inference

## Next Steps

Now that you've seen the system work end-to-end, dive deeper:

- **Understand the components:** Read `01_OVERVIEW.md` for architecture details
- **Improve imitation learning:** Read `02_IMITATION_LEARNING.md` for BC optimization
- **Tune PPO:** Read `03_PPO_TRAINING.md` for RL hyperparameter guidance
- **Explore world models:** Read `04_WORLD_MODELS.md` for model-based RL details
- **Add safety gating:** Read `05_SAFETY_GATING.md` to prevent dangerous actions
- **Deploy to a real robot:** Read `06_DEPLOYMENT.md` for ONNX export and deployment

## Troubleshooting

**"BC policy doesn't improve"**
- Check that demos were generated correctly (`data/demos/demos.h5` exists and is non-empty)
- Remember: the demo generator currently uses a random policy, so BC performance will be limited until a scripted expert is implemented

**"PPO not improving"**
- Try increasing `--total-timesteps` to 200000
- Check reward scaling in `configs/policy/ppo.yaml`
- Make sure the environment is configured correctly in `configs/env/reacher.yaml`

**"World model predictions are poor"**
- Ensure you have enough transitions (collect more episodes with `scripts/05_collect_transitions.py`)
- Check that transitions include diverse states (not just successful episodes)
- Try increasing the number of training epochs

**"Everything runs too slowly"**
- Use the `--fast` flag on any script for a quick smoke test
- Reduce `--num-episodes` for demos and transitions
- Reduce `--total-timesteps` for PPO

**"ONNX export fails"**
- Make sure you have a trained policy checkpoint available
- Check that the `onnx` package is installed (included with `--extra dev`)

## Configuration

All experiments use configuration files in `configs/`. The quick start uses:
- `configs/env/reacher.yaml` - Environment settings
- `configs/policy/bc.yaml` - Behavior cloning architecture and hyperparameters
- `configs/policy/ppo.yaml` - PPO training configuration

To customize, edit these files or override via command line flags. All scripts accept `--fast` for quick smoke testing.

## Learning Path

Depending on your goals, here's where to go next:

**For Research/Experimentation:**
1. Start with `01_OVERVIEW.md` - Understand the full architecture
2. Read `04_WORLD_MODELS.md` - Deep dive on model-based RL
3. Experiment with different algorithms and hyperparameters

**For Production Deployment:**
1. Read `05_SAFETY_GATING.md` - Implement safety checks
2. Read `06_DEPLOYMENT.md` - Export to ONNX, deploy on robot
3. Study `TROUBLESHOOTING.md` - Handle real-world edge cases

**For Better Performance:**
1. Read `02_IMITATION_LEARNING.md` - Collect better demos
2. Read `03_PPO_TRAINING.md` - Tune hyperparameters
3. Experiment with different network architectures

Congratulations! You've successfully built a robotics learning system. Time to explore and customize it for your specific needs.
