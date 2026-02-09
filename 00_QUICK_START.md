# Quick Start Guide (30 Minutes)

Get your robotics learning system running end-to-end in half an hour. This guide walks you through training a robot arm to reach a target using imitation learning, reinforcement learning, and world models.

## What You'll Accomplish

By the end of this guide, you'll have:
- ✅ A robot policy trained from demonstrations
- ✅ That policy improved through reinforcement learning
- ✅ A world model that predicts robot dynamics
- ✅ A safety system that prevents dangerous actions

## Prerequisites

**System Requirements:**
- Python 3.10 or later
- 8GB RAM minimum
- Any CPU (no GPU needed!)
- 2GB free disk space

**Time Required:**
- Setup: 5 minutes
- Training: 20 minutes on CPU
- Evaluation: 5 minutes

## Step 1: Installation (5 minutes)

Clone the repository and install dependencies:

```bash
git clone https://github.com/yourusername/robotics-rl-system.git
cd robotics-rl-system

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

**Verify installation:**
```bash
python scripts/verify_install.py
```

You should see:
```
✓ PyTorch installed (2.x.x)
✓ Gymnasium installed (0.29.x)
✓ MuJoCo installed (3.x.x)
✓ Stable-Baselines3 installed (2.x.x)
✓ All systems ready!
```

## Step 2: Generate Expert Demonstrations (3 minutes)

First, we need some example behavior for the robot to imitate. We'll use a scripted policy to generate demonstrations:

```bash
python scripts/01_generate_demos.py \
    --env Reacher-v4 \
    --num_episodes 100 \
    --output data/demos/reacher_demos.hdf5
```

**What's happening?** A simple controller moves the robot arm to random targets, and we record these movements as training data.

**Expected output:**
```
Generating demonstrations...
Episode 1/100: Reward=6.42, Length=50
Episode 50/100: Reward=7.21, Length=50
Episode 100/100: Reward=6.89, Length=50
✓ Saved 100 demos to data/demos/reacher_demos.hdf5
Average reward: 6.94 ± 0.83
```

**Success check:** Your `data/demos/` folder should contain `reacher_demos.hdf5` (about 5MB).

## Step 3: Train Behavior Cloning Policy (4 minutes)

Now teach the robot to imitate those demonstrations:

```bash
python scripts/02_train_bc.py \
    --demos data/demos/reacher_demos.hdf5 \
    --output checkpoints/bc_policy.pt \
    --epochs 50
```

**What's happening?** The neural network learns to predict expert actions from states using supervised learning. Think of it like teaching the robot by showing examples.

**Expected output:**
```
Training BC policy...
Epoch 10/50: Loss=0.045, Val Loss=0.052
Epoch 20/50: Loss=0.021, Val Loss=0.028
Epoch 50/50: Loss=0.008, Val Loss=0.012
✓ Saved policy to checkpoints/bc_policy.pt
Final validation loss: 0.012
```

**Success check:** Loss should drop below 0.02 and the checkpoint file should exist.

**Quick test:**
```bash
python scripts/visualize_policy.py --checkpoint checkpoints/bc_policy.pt
```

You should see the robot arm reaching toward targets smoothly (not perfectly, but reasonably).

## Step 4: Improve with Reinforcement Learning (8 minutes)

Now let the robot practice and improve beyond the demonstrations:

```bash
python scripts/03_train_ppo.py \
    --init_policy checkpoints/bc_policy.pt \
    --output checkpoints/ppo_policy.pt \
    --total_timesteps 100000
```

**What's happening?** The robot tries actions, gets rewards for reaching targets, and learns from trial-and-error. It starts from your BC policy and gets better through practice.

**Expected output:**
```
Training PPO...
Timestep 10000: Mean Reward=4.2, Success Rate=42%
Timestep 50000: Mean Reward=6.8, Success Rate=68%
Timestep 100000: Mean Reward=8.1, Success Rate=81%
✓ Saved policy to checkpoints/ppo_policy.pt
```

**Success check:** Reward should improve by at least 20% from BC baseline. Success rate should exceed 75%.

## Step 5: Train World Model (3 minutes)

Train a model that predicts what happens when the robot takes actions:

```bash
python scripts/04_train_world_model.py \
    --transitions data/transitions/ppo_rollouts.hdf5 \
    --output checkpoints/world_model.pt \
    --ensemble_size 5
```

**What's happening?** Five neural networks learn to predict the next robot state given current state and action. Their disagreement tells us when the model is uncertain.

**Expected output:**
```
Training world model ensemble...
Model 1/5: Train Loss=0.003, Val Loss=0.004
Model 2/5: Train Loss=0.003, Val Loss=0.004
...
✓ Saved ensemble to checkpoints/world_model.pt
One-step prediction error: 0.004 ± 0.001
```

**Success check:** One-step error should be below 0.01.

## Step 6: Evaluate Everything (3 minutes)

Test your complete system:

```bash
python scripts/05_evaluate_system.py \
    --policy checkpoints/ppo_policy.pt \
    --world_model checkpoints/world_model.pt \
    --num_episodes 50
```

**Expected output:**
```
Running evaluation...

Policy Performance:
  Mean Reward: 8.12 ± 0.67
  Success Rate: 81.2%
  Average Steps: 48.3

World Model Accuracy:
  1-step error: 0.004
  5-step error: 0.021
  10-step error: 0.089

Safety Analysis:
  High uncertainty states: 3.2% of timesteps
  Predicted failures: 2 (actual: 1)
  
✓ Evaluation complete. Results saved to outputs/eval_results.json
```

## Step 7: Visualize Results (2 minutes)

Generate plots and visualizations:

```bash
python scripts/06_visualize_results.py \
    --results outputs/eval_results.json \
    --output outputs/figures/
```

This creates:
- `learning_curves.png` - How reward improved during training
- `world_model_accuracy.png` - Prediction error over time
- `uncertainty_analysis.png` - Where the model was uncertain

**Look at the plots:** You should see clear improvement from BC to PPO, and world model predictions that match reality closely.

## What Just Happened?

You've built a complete robotics learning pipeline:

1. **Imitation Learning (BC):** Robot learned basic behavior from examples → 68% success
2. **Reinforcement Learning (PPO):** Robot practiced and improved → 81% success  
3. **World Models:** Robot can now predict outcomes of its actions
4. **Safety Ready:** System knows when it's uncertain and should be cautious

## Next Steps

Now that you've seen the system work end-to-end, dive deeper:

- **Understand the components:** Read `01_OVERVIEW.md` for architecture details
- **Improve performance:** Read `02_IMITATION_LEARNING.md` for BC optimization
- **Add safety gating:** Read `05_SAFETY_GATING.md` to prevent dangerous actions
- **Deploy to real robot:** Read `06_DEPLOYMENT.md` for ONNX export and deployment

## Troubleshooting

**"BC policy fails immediately"**
- Check that demos were generated correctly (`data/demos/reacher_demos.hdf5` exists)
- Verify demo quality: `python scripts/debug_demos.py --demos data/demos/reacher_demos.hdf5`

**"PPO not improving"**
- Make sure BC initialization worked (check `--init_policy` path)
- Try increasing `--total_timesteps` to 200000
- Check reward scaling in config

**"World model predictions are terrible"**
- Ensure you have enough transitions (at least 50K)
- Check that transitions include diverse states (not just successful episodes)
- Try increasing ensemble size to 7

**"Everything runs too slowly"**
- Reduce `--num_episodes` for demos (50 is enough)
- Reduce `--total_timesteps` for PPO (50K for quick tests)
- Use fewer parallel environments in config

## Configuration

All experiments use configuration files in `configs/`. The quick start uses:
- `configs/env/reacher.yaml` - Environment settings
- `configs/policy/default.yaml` - Policy architecture
- `configs/training/quick.yaml` - Fast training for testing

To customize, edit these files or override via command line:
```bash
python scripts/03_train_ppo.py --total_timesteps 200000 --learning_rate 0.0005
```

## Success Criteria Summary

After completing this quick start, you should have:

✅ **BC Policy:** Validation loss < 0.02, achieves 65-70% success  
✅ **PPO Policy:** Mean reward > 8.0, achieves >75% success  
✅ **World Model:** One-step error < 0.01, ten-step error < 0.1  
✅ **All checkpoints saved** in `checkpoints/`  
✅ **Evaluation results** in `outputs/`  

If any of these fail, check the troubleshooting section or see `TROUBLESHOOTING.md` for detailed debugging.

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

Congratulations! You've successfully built a production-grade robotics learning system. Time to explore and customize it for your specific needs.
