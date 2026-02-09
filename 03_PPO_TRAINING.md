# Reinforcement Learning with PPO

This guide explains how to fine-tune your behavior cloning policy using Proximal Policy Optimization (PPO). After reading this, you'll understand how PPO improves upon imitation learning and how to train it effectively on your robotics tasks.

## Quick Reference

**Prerequisites:** BC policy trained (`checkpoints/bc_policy.pt`)  
**Time Required:** 2-4 hours on CPU, 20-60 minutes on GPU  
**Key Script:** `scripts/03_train_ppo_scratch.py` and `scripts/04_finetune_bc_to_ppo.py`
**Output:** Improved policy in `checkpoints/ppo_scratch.zip` and `checkpoints/ppo_finetuned.zip`
**Success Metrics:** Reward improvement >20% over BC baseline, stable learning curves

## Why PPO After Behavior Cloning?

Your BC policy gives the robot basic competence by imitating demonstrations, but it has limitations. It can only be as good as the demonstrations it saw and struggles when encountering situations not covered in the training data. Reinforcement learning addresses these limitations by letting the robot practice the task itself, receiving rewards for good performance and learning from its own experience.

PPO (Proximal Policy Optimization) is our RL algorithm of choice because it balances performance with stability. Unlike older policy gradient methods that could take unstable large updates and crash the policy, PPO uses a clipping mechanism to ensure updates are moderate. This makes it reliable enough for robotics where we can't afford the policy to suddenly start commanding dangerous actions.

The key insight is starting PPO from your BC policy rather than random initialization. This gives PPO a huge head start—it begins from a policy that already knows the basics, so it can focus on refinement rather than discovering everything from scratch. This approach is used throughout the industry, from OpenAI's language model alignment (they use PPO to fine-tune after supervised learning) to robotic manipulation research.

## Understanding PPO

PPO works by iteratively collecting experience with the current policy, then updating the policy to increase expected reward. The special sauce is the clipped objective function that prevents the policy from changing too much in a single update.

In simple terms, PPO says: "Try to make actions that led to high rewards more likely, but don't change the policy so drastically that it becomes unrecognizable from what we just used to collect this data." This constraint prevents the policy from over-optimizing on a single batch of experience and keeps training stable.

The algorithm alternates between two phases. First, the rollout phase where the current policy interacts with the environment for a certain number of steps, collecting states, actions, and rewards. Second, the update phase where we use this collected data to compute gradients and update the policy network. This pattern repeats for thousands of iterations until the policy converges to high performance.

## Step-by-Step Training

### Step 1: Load BC Policy as Initialization

Start by loading your trained BC checkpoint. We'll use its weights to initialize the PPO policy:

```python
import torch
from stable_baselines3 import PPO

# Load BC checkpoint
bc_checkpoint = torch.load('checkpoints/bc_policy.pt')

# Create PPO model
model = PPO('MlpPolicy', env, verbose=1, seed=42)

# Load BC weights into PPO policy
model.policy.load_state_dict(bc_checkpoint['model_state_dict'])
print("Initialized PPO from BC checkpoint")
```

**Implementation note:** In our system, weight transfer is handled by `src.policies.utils.transfer_weights_to_sb3()`:
```python
from src.policies.utils import load_policy, transfer_weights_to_sb3
from stable_baselines3 import PPO
bc_policy = load_policy("checkpoints/bc_policy.pt", obs_dim=11, action_dim=2)
model = PPO("MlpPolicy", env, policy_kwargs={"net_arch": [256, 256]}, seed=42)
transfer_weights_to_sb3(bc_policy, model)
```
Run with: `uv run python scripts/04_finetune_bc_to_ppo.py --fast`

Verify the initialization worked by running a few test episodes. The PPO policy should immediately perform as well as your BC policy since they're using the same weights at this point.

### Step 2: Configure PPO Hyperparameters

PPO has several important hyperparameters that control training behavior. Here are recommended starting values for robotics tasks:

```python
model = PPO(
    'MlpPolicy',
    env,
    learning_rate=3e-4,       # Standard for PPO
    n_steps=2048,              # Steps to collect before each update
    batch_size=64,             # Minibatch size for updates
    n_epochs=10,               # Passes over data per update
    gamma=0.99,                # Discount factor for rewards
    clip_range=0.2,            # PPO clipping parameter
    ent_coef=0.01,             # Entropy bonus for exploration
    verbose=1
)
```

**Implementation note:** These defaults are configured in `configs/policy/ppo.yaml`.

The learning rate of 3e-4 works well for most tasks. If training is unstable, reduce to 1e-4. If progress is too slow, you could try 1e-3, though this risks instability.

The number of steps per update (n_steps) determines how much experience we collect before each policy update. Larger values give more stable gradient estimates but slower updates. 2048 is a good middle ground.

Entropy coefficient encourages exploration by rewarding policy randomness. Without it, the policy might become overconfident and stop exploring potentially better actions. A small value like 0.01 maintains some exploration without being disruptive.

### Step 3: Set Up Logging and Callbacks

Tracking training progress is crucial for diagnosing issues and knowing when to stop:

```python
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback

# Save checkpoints during training
checkpoint_callback = CheckpointCallback(
    save_freq=10000,
    save_path='checkpoints/',
    name_prefix='ppo'
)

# Evaluate periodically
eval_callback = EvalCallback(
    eval_env,
    best_model_save_path='checkpoints/best/',
    log_path='logs/',
    eval_freq=5000,
    deterministic=True,
    render=False
)
```

### Step 4: Train the Policy

Now start the training loop. PPO will collect experience and update iteratively:

```python
# Train for 100K steps (adjust based on task complexity)
model.learn(
    total_timesteps=100000,
    callback=[checkpoint_callback, eval_callback]
)

# Save final model
model.save('checkpoints/ppo_final.pt')
```

During training, monitor the console output. You should see metrics like mean reward, policy loss, and value loss. The reward should generally trend upward, though some oscillation is normal.

Training time varies by environment complexity and hardware. Simple tasks might converge in 50K-100K steps (taking an hour on CPU with parallel environments). Complex tasks could need 500K-1M steps.

### Step 5: Evaluate Performance

After training completes, evaluate your improved policy:

```python
from stable_baselines3.common.evaluation import evaluate_policy

mean_reward, std_reward = evaluate_policy(
    model, 
    eval_env, 
    n_eval_episodes=100
)

print(f"PPO Performance: {mean_reward:.2f} +/- {std_reward:.2f}")

# Compare to BC baseline
bc_model = load_bc_policy('checkpoints/bc_policy.pt')
bc_reward, bc_std = evaluate_policy(bc_model, eval_env, n_eval_episodes=100)

improvement = (mean_reward - bc_reward) / bc_reward * 100
print(f"Improvement over BC: {improvement:.1f}%")
```

A successful training should show 20-50% improvement over the BC baseline. If improvement is minimal, the BC policy might already be near-optimal, or PPO might need more training time or better hyperparameters.

## Common Patterns and Tips

**Start from BC, not random.** We can't emphasize this enough. Random initialization requires enormously more samples to learn and often results in unsafe exploration. Always use your BC policy as the starting point.

**Use parallel environments for speed.** PPO benefits greatly from collecting experience from multiple environments in parallel. Use SubprocVecEnv for CPU parallelization:

```python
from stable_baselines3.common.vec_env import SubprocVecEnv

def make_env():
    return gym.make('YourEnv-v0')

env = SubprocVecEnv([make_env for _ in range(8)])
```

**Monitor entropy.** If entropy drops to near zero early in training, the policy became too deterministic and stopped exploring. Increase ent_coef to maintain exploration.

**Be patient with convergence.** Unlike supervised learning where loss drops steadily, RL training is noisy. The reward might bounce around for a while before trending upward. Let it train for at least 100K steps before judging.

## Next Steps

Run the training scripts:
- PPO from scratch: `uv run python scripts/03_train_ppo_scratch.py --fast`
- BC to PPO fine-tuning: `uv run python scripts/04_finetune_bc_to_ppo.py --fast`

With a trained PPO policy in hand, you're ready to build the world model that will enable predictive safety. Read **04_WORLD_MODELS.md** to learn how to train dynamics models on your collected experience.

For deployment information, see **06_DEPLOYMENT.md**. For debugging issues, consult **TROUBLESHOOTING.md**.
