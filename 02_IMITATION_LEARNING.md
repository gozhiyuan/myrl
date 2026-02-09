# Imitation Learning (Behavior Cloning)

This guide teaches you how to train a robot policy through imitation learning, also known as behavior cloning. You'll learn how to collect demonstrations, prepare training data, design the policy network, train effectively, and debug common issues.

## Quick Reference

**Prerequisites:** Environment configured, dependencies installed  
**Time Required:** 1-2 hours for first implementation, 30 minutes once familiar  
**Key Scripts:** `scripts/01_generate_demos.py`, `scripts/02_train_bc.py`
**Output:** Trained policy checkpoint in `checkpoints/bc_policy.pt`  
**Success Metrics:** Validation loss < 0.02, policy achieves 65-75% of expert performance

## What is Behavior Cloning?

Behavior cloning treats robot learning as supervised learning. You collect examples of good behavior (demonstrations), then train a neural network to predict what action the expert would take in any given state. The network learns the mapping from observations to actions by minimizing the difference between its predictions and the expert's actual actions.

Think of it like learning to play chess by studying grandmaster games. You see thousands of positions and the moves the expert played, and you learn to recognize patterns—when you see similar positions in your own games, you remember what the expert did and copy that move. You're not reasoning about chess strategy from scratch; you're imitating successful examples.

In robotics, this is incredibly valuable because it gives the robot a reasonable initial policy quickly. Instead of randomly flailing around for thousands of episodes while reinforcement learning figures out the task from scratch, the robot can start with human-like, competent behavior from day one.

## Why Start with Imitation?

You might wonder why we don't just use reinforcement learning from the beginning. The answer is sample efficiency and safety.

Pure reinforcement learning with random initialization means the robot starts knowing nothing. It takes random actions, usually getting poor rewards, and very slowly discovers that certain actions are better than others. This exploration phase can take millions of timesteps, which is expensive in simulation time and completely impractical on real hardware where random actions might damage the robot or environment.

Behavior cloning bypasses this cold start problem. With even just 50-100 demonstration episodes, you can train a policy that performs reasonably well. This jump-start is especially important in robotics where:

Real robot time is expensive. Running millions of exploration episodes on actual hardware is often infeasible due to time, cost, and wear on the robot. Getting a working policy quickly means you can validate the approach before investing in heavy RL training.

Random exploration is dangerous. A randomly initialized robot controller might command maximum torques, slam joints into limits, or collide with objects. Starting from imitation means the robot never exhibits wildly unsafe behavior because it's copying humans who naturally avoid dangerous actions.

Baseline behaviors are well-understood. Many robotics tasks have standard solution approaches known to humans. For example, humans know you need to approach an object before grasping it, or that you should move smoothly rather than jerkily. Capturing this knowledge via demonstration is much faster than having RL rediscover these principles from scratch.

## Step-by-Step Implementation

### Step 1: Collect Expert Demonstrations

The first step is gathering training data. You need a collection of state-action pairs showing what an expert does to accomplish the task. There are several ways to collect these demonstrations, and the choice depends on your setup.

**Method 1: Teleoperation (Real or Sim)**

In teleoperation, a human directly controls the robot using an interface like a game controller, keyboard, VR controllers, or a specialized input device. As the human performs the task, you record the robot's state and the actions commanded at each timestep. This is the most common approach in both research and industry.

For example, you might use a SpaceMouse or Xbox controller to control a robot arm. You map the controller's joystick axes to the robot's joint velocities or end-effector movements. As you guide the robot to pick up objects or reach targets, the system logs every state observation and action command pair. After several successful demonstrations, you have a dataset ready for training.

```python
# Example: Recording teleoperation demos
import gymnasium as gym
import h5py
import numpy as np

env = gym.make('Reacher-v4')
demos = []

for episode in range(num_demo_episodes):
    obs, info = env.reset()
    episode_data = {'observations': [], 'actions': []}
    
    done = False
    while not done:
        # Get action from human input (keyboard, gamepad, etc.)
        action = get_human_action()  # Your teleoperation interface
        
        # Record the state-action pair
        episode_data['observations'].append(obs)
        episode_data['actions'].append(action)
        
        # Execute action in environment
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    
    demos.append(episode_data)

# Save demonstrations to file
save_demonstrations(demos, 'data/demos/teleop_demos.hdf5')
```

The quality of teleoperated demonstrations can vary. Humans aren't perfect controllers—they might overshoot, make small corrections, or occasionally make suboptimal moves. That's usually okay because the neural network will learn the general pattern rather than copying every detail. However, if demonstrations are consistently poor, the resulting policy will be poor too.

**Method 2: Scripted Policies**

If you're working in simulation and the task has a clear algorithmic solution, you can use a scripted policy to generate demonstrations. For example, a "move to target" task can be solved by computing the vector from current position to target and moving along that direction.

```python
# Example: Generating demos with a scripted policy
def scripted_policy(obs):
    # Simple policy: move toward target
    current_pos = obs[:2]
    target_pos = obs[4:6]
    direction = target_pos - current_pos
    direction = direction / np.linalg.norm(direction)  # Normalize
    action = direction * 0.5  # Scale to reasonable velocity
    return action

# Collect demonstrations
demos = []
for episode in range(100):
    obs, info = env.reset()
    episode_data = {'observations': [], 'actions': []}
    
    for step in range(max_steps):
        action = scripted_policy(obs)
        episode_data['observations'].append(obs)
        episode_data['actions'].append(action)
        
        obs, reward, done, truncated, info = env.step(action)
        if done or truncated:
            break
    
    demos.append(episode_data)
```

> **Implementation note:** In our system, demo generation is handled by `src.data.collectors.generate_demos()`. The current implementation uses a random policy as a placeholder. To generate meaningful demonstrations, replace the random sampling with a scripted expert like the one shown above. See `src/data/collectors.py`.

Scripted demonstrations are perfectly consistent and optimal for the algorithm you programmed. The downside is they might not generalize well if the script doesn't handle edge cases, or they might show behavior that's difficult for a neural network to learn (for instance, if the script uses discrete logic that's hard to approximate with smooth function approximation).

**Method 3: Pre-trained Controllers or Optimal Control**

For some tasks, you might have access to an existing controller (like a PID controller for tracking) or optimal control solution (computed via trajectory optimization). You can generate demonstrations by running these controllers and recording their behavior. This is common in robotics research where you might use a model-based planner to generate demo trajectories.

**How Many Demonstrations Do You Need?**

This depends on task complexity and state dimensionality, but as a rough guideline:

Simple tasks (like reaching in 2D) might only need 20-50 demos to capture the pattern. Complex manipulation tasks with many objects might need several hundred demos to cover the variability. Vision-based policies generally need more data than state-based policies because the input space is larger.

You can start small and add more if needed. Train on 50 demos first; if the policy underfits (can't reproduce expert behavior), collect more data. If it overfits (performs well on train states but fails on new situations), you might need more diverse demos rather than just more of the same.

### Step 2: Prepare the Dataset

Once you have raw demonstrations, you need to process them into a format suitable for training. This involves normalization, splitting into train/validation sets, and potentially data augmentation.

**Normalization**

Neural networks train more effectively when inputs and outputs are normalized to similar scales, ideally with zero mean and unit standard deviation. You'll compute statistics from your demonstration dataset and apply them during training.

```python
# Compute normalization statistics from demonstrations
all_observations = np.concatenate([demo['observations'] for demo in demos])
all_actions = np.concatenate([demo['actions'] for demo in demos])

obs_mean = all_observations.mean(axis=0)
obs_std = all_observations.std(axis=0) + 1e-8  # Small epsilon for stability
action_mean = all_actions.mean(axis=0)
action_std = all_actions.std(axis=0) + 1e-8

# Save these for later use during inference
normalization_stats = {
    'obs_mean': obs_mean,
    'obs_std': obs_std,
    'action_mean': action_mean,
    'action_std': action_std
}
np.save('data/normalization_stats.npy', normalization_stats)

# Normalize the data
normalized_obs = (all_observations - obs_mean) / obs_std
normalized_actions = (all_actions - action_mean) / action_std
```

During training, you'll feed normalized observations to the network, which outputs normalized actions. During inference, you'll normalize incoming observations, get the network's output, then denormalize to get actual action commands. The normalization stats become part of your deployment package.

**Train/Validation Split**

Although imitation learning is data-hungry and you want to use all data for training, you should still set aside a small validation set (typically ten to twenty percent) to monitor for overfitting. This validation set should be entire episodes, not random samples, to properly test generalization.

```python
# Split episodes into train and validation
num_val_episodes = int(0.15 * len(demos))
np.random.shuffle(demos)
train_demos = demos[num_val_episodes:]
val_demos = demos[:num_val_episodes]
```

**Creating the Dataset**

PyTorch datasets and dataloaders make batch training efficient. Here's a simple dataset class for BC:

```python
import torch
from torch.utils.data import Dataset, DataLoader

class BCDataset(Dataset):
    def __init__(self, demonstrations, obs_mean, obs_std, action_mean, action_std):
        # Concatenate all demos into flat arrays
        self.observations = np.concatenate([d['observations'] for d in demonstrations])
        self.actions = np.concatenate([d['actions'] for d in demonstrations])
        
        # Normalize
        self.observations = (self.observations - obs_mean) / obs_std
        self.actions = (self.actions - action_mean) / action_std
        
    def __len__(self):
        return len(self.observations)
    
    def __getitem__(self, idx):
        return (
            torch.FloatTensor(self.observations[idx]),
            torch.FloatTensor(self.actions[idx])
        )

# Create datasets and loaders
train_dataset = BCDataset(train_demos, obs_mean, obs_std, action_mean, action_std)
val_dataset = BCDataset(val_demos, obs_mean, obs_std, action_mean, action_std)

train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)
```

> **Implementation note:** Our actual dataset class is at `src.data.dataset.BCDataset`. It loads directly from HDF5 files:
> ```python
> from src.data.dataset import BCDataset
> dataset = BCDataset("data/demos/demos.h5")
> ```

### Step 3: Design the Policy Network

The policy network is a neural network that takes the robot's observation as input and outputs the action to take. For continuous control tasks (most robotics), this is a function approximator that maps continuous states to continuous actions.

**Network Architecture Choices**

For state-based observations (vectors of joint angles, velocities, etc.), a simple multi-layer perceptron (MLP) is usually sufficient. A typical architecture might be:

```python
import torch.nn as nn

class BCPolicy(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_size=256):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_dim),
            nn.Tanh()  # If actions are bounded in [-1, 1]
        )
    
    def forward(self, obs):
        return self.network(obs)
```

> **Implementation note:** Our policy network is at `src.policies.networks.BCPolicy`. It includes dropout for regularization:
> ```python
> from src.policies.networks import BCPolicy
> policy = BCPolicy(obs_dim=11, action_dim=2, hidden_size=256, dropout=0.1)
> ```

This is a simple two-layer network with ReLU activations. The final Tanh ensures outputs are bounded, which is common when action spaces are normalized. For robotics tasks with moderate complexity, networks with 256-512 units per layer typically work well. Going larger doesn't always help and can lead to overfitting on small demo datasets.

For image-based observations, you'll need a convolutional encoder before the fully-connected layers:

```python
class VisionBCPolicy(nn.Module):
    def __init__(self, action_dim):
        super().__init__()
        
        # Convolutional encoder for images
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten()
        )
        
        # Calculate flattened size (depends on input image size)
        # For 84x84 images, this works out to 64*7*7 = 3136
        
        # MLP head
        self.head = nn.Sequential(
            nn.Linear(3136, 512),
            nn.ReLU(),
            nn.Linear(512, action_dim),
            nn.Tanh()
        )
    
    def forward(self, image):
        features = self.encoder(image)
        action = self.head(features)
        return action
```

**Activation Functions**

ReLU is the standard choice for hidden layers. You might see people use other activations like ELU or Swish, but in practice ReLU works fine and is computationally efficient. The output layer's activation depends on your action space. For bounded actions between negative one and one, use Tanh. For unbounded or positive-only actions, you might use no activation or ReLU.

**Regularization**

With limited demonstration data, overfitting is a concern. Adding dropout layers can help:

```python
self.network = nn.Sequential(
    nn.Linear(obs_dim, hidden_size),
    nn.ReLU(),
    nn.Dropout(0.1),  # Drop 10% of activations
    nn.Linear(hidden_size, hidden_size),
    nn.ReLU(),
    nn.Dropout(0.1),
    nn.Linear(hidden_size, action_dim),
    nn.Tanh()
)
```

You can also apply L2 weight decay through the optimizer (shown in the next section). Generally, start without regularization, and add it if you see overfitting (training loss decreasing while validation loss increases).

### Step 4: Train the Policy

Training BC is straightforward supervised learning. You minimize the mean squared error between predicted and expert actions.

```python
import torch
import torch.optim as optim
import torch.nn.functional as F

# Initialize model and optimizer
policy = BCPolicy(obs_dim=10, action_dim=2)  # Example dimensions
optimizer = optim.Adam(policy.parameters(), lr=3e-4, weight_decay=1e-4)

# Training loop
num_epochs = 50
best_val_loss = float('inf')

for epoch in range(num_epochs):
    # Training phase
    policy.train()
    train_loss = 0.0
    for obs_batch, action_batch in train_loader:
        # Forward pass
        predicted_actions = policy(obs_batch)
        loss = F.mse_loss(predicted_actions, action_batch)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
    
    train_loss /= len(train_loader)
    
    # Validation phase
    policy.eval()
    val_loss = 0.0
    with torch.no_grad():
        for obs_batch, action_batch in val_loader:
            predicted_actions = policy(obs_batch)
            loss = F.mse_loss(predicted_actions, action_batch)
            val_loss += loss.item()
    
    val_loss /= len(val_loader)
    
    # Logging
    print(f"Epoch {epoch+1}/{num_epochs}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}")
    
    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save({
            'epoch': epoch,
            'model_state_dict': policy.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': val_loss
        }, 'checkpoints/bc_policy_best.pt')

print("Training complete. Best validation loss:", best_val_loss)
```

> **Implementation note:** Our training is handled by `src.policies.bc.BCTrainer`:
> ```python
> from src.policies.bc import BCTrainer
> trainer = BCTrainer(policy, lr=1e-3)
> history = trainer.train(train_loader, val_loader, epochs=50)
> trainer.save("checkpoints/bc_policy.pt")
> ```

**Hyperparameter Choices**

Learning rate: Start with 3e-4, a common value for Adam. If loss isn't decreasing, try 1e-3. If training is unstable, try 1e-4.

Batch size: 256 is a good default. Larger batches (512, 1024) can speed up training but require more memory. Smaller batches (64, 128) work but might be noisier.

Number of epochs: Train for 50-100 epochs. Monitor validation loss; if it stops improving for 10 epochs, you can stop early.

Weight decay: 1e-4 provides mild L2 regularization. Increase to 1e-3 if you see overfitting, decrease to 1e-5 or zero if the model underfits.

### Step 5: Evaluate the Policy

After training, you need to test the policy in the actual environment to see if it can perform the task. Training loss tells you how well the network fits the demonstrations, but what really matters is task performance.

```python
# Load the trained policy
checkpoint = torch.load('checkpoints/bc_policy_best.pt')
policy.load_state_dict(checkpoint['model_state_dict'])
policy.eval()

# Evaluate on multiple episodes
env = gym.make('Reacher-v4')
num_eval_episodes = 100
returns = []
successes = []

for episode in range(num_eval_episodes):
    obs, info = env.reset()
    episode_return = 0.0
    done = False
    
    while not done:
        # Normalize observation
        obs_normalized = (obs - obs_mean) / obs_std
        obs_tensor = torch.FloatTensor(obs_normalized).unsqueeze(0)
        
        # Get action from policy
        with torch.no_grad():
            action_normalized = policy(obs_tensor).squeeze(0).numpy()
        
        # Denormalize action
        action = action_normalized * action_std + action_mean
        
        # Execute in environment
        obs, reward, terminated, truncated, info = env.step(action)
        episode_return += reward
        done = terminated or truncated
    
    returns.append(episode_return)
    successes.append(info.get('is_success', False))  # If environment provides it

# Compute statistics
mean_return = np.mean(returns)
std_return = np.std(returns)
success_rate = np.mean(successes) if successes else None

print(f"Evaluation over {num_eval_episodes} episodes:")
print(f"Mean Return: {mean_return:.2f} ± {std_return:.2f}")
if success_rate is not None:
    print(f"Success Rate: {success_rate*100:.1f}%")
```

> **Implementation note:** Use `src.evaluation.metrics.evaluate_policy()` and `src.policies.utils.policy_to_numpy_fn()`:
> ```python
> from src.evaluation.metrics import evaluate_policy
> from src.policies.utils import load_policy, policy_to_numpy_fn
> policy = load_policy("checkpoints/bc_policy.pt", obs_dim=11, action_dim=2)
> results = evaluate_policy(policy_to_numpy_fn(policy), env, num_episodes=100)
> ```

**What to Expect**

A well-trained BC policy should achieve roughly 70-85 percent of the expert's performance. If the expert gets rewards of 8-10 on average and your BC policy gets 6-7, that's reasonable. The policy might be slightly worse due to compounding errors (small mistakes early in an episode lead to visiting states the network didn't see in training).

If the policy performs much worse (like below 50 percent of expert performance), something is wrong. Possible issues:

The demonstrations weren't good enough, or there weren't enough of them. The network is too small to capture the complexity of the task, or too large and overfitting. Normalization wasn't applied correctly, so the network sees very different inputs at test time than during training. Hyperparameters like learning rate were poorly chosen, and the network didn't converge.

### Step 6: Analyze and Debug

If the policy isn't performing well, debugging is essential. Here are structured approaches to diagnosing issues.

**Check Loss Curves**

Plot the training and validation loss over epochs. You want to see both decreasing and converging to a low value. Validation loss should track training loss reasonably closely.

If training loss is high, the model is underfitting—it can't capture the demonstrations. Solutions: increase network size, train longer, reduce regularization, collect better demos.

If training loss is low but validation loss is much higher, the model is overfitting—it memorized training data but doesn't generalize. Solutions: reduce network size, add dropout or weight decay, collect more diverse demos.

If both losses plateau at a moderate value and won't decrease further, you might be at the limit of what the network can learn from this data. Solutions: try a more expressive architecture, collect higher-quality demos, or check if the task has irreducible randomness.

**Visualize Policy Behavior**

Run the policy and watch what it does. Does it start off well but then diverge? Does it make reasonable attempts or completely wrong actions?

If it starts well but fails after a few steps, this is the classic covariate shift problem in BC. The policy encounters states it didn't see in training (because demonstrations didn't visit those states), and it has no good action to take. The solution is either more diverse demonstrations or moving to reinforcement learning to let the policy learn from its own experiences.

If it immediately does nonsensical things, there's likely a bug in normalization or network architecture. Double-check that you're applying the same normalization at inference as during training. Verify action outputs are in the correct range.

**Compare Against Expert in Training States**

A useful test is to feed the policy the exact states from the demonstration dataset and compare its predicted actions to the expert's actions. If the policy can't match the expert even on training states, it hasn't learned the mapping properly.

```python
# Sanity check: test on training data
policy.eval()
errors = []
for obs_batch, action_batch in train_loader:
    with torch.no_grad():
        predicted_actions = policy(obs_batch)
        error = F.mse_loss(predicted_actions, action_batch, reduction='none').mean(dim=1)
        errors.extend(error.numpy())

mean_error = np.mean(errors)
print(f"Mean action error on training data: {mean_error:.4f}")
```

If this error is large, training didn't work. If it's small but environment performance is poor, the issue is generalization to new states.

## Common Issues and Solutions

**Issue: BC policy fails immediately upon deployment**

This usually indicates a normalization mismatch. Verify that you saved the normalization stats and are loading them correctly. Print out a few observations from the environment and check they match the range seen during training.

**Issue: Policy gets stuck or oscillates**

The network might be outputting actions at the edge of the allowed range, or there's instability in the action space. Check if the Tanh output layer is appropriate for your action bounds. Sometimes adding a small amount of action smoothing (like exponentially weighted moving average) helps.

**Issue: Training loss decreases but validation loss increases**

Classic overfitting. Add regularization: dropout with probability 0.1-0.2, weight decay 1e-3, or reduce network size. Alternatively, collect more diverse demonstration data.

**Issue: Training is very slow**

If using a CPU, training small networks shouldn't be slow. If it's taking many minutes per epoch, check your batch size (make it larger) and ensure you're not doing unnecessary data loading. For vision-based policies, training is inherently slower due to image processing; consider using a GPU or reducing image resolution.

**Issue: Policy performs erratically, sometimes good and sometimes terrible**

This suggests high variance in the policy's outputs. One cause is insufficient training (try more epochs). Another is that the demonstrations themselves were inconsistent, and the network learned to be inconsistent too. Review the quality of your demonstration data.

## Tips for Success

**Collect high-quality demonstrations.** It's better to have 50 excellent demos than 200 mediocre ones. The policy learns to imitate the behavior it sees, so if the expert is sloppy or makes mistakes, the policy will too.

**Cover the state space.** If your demos only show the robot succeeding easily, the policy won't know what to do if it starts from a difficult configuration. Include demos that start from varied initial states and that recover from mild errors.

**Use consistent demonstrators.** If different humans provide demos, they might have different styles. The network will learn an average behavior, which might not be as effective. Having one skilled operator provide all demos usually gives better results.

**Monitor validation performance.** Don't just look at training loss. Validation loss and actual environment evaluation are the metrics that matter. Save checkpoints when validation loss improves, not just at the end of training.

**Iterate quickly.** Start with a small dataset, train fast, evaluate, and identify what's missing. Then add targeted demos to address gaps. This iterative approach is more efficient than collecting a huge dataset upfront.

## What's Next

Once you have a trained BC policy that performs reasonably, you're ready to move to the next stage: reinforcement learning with PPO. The BC policy will serve as the initialization for PPO, giving the agent a head start and making the RL training much faster and safer.

See **03_PPO_TRAINING.md** for details on fine-tuning your policy with reinforcement learning.

If you're encountering persistent issues, consult **TROUBLESHOOTING.md** for detailed debugging guides.
