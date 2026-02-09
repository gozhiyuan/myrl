# Training World Models for Prediction and Safety

This guide teaches you how to train an ensemble of neural network dynamics models that predict how your robot's environment behaves. These learned world models enable both outcome prediction and uncertainty estimation, forming the foundation for safe policy deployment.

## Quick Reference

**Prerequisites:** Trained policy (BC or PPO), logged transitions from rollouts  
**Time Required:** 30-60 minutes on CPU  
**Key Script:** `scripts/06_train_world_model.py` and `scripts/08_analyze_world_model.py`
**Output:** Ensemble model in `checkpoints/world_model.pt`
**Success Metrics:** One-step error <0.01, uncertainty correlates with error

## What Are World Models?

A world model is a learned simulator of your environment. Instead of using the hand-crafted physics equations that power MuJoCo, a world model is a neural network that learns from observed data how the robot and its environment behave. Given a current state and an action, the world model predicts what the next state will be.

You might wonder why we need a learned model when we already have a simulator. The answer is that world models serve different purposes than the true simulator. First, they give us uncertainty estimates—the simulator always gives one answer with perfect confidence, but the learned model can tell us when it's unsure. Second, world models can be trained on real robot data and thus capture real-world dynamics that simulators might miss. Third, they're lightweight and fast, making them suitable for real-time safety checks during deployment.

In our system, we use an ensemble approach popularized by methods like PETS (Probabilistic Ensembles with Trajectory Sampling). Rather than training a single dynamics model, we train multiple models on the same data. When all models agree on a prediction, we're confident. When they disagree, we know we're in uncertain territory. This disagreement serves as an honest uncertainty signal that we can use for safety.

## Why Ensemble Models?

You could train a single neural network to predict dynamics, but it would give you predictions with no notion of uncertainty. The network would output a single predicted next state regardless of whether it's in a familiar region of state space or completely novel territory. This overconfidence is dangerous—the robot doesn't know what it doesn't know.

An ensemble of networks trained with different initializations will naturally produce diverse predictions when faced with unfamiliar inputs. Each network learns a slightly different approximation of the dynamics, and these differences become apparent in regions where data is sparse. This ensemble disagreement is a reliable proxy for epistemic uncertainty, the uncertainty due to lack of knowledge rather than inherent randomness.

Consider a robot arm reaching for objects at different positions. If all your training data came from reaching to the left side, the ensemble might accurately predict what happens when reaching left (all models agree, low uncertainty). But if you test it reaching to the right where there's no data, the models' predictions will vary widely (high uncertainty). This signals that the robot shouldn't be confident about this action.

## Collecting Training Data

World models train on transition data: tuples of (state, action, next_state) observed during policy rollouts. You've been collecting this data automatically during BC training and PPO training through the transition logging system.

The dataset should include diverse experiences. Early training data from BC shows relatively safe, expert-like behavior. Later data from PPO includes exploration and potentially some failures or near-failures. This diversity is valuable—the world model needs to understand both what happens when things go right and what happens when they don't.

You can check your collected data:

```python
import h5py

# Load transition dataset
with h5py.File('data/transitions/ppo_rollouts.hdf5', 'r') as f:
    states = f['states'][:]
    actions = f['actions'][:]
    next_states = f['next_states'][:]
    
print(f"Collected {len(states)} transitions")
print(f"State dim: {states.shape[1]}, Action dim: {actions.shape[1]}")

# Check data quality
state_ranges = states.max(axis=0) - states.min(axis=0)
print(f"State coverage: {state_ranges}")  # Should show variation in each dimension
```

**Implementation note:** In our system, transitions are collected via `src.data.collectors.collect_rollouts()` and stored at `data/transitions/transitions.h5`. Run:
```bash
uv run python scripts/05_collect_transitions.py --num-episodes 100
```

If you have fewer than fifty thousand transitions, consider running more episodes. While you can train on less, more data generally helps the model generalize better. Aim for at least one hundred thousand transitions for robust world models.

## Training the Ensemble

### Step 1: Data Preparation

First, prepare your transition data with proper normalization:

```python
import numpy as np
from torch.utils.data import Dataset, DataLoader

class TransitionDataset(Dataset):
    def __init__(self, states, actions, next_states):
        # Compute state and action changes
        state_deltas = next_states - states
        
        # Normalize inputs and targets
        self.states = (states - states.mean(0)) / (states.std(0) + 1e-8)
        self.actions = (actions - actions.mean(0)) / (actions.std(0) + 1e-8)
        self.deltas = (state_deltas - state_deltas.mean(0)) / (state_deltas.std(0) + 1e-8)
        
        # Save normalization stats for inference
        self.stats = {
            'state_mean': states.mean(0),
            'state_std': states.std(0),
            'action_mean': actions.mean(0),
            'action_std': actions.std(0),
            'delta_mean': state_deltas.mean(0),
            'delta_std': state_deltas.std(0)
        }
        
    def __len__(self):
        return len(self.states)
    
    def __getitem__(self, idx):
        return (
            np.concatenate([self.states[idx], self.actions[idx]]),
            self.deltas[idx]
        )

# Create dataset
dataset = TransitionDataset(states, actions, next_states)
train_loader = DataLoader(dataset, batch_size=512, shuffle=True)
```

**Implementation note:** Our dataset class is at `src.data.dataset.TransitionDataset`:
```python
from src.data.dataset import TransitionDataset
dataset = TransitionDataset("data/transitions/transitions.h5")
```

We predict state changes (deltas) rather than absolute next states because changes tend to be smaller and more structured, making them easier to learn.

### Step 2: Define the Dynamics Model

Each ensemble member is a simple feed-forward network:

```python
import torch.nn as nn

class DynamicsModel(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_size=256):
        super().__init__()
        input_dim = state_dim + action_dim
        
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, state_dim)  # Predict state delta
        )
    
    def forward(self, state, action):
        x = torch.cat([state, action], dim=-1)
        return self.network(x)
```

**Implementation note:** Our implementation at `src.world_model.ensemble.DynamicsModel` uses SiLU activation and LayerNorm between layers (3 hidden layers of 256 units), and predicts state deltas. The `EnsembleDynamicsModel` wraps K=5 models. Phase 1 uses MSE loss; Gaussian NLL is planned for Phase 2.

This architecture is deliberately simple. World models don't need to be huge because the dynamics functions they approximate are usually relatively smooth. A few hundred hidden units typically suffice for robotics control tasks.

### Step 3: Train the Ensemble

Train multiple models with different random initializations:

```python
ensemble_size = 5
ensemble = []

for i in range(ensemble_size):
    # Different seed for each model
    torch.manual_seed(seed + i)
    
    model = DynamicsModel(state_dim, action_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    # Train this model
    model.train()
    for epoch in range(50):
        epoch_loss = 0
        for batch in train_loader:
            inputs, targets = batch
            
            # Forward pass
            predictions = model(inputs)
            loss = nn.MSELoss()(predictions, targets)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        print(f"Model {i+1}, Epoch {epoch+1}: Loss = {epoch_loss/len(train_loader):.6f}")
    
    ensemble.append(model.eval())

# Save ensemble
torch.save({
    'models': [m.state_dict() for m in ensemble],
    'stats': dataset.stats
}, 'checkpoints/world_model_ensemble.pt')
```

**Implementation note:** Training is handled by `src.world_model.training.WorldModelTrainer` which supports early stopping:
```python
from src.world_model.ensemble import EnsembleDynamicsModel
from src.world_model.training import WorldModelTrainer
model = EnsembleDynamicsModel(obs_dim, action_dim, ensemble_size=5, hidden_size=256)
trainer = WorldModelTrainer(model, lr=1e-3, patience=10)
history = trainer.train(train_loader, val_loader, epochs=50)
```
Run with: `uv run python scripts/06_train_world_model.py --fast`

Training should complete in minutes on a CPU. The loss should decrease to below 0.01 (on normalized data) if the model is fitting well.

## Using the Ensemble for Prediction

At inference time, get predictions from all ensemble members and aggregate them:

```python
def predict_next_state(ensemble, state, action, stats):
    # Normalize inputs
    state_norm = (state - stats['state_mean']) / stats['state_std']
    action_norm = (action - stats['action_mean']) / stats['action_std']
    
    # Get predictions from all models
    predictions = []
    for model in ensemble:
        with torch.no_grad():
            delta_norm = model(state_norm, action_norm)
        delta = delta_norm * stats['delta_std'] + stats['delta_mean']
        predictions.append(state + delta)
    
    predictions = np.array(predictions)
    
    # Compute mean and variance
    mean_pred = predictions.mean(axis=0)
    variance = predictions.var(axis=0)
    
    return mean_pred, variance

# Example usage
next_state_pred, uncertainty = predict_next_state(ensemble, current_state, action, stats)
print(f"Predicted next state: {next_state_pred}")
print(f"Uncertainty (variance): {uncertainty}")
```

**Implementation note:** Use `EnsembleDynamicsModel.predict()` for mean+variance, and `src.world_model.rollout.multistep_rollout()` for multi-step trajectories:
```python
from src.world_model.rollout import multistep_rollout
predicted_obs, uncertainties = multistep_rollout(model, initial_obs, actions)
```

The mean prediction is our best estimate of the next state. The variance tells us how much the ensemble members disagree, indicating our confidence in that prediction.

## Evaluating World Model Quality

Test the model on held-out validation data to measure accuracy:

```python
# One-step prediction error
errors = []
uncertainties = []

for state, action, true_next_state in validation_data:
    pred_next_state, uncertainty = predict_next_state(ensemble, state, action, stats)
    error = np.linalg.norm(pred_next_state - true_next_state)
    errors.append(error)
    uncertainties.append(uncertainty.mean())

print(f"Mean one-step error: {np.mean(errors):.4f}")
print(f"Mean uncertainty: {np.mean(uncertainties):.4f}")

# Check if uncertainty correlates with error
correlation = np.corrcoef(errors, uncertainties)[0, 1]
print(f"Uncertainty-error correlation: {correlation:.3f}")
```

**Implementation note:** Uncertainty quantification is in `src.world_model.uncertainty`:
```python
from src.world_model.uncertainty import compute_uncertainty_score
uncertainty = compute_uncertainty_score(model, obs, action)
```
Run analysis with: `uv run python scripts/08_analyze_world_model.py`

Good uncertainty calibration means higher uncertainty should correlate with higher error. If correlation is positive (above zero point three or so), your ensemble is providing useful uncertainty estimates. If correlation is near zero or negative, the uncertainty signal may not be reliable.

## Interpreting Uncertainty

High uncertainty can mean several things. Most commonly, it indicates you're in a region of state-action space not well covered by training data. The models haven't seen examples like this and are extrapolating, hence their predictions diverge. This is the signal we want for safety—it tells us when the robot is venturing into unknown territory.

Uncertainty can also be high in regions with inherent stochasticity. If the environment is truly random in certain transitions (like friction that varies unpredictably), models will disagree even with ample data. However, in most robotic control tasks, dynamics are largely deterministic, so this is less common.

Low uncertainty means the ensemble is confident, which typically means you're in a familiar region where the model has seen plenty of data. This is where the robot can act confidently.

## Next Steps

With a trained world model providing predictions and uncertainty estimates, you're ready to implement the safety gating system. Read **05_SAFETY_GATING.md** to learn how to use these predictions to prevent dangerous actions.

For deployment, consult **06_DEPLOYMENT.md**. For debugging world model issues, see **TROUBLESHOOTING.md**.
