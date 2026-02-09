# Troubleshooting Guide

This guide helps you diagnose and fix common issues when building your robotics learning system. Issues are organized by which component they affect, with clear symptoms and step-by-step solutions.

## General Debugging Strategy

Before diving into specific issues, here's a systematic approach to debugging:

**Step 1: Isolate the problem.** Is it happening during training, evaluation, or deployment? Does it happen consistently or randomly? Knowing when and how often the issue occurs helps narrow down the cause.

**Step 2: Check the basics first.** Many issues come from simple mistakes like wrong file paths, missing normalization, or incorrect environment configuration. Verify these fundamentals before investigating complex causes.

**Step 3: Add diagnostic logging.** Insert print statements or logging calls to see what's happening inside your code. Check shapes of tensors, ranges of values, and whether functions are being called as expected.

**Step 4: Test with simple cases.** If something fails on your complex task, try it on a simple test case like CartPole or a trivial environment first. If it works there, the issue is task-specific rather than a fundamental bug.

**Step 5: Compare to baseline.** Run the example scripts provided in the repository on the default tasks. If those work but your custom setup doesn't, the difference between them points to your issue.

## Installation and Setup Issues

### Issue: "ModuleNotFoundError: No module named 'mujoco'"

**Symptom:** Python can't find the MuJoCo package when you try to import it or run scripts.

**Cause:** MuJoCo is not properly installed or not visible to your Python environment.

**Solution:**

First, verify you're using the correct Python environment where you installed dependencies:

```bash
which python  # Should point to your venv/bin/python
python -c "import sys; print(sys.path)"  # Check Python can see site-packages
```

If you're in the wrong environment, activate the correct one. If you're in the right environment but MuJoCo is missing, install it:

```bash
pip install mujoco==3.0.0
```

If installation succeeds but imports still fail, there might be a system library issue. On Linux, you may need additional packages:

```bash
sudo apt-get install libgl1-mesa-glx libglib2.0-0
```

Test the installation:

```bash
python -c "import mujoco; print(mujoco.__version__)"
```

### Issue: "Gymnasium environment not rendering"

**Symptom:** When you try to visualize the policy with rendering enabled, you get an error or see a black window.

**Cause:** Missing display server, incompatible OpenGL version, or incorrect render mode setting.

**Solution:**

For headless servers (no display), use RGB array rendering instead of human rendering:

```python
env = gym.make('Reacher-v4', render_mode='rgb_array')
```

Then save frames to video rather than displaying directly.

On local machines with display issues, check that your OpenGL installation is working:

```bash
glxinfo | grep "OpenGL version"
```

If this fails, you might need to install Mesa utilities or update graphics drivers.

### Issue: "CUDA out of memory" even when not using GPU

**Symptom:** PyTorch complains about CUDA memory despite you intending to use CPU.

**Cause:** PyTorch defaults to GPU if CUDA is available, and your code might be accidentally moving tensors to GPU.

**Solution:**

Force CPU-only mode at the start of your script:

```python
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''  # Hide GPUs from PyTorch
import torch
```

Or explicitly set device in your code:

```python
device = torch.device('cpu')
policy = policy.to(device)
observations = observations.to(device)
```

Check that all tensors and models are on CPU:

```python
print(next(policy.parameters()).device)  # Should show 'cpu'
```

## Behavior Cloning Issues

### Issue: Training loss stays high and won't decrease

**Symptom:** After many epochs, your BC training loss is still above 0.1 or hasn't decreased from initial values.

**Diagnosis:** The network can't fit the demonstration data, indicating underfitting.

**Solutions:**

First, verify the network is actually training by checking that parameters are updating:

```python
# Before training loop
initial_params = [p.clone() for p in policy.parameters()]

# After a few iterations
for i, p in enumerate(policy.parameters()):
    if torch.equal(p, initial_params[i]):
        print(f"Parameter {i} not updating!")
```

If parameters aren't updating, check that gradients are flowing:

```python
loss.backward()
for name, param in policy.named_parameters():
    if param.grad is not None:
        print(f"{name}: grad norm = {param.grad.norm().item()}")
    else:
        print(f"{name}: NO GRADIENT")
```

If gradients are present but loss isn't decreasing, try these adjustments: Increase learning rate to 1e-3 or even 3e-3 for faster initial progress. Increase network size - add more layers or wider layers. Train for more epochs - you might just need more iterations. Reduce batch size to increase gradient update frequency. Remove regularization like weight decay if it's too aggressive.

Verify your loss function is correct:

```python
# Sanity check: loss should be near zero on training data eventually
for batch in train_loader:
    obs, actions = batch
    predicted = policy(obs)
    loss = F.mse_loss(predicted, actions)
    print(f"Training batch loss: {loss.item()}")
    break  # Just check one batch
```

### Issue: Training loss is low but policy performs poorly in environment

**Symptom:** Validation loss is 0.01 or below, but when you run the policy in the environment, it fails immediately or performs much worse than expected.

**Diagnosis:** This is the classic distribution shift problem. The policy fits the training data but encounters states during execution that weren't in the demonstrations.

**Root causes and solutions:**

**Cause A: Normalization mismatch.** The policy was trained on normalized observations but you're feeding it unnormalized observations at test time, or vice versa.

**Solution:** Double-check your inference code applies the same normalization:

```python
# Load saved normalization stats
norm_stats = np.load('data/normalization_stats.npy', allow_pickle=True).item()
obs_mean = norm_stats['obs_mean']
obs_std = norm_stats['obs_std']

# At inference
obs_normalized = (obs - obs_mean) / obs_std
action_normalized = policy(torch.FloatTensor(obs_normalized))
action = action_normalized.numpy() * action_std + action_mean  # Don't forget denorm!
```

Print out a few observations and verify their ranges match training data ranges.

**Cause B: Covariate shift.** The policy makes a small mistake, ends up in a state not seen in demonstrations, makes another mistake because it doesn't know what to do there, and spirals into failure.

**Solution:** This is an inherent limitation of pure behavior cloning. The short-term fix is to collect more demonstrations that cover a wider variety of states, including recovery from errors. The better long-term fix is to move to reinforcement learning (PPO fine-tuning), which will expose the policy to its own induced state distribution and teach it how to recover.

**Cause C: Missing state information.** If observations are partially observable or missing information the expert had access to, the policy can't reproduce expert behavior.

**Solution:** Check that the observation space includes all relevant information. For example, if the expert could see object velocities but your policy only gets positions, it can't match expert timing. Add the missing features to observations.

### Issue: Validation loss much higher than training loss

**Symptom:** Training loss decreases to 0.005 but validation loss plateaus at 0.05 or keeps increasing.

**Diagnosis:** The model is overfitting to the training set and not generalizing.

**Solutions:**

Add regularization to prevent overfitting. Try these in order: Weight decay - increase to 1e-3 in the optimizer. Dropout - add dropout layers with probability 0.2 after each hidden layer. Early stopping - stop training when validation loss stops improving.

```python
# Early stopping implementation
patience = 10
best_val_loss = float('inf')
epochs_without_improvement = 0

for epoch in range(max_epochs):
    train_loss = train_one_epoch()
    val_loss = validate()
    
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        epochs_without_improvement = 0
        save_checkpoint()
    else:
        epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            print("Early stopping triggered")
            break
```

Collect more demonstration data, especially diverse demonstrations covering different scenarios. Reduce network capacity by making layers smaller or removing a layer.

## PPO Training Issues

### Issue: PPO reward doesn't improve beyond BC baseline

**Symptom:** After PPO training starts from the BC checkpoint, the mean reward stays flat or even decreases slightly.

**Diagnosis:** PPO isn't finding improvements over the BC policy, either because the BC policy is already good enough, the reward is poorly shaped, or PPO hyperparameters are wrong.

**Solutions:**

First, verify PPO is actually training by checking the policy loss and value loss are being computed:

```bash
python scripts/03_train_ppo.py --verbose
# Look for log lines like "policy_loss: -0.023, value_loss: 0.45"
```

Check that entropy is non-zero (if entropy hits exactly zero, the policy has become deterministic and stopped exploring):

If the policy isn't exploring, increase the entropy coefficient in the PPO configuration. Try 0.01 or 0.05 to encourage more randomness.

```yaml
# In configs/training/ppo.yaml
ppo:
  ent_coef: 0.01  # Increase from default 0.0
```

Verify the reward scaling isn't crushing the signal. If your environment gives rewards in the range 0 to 10 but PPO expects rewards closer to 0 to 1, the learning signal might be too weak or too strong.

```python
# Check reward distribution during rollouts
rewards_collected = []
# ... collect rewards during episodes ...
print(f"Reward mean: {np.mean(rewards_collected):.2f}")
print(f"Reward std: {np.std(rewards_collected):.2f}")
```

If rewards are very small (< 0.01) or very large (> 100), consider reward scaling. Stable-Baselines3 can do this automatically with normalization wrappers.

Try training longer. Sometimes PPO takes time to explore and find improvements. Instead of 100K timesteps, try 500K or 1M.

Finally, check if the BC policy is already near-optimal for the task. If demonstrations were expert-level and the task has a clear performance ceiling, there might just not be much room for improvement. You can verify this by checking if the expert's average reward is similar to what your BC policy achieves.

### Issue: PPO training is unstable, reward oscillates wildly

**Symptom:** The reward increases for a while, then suddenly drops dramatically, then increases again. The policy seems to "forget" what it learned.

**Diagnosis:** PPO is taking too large policy update steps or the value function is poorly fit, causing instability.

**Solutions:**

Reduce the learning rate to make updates more conservative:

```yaml
ppo:
  learning_rate: 0.0001  # Down from 0.0003
```

Reduce the clip range to prevent large policy changes:

```yaml
ppo:
  clip_range: 0.1  # Down from 0.2
```

Increase the number of PPO epochs per update. This lets the value function fit better to the current policy:

```yaml
ppo:
  n_epochs: 10  # Up from 4 or 5
```

Check for reward scaling issues as described above. If individual rewards are enormous or tiny, that can cause instability in the advantage estimates.

Verify you're not accidentally resetting the optimizer or policy in your code. Each PPO update should build on the previous policy, not start fresh.

## World Model Issues

### Issue: World model predictions are completely wrong

**Symptom:** When you test the trained world model, its predictions for next states are nowhere close to the actual next states.

**Diagnosis:** The model didn't train properly, or there's a bug in how you're using it.

**Solutions:**

First, check the model actually trained. Look at the training loss - it should have decreased substantially:

```bash
python scripts/04_train_world_model.py --verbose
# Check final loss is low, e.g., < 0.01
```

If loss stayed high, the model couldn't fit the data. Try: Increasing network size. Training for more epochs. Checking that you have enough data (at least 50K transitions). Verifying the data isn't corrupted (check a few samples manually).

If loss is low but predictions are still wrong, there's likely a normalization issue. The world model was trained on normalized state transitions, so at test time you must:

```python
# Normalize input state and action
state_norm = (state - state_mean) / state_std
action_norm = (action - action_mean) / action_std

# Predict normalized next state delta
delta_norm = world_model(state_norm, action_norm)

# Denormalize the delta
delta = delta_norm * state_std + state_mean

# Compute next state
next_state_pred = state + delta
```

A common mistake is forgetting one of these steps and comparing normalized predictions to unnormalized true states.

Test the model on training data as a sanity check:

```python
# Get a batch from training data
for state, action, next_state in train_loader:
    pred_next_state = world_model(state, action)
    error = F.mse_loss(pred_next_state, next_state)
    print(f"Error on training data: {error.item()}")
    if error.item() > 0.1:
        print("Model can't even fit training data!")
    break
```

### Issue: World model is accurate short-term but diverges quickly

**Symptom:** One-step predictions are good (low error), but when you roll out the model for ten steps, predictions become wildly inaccurate.

**Diagnosis:** This is expected behavior. Small errors compound over multiple steps. However, if divergence happens extremely fast (within two or three steps), there might be an issue.

**Solutions:**

First, verify this is compounding error and not a bug by checking that errors increase gradually:

```python
# Test multi-step rollout
state = initial_state
errors_over_time = []

for step in range(20):
    pred_next = model.predict(state, action_sequence[step])
    true_next = actual_states[step + 1]
    error = np.linalg.norm(pred_next - true_next)
    errors_over_time.append(error)
    state = pred_next  # Use prediction for next step

# Plot errors
plt.plot(errors_over_time)
plt.xlabel('Step')
plt.ylabel('Prediction Error')
# Should see roughly exponential growth
```

If errors grow very quickly (like going from 0.01 at step one to ten at step three), the model might have instability. Solutions: Use smaller prediction steps (predict change rather than absolute state). Clip predicted changes to reasonable ranges. Use the ensemble mean prediction rather than any single model.

Remember, some amount of divergence is unavoidable. Real-world uses of world models typically only rely on predictions for five to ten steps ahead, not hundreds.

### Issue: Ensemble models all agree (no uncertainty signal)

**Symptom:** When you compute ensemble variance for uncertainty, it's essentially zero everywhere, meaning all ensemble members predict the same thing.

**Diagnosis:** The ensemble collapsed to the same solution, defeating the purpose of having multiple models.

**Root causes:**

All models were initialized the same. Solution - use different random seeds for each model:

```python
for i in range(ensemble_size):
    torch.manual_seed(seed + i)
    models[i] = DynamicsModel(...)
```

The models were trained on identical data in identical order. Solution - use bootstrap sampling:

```python
for model in ensemble:
    # Sample training data with replacement for this model
    sampled_indices = np.random.choice(len(train_data), len(train_data), replace=True)
    model_train_data = train_data[sampled_indices]
    train_model(model, model_train_data)
```

The network is too simple and there's only one good solution. This is actually okay - if the task is deterministic and simple, models should converge to the same answer. Uncertainty will still be captured where data is sparse, just not where data is abundant.

## Safety Gating Issues

### Issue: Safety gate triggers constantly and blocks all actions

**Symptom:** When you enable safety gating, almost every action gets blocked, and the robot doesn't move.

**Diagnosis:** The uncertainty threshold is set too conservatively, or the world model is poorly calibrated.

**Solutions:**

First, check the actual uncertainty values to see if the threshold makes sense:

```python
# During evaluation with safety gating enabled
uncertainties = []
for state, action in episode:
    uncertainty = compute_uncertainty(world_model, state, action)
    uncertainties.append(uncertainty)

print(f"Mean uncertainty: {np.mean(uncertainties)}")
print(f"Uncertainty threshold: {threshold}")
# If mean is less than threshold, that's not the issue
```

If uncertainties are reasonable but the gate still triggers, check the outcome predictions:

```python
predicted_next_state = world_model.predict(state, action)
is_unsafe = check_safety_constraints(predicted_next_state)
if is_unsafe:
    print(f"Predicted unsafe: {predicted_next_state}")
    # Check if this prediction makes sense
```

Adjust the uncertainty threshold based on your observations:

```yaml
safety:
  uncertainty_threshold: 0.1  # Increase if too conservative
```

Calibrate the threshold by running evaluation without safety gating first, collecting uncertainty values from successful episodes, and setting the threshold above the 95th percentile of those successful uncertainties.

### Issue: Safety gate never triggers, even in dangerous situations

**Symptom:** You test the safety system by putting the robot in a near-failure state, but the safety gate doesn't intervene.

**Diagnosis:** The world model is over-confident or the safety constraints aren't detecting the dangerous predictions.

**Solutions:**

Verify the world model has actually seen dangerous states during training. If all training data came from successful episodes, the model has no idea what failure looks like:

```python
# Check if training data includes failures
states_near_failure = [s for s in training_states if is_near_failure(s)]
print(f"Failure states in training: {len(states_near_failure)} / {len(training_states)}")
```

If there are no failure examples, you need to collect data from failed or near-failed episodes. Run the policy with injected noise or perturbations to create challenging scenarios.

Check that safety constraints are actually being checked:

```python
def check_safety(pred_state):
    # Add debug logging
    print(f"Checking state: {pred_state}")
    
    if pred_state[2] < threshold:  # Example: height threshold
        print(f"UNSAFE: height {pred_state[2]} below {threshold}")
        return False
    return True
```

Make sure you're checking all relevant constraints (position limits, velocity limits, collision checks, etc.) and that the thresholds are set appropriately.

Test the ensemble uncertainty in known dangerous regions:

```python
# Manually test on a dangerous state-action pair
dangerous_state = np.array([...])  # You know this is risky
risky_action = np.array([...])

ensemble_preds = [model.predict(dangerous_state, risky_action) for model in ensemble]
ensemble_variance = np.var(ensemble_preds, axis=0).mean()
print(f"Uncertainty in dangerous region: {ensemble_variance}")
# Should be higher than in safe regions
```

## Performance and Runtime Issues

### Issue: Training is extremely slow on CPU

**Symptom:** BC or PPO training takes hours when you expected minutes.

**Diagnosis:** Inefficiency in data loading, environment stepping, or network forward passes.

**Solutions:**

Profile your code to find the bottleneck:

```python
import time

# Time different components
t0 = time.time()
# ... data loading ...
t1 = time.time()
# ... forward pass ...
t2 = time.time()
# ... backward pass ...
t3 = time.time()

print(f"Data loading: {t1-t0:.2f}s")
print(f"Forward pass: {t2-t1:.2f}s")
print(f"Backward pass: {t3-t2:.2f}s")
```

If data loading is slow, increase the number of data loader workers:

```python
train_loader = DataLoader(train_dataset, batch_size=256, num_workers=4)
```

If environment stepping is slow (common with PPO), use parallel environments:

```python
from stable_baselines3.common.vec_env import SubprocVecEnv

env = SubprocVecEnv([make_env for _ in range(8)])  # 8 parallel envs
```

If network forward/backward passes are slow, you might benefit from a GPU after all. Even a modest GPU can speed up neural network training by 10-50x compared to CPU.

## Deployment Issues

### Issue: ONNX export fails with error about unsupported operations

**Symptom:** When you try to export your PyTorch model to ONNX, you get an error about certain operations not being supported.

**Diagnosis:** Your network uses operations that aren't in the ONNX operator set.

**Solution:**

Check which operation is causing the issue from the error message. Common culprits are custom activation functions or specific slicing operations.

Replace unsupported operations with ONNX-friendly alternatives. For example, if you use a custom activation, replace with a standard one for export:

```python
# In your model definition
class DeploymentModel(nn.Module):
    def __init__(self, original_model):
        super().__init__()
        self.model = original_model
    
    def forward(self, x):
        # Avoid in-place operations for ONNX
        x = self.model.layer1(x)
        x = torch.relu(x)  # Instead of x.relu_()
        x = self.model.layer2(x)
        return x
```

Export with lower opset version if using new operations:

```python
torch.onnx.export(model, dummy_input, "model.onnx", opset_version=11)
```

### Issue: ONNX model gives different outputs than PyTorch model

**Symptom:** You export to ONNX successfully, but when you run inference, the outputs don't match the PyTorch version.

**Diagnosis:** Numerical precision differences, or different behavior in ONNX Runtime versus PyTorch.

**Solution:**

First, verify with a simple test:

```python
import torch
import onnxruntime as ort

# Test input
test_input = torch.randn(1, 10)

# PyTorch output
pytorch_out = pytorch_model(test_input).detach().numpy()

# ONNX output
ort_session = ort.InferenceSession("model.onnx")
onnx_out = ort_session.run(None, {"input": test_input.numpy()})[0]

# Compare
diff = np.abs(pytorch_out - onnx_out).max()
print(f"Max difference: {diff}")
# Should be very small, like 1e-6
```

If the difference is large (> 1e-3), there's a problem. Check: Are you handling preprocessing (normalization) consistently? Are dropout layers properly set to eval mode before export? Are batch norm layers in eval mode?

```python
# Before exporting
model.eval()
torch.onnx.export(model, dummy_input, "model.onnx", training=torch.onnx.TrainingMode.EVAL)
```

## Still Stuck?

If you've tried the solutions above and your issue persists, consider these additional steps:

Create a minimal reproducing example. Strip away all custom code and see if the issue still occurs with the simplest possible case. This often reveals the root cause.

Check the GitHub issues for similar problems. The repositories for Stable-Baselines3, MuJoCo, and other dependencies often have solutions to common problems.

Ask for help with specific details. When seeking help (on forums or GitHub), provide your environment setup (OS, Python version, package versions), the exact error message, and what you've already tried. Vague questions like "my policy doesn't work" are hard to answer, but "my BC training loss is stuck at 0.15 despite trying these solutions..." is much easier to help with.

Compare your code to the working examples in this repository. If the examples work but your modification doesn't, the difference between them is your bug. Use diff tools or careful manual comparison to find what changed.

Remember, debugging is a normal part of the development process. Even experienced practitioners encounter these issues regularly. The key is systematic problem-solving and not giving up too quickly. Most issues have straightforward solutions once you identify the actual cause rather than the symptoms.
