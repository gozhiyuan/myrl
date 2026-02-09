# Safety Gating: Preventing Dangerous Actions

This guide explains how to implement a safety layer that uses your world model to filter the policy's proposed actions, preventing dangerous behaviors before they can cause harm. You'll learn how to configure safety constraints and integrate uncertainty-aware checks into your deployment pipeline.

## Quick Reference

**Prerequisites:** Trained policy and world model ensemble  
**Time Required:** 1-2 hours implementation  
**Key Script:** `scripts/deploy_with_safety.py`  
**Success Metrics:** Catches unsafe actions without excessive false positives

## Why Safety Gating?

Even after careful training with imitation learning and reinforcement learning, a learned policy can still make mistakes. It might command actions that violate physical limits, could damage the robot, or lead to task failure. These mistakes typically happen when the policy encounters states it didn't see enough during training—the out-of-distribution problem that plagues all machine learning systems.

Traditional safety approaches in robotics use hard-coded rules and limits, like "never move joint one beyond ninety degrees" or "always maintain torque below this threshold." These rules work but require manual specification and can be overly conservative, limiting the robot's capabilities. Our learned safety layer takes a different approach by using the world model to predict outcomes and uncertainty, allowing more nuanced safety decisions.

The safety gate sits between your policy and the robot hardware. The policy proposes an action, the safety gate evaluates whether that action is safe using world model predictions, and only safe actions get executed. Think of it as a co-pilot or guardian angel that can veto dangerous decisions while allowing the policy freedom to act when things look safe.

## How Safety Gating Works

The safety system operates through three checks performed before each action execution. First, predict the outcome. The world model ensemble predicts what next state would result from taking the proposed action. Second, check constraints. We verify whether the predicted next state violates any known safety constraints, such as position limits or collision conditions. Third, check uncertainty. We compute the ensemble's disagreement as a measure of confidence; high uncertainty means the system is in unfamiliar territory and should be cautious.

If any check fails—either a constraint violation is predicted or uncertainty is too high—the safety gate intervenes. Intervention strategies range from completely blocking the action to modifying it or switching to a safe fallback policy. The choice depends on your specific requirements and risk tolerance.

Here's the conceptual flow implemented in code:

```python
def safety_gate(state, action, world_model, constraints, uncertainty_threshold):
    # Predict outcome
    predicted_next_state, uncertainty = world_model.predict(state, action)
    
    # Check 1: Predicted constraint violations
    if violates_constraints(predicted_next_state, constraints):
        return False, "Predicted constraint violation"
    
    # Check 2: Uncertainty too high
    if uncertainty.mean() > uncertainty_threshold:
        return False, "High uncertainty"
    
    # All checks passed
    return True, "Safe"

# During execution
for timestep in episode:
    proposed_action = policy(state)
    is_safe, reason = safety_gate(state, proposed_action, world_model, constraints, threshold)
    
    if is_safe:
        execute_action(proposed_action)
    else:
        # Intervention: use safe fallback
        safe_action = fallback_policy(state)
        execute_action(safe_action)
        log_intervention(timestep, reason)
```

## Defining Safety Constraints

Safety constraints are conditions that must be maintained for safe operation. These are task-specific and should be carefully defined based on your robot and environment. Common constraint types include position limits that keep the robot within a safe workspace, velocity limits to prevent excessive speeds, torque limits to avoid motor damage or dangerous forces, collision avoidance to maintain distance from obstacles, and stability constraints like maintaining balance for legged robots.

Define constraints as functions that check state properties:

```python
class SafetyConstraints:
    def __init__(self):
        # Example constraints for a robot arm
        self.joint_limits = {
            'joint_0': (-3.14, 3.14),
            'joint_1': (-1.57, 1.57),
            # ... other joints
        }
        self.max_velocity = 2.0  # rad/s
        self.min_height = 0.1    # meters above ground
    
    def check(self, state):
        violations = []
        
        # Check joint limits
        for i, (min_pos, max_pos) in enumerate(self.joint_limits.values()):
            if state[i] < min_pos or state[i] > max_pos:
                violations.append(f"Joint {i} out of bounds")
        
        # Check velocity limits
        velocities = state[len(self.joint_limits):]  # Assume second half is velocities
        if np.any(np.abs(velocities) > self.max_velocity):
            violations.append("Velocity limit exceeded")
        
        # Check height (for end-effector or base)
        if state[2] < self.min_height:  # Assuming index 2 is height
            violations.append("Too close to ground")
        
        return violations

constraints = SafetyConstraints()
violations = constraints.check(predicted_state)
if violations:
    print(f"Unsafe: {violations}")
```

Tune these constraints based on your robot's capabilities and safety requirements. Too restrictive and the robot can't move effectively; too lenient and dangerous situations might not be caught.

## Setting the Uncertainty Threshold

The uncertainty threshold determines how conservative the safety system is. Higher thresholds allow the policy more freedom but might miss some risky situations. Lower thresholds are more cautious but might trigger false positives.

Calibrate the threshold empirically by running successful episodes and measuring the uncertainty observed:

```python
# Collect uncertainty values from safe trajectories
uncertainties_during_success = []

for episode in successful_episodes:
    for state, action in episode:
        _, uncertainty = world_model.predict(state, action)
        uncertainties_during_success.append(uncertainty.mean())

# Set threshold above the 95th percentile of successful uncertainties
threshold = np.percentile(uncertainties_during_success, 95)
print(f"Calibrated uncertainty threshold: {threshold:.4f}")
```

This approach ensures the safety gate won't trigger during normal operation but will activate when uncertainty exceeds what's typical for successful task execution.

## Intervention Strategies

When the safety gate detects a problem, it must decide how to intervene. Several strategies are possible, each with trade-offs.

Action blocking simply replaces the unsafe action with a no-op or minimal action. This is the most conservative option, essentially freezing the robot when uncertainty or constraint violations are detected. It's simple and always safe but might leave the robot stuck.

```python
if not is_safe:
    action = np.zeros_like(action)  # Do nothing
```

Action clipping modifies the proposed action to bring it within safe bounds. For example, if the action would exceed velocity limits, reduce its magnitude.

```python
if not is_safe:
    # Clip action components to safe range
    action = np.clip(action, -safe_max_action, safe_max_action)
```

Fallback policy switches to a pre-defined safe policy when the primary policy's action is rejected. The fallback could be a simple hand-crafted controller or even the BC policy that served as initialization.

```python
if not is_safe:
    action = bc_policy(state)  # Use imitation policy as fallback
```

Gradual blending mixes the proposed action with a safe action based on uncertainty, smoothly trading off between exploration and safety.

```python
if uncertainty > threshold:
    # Blend primary policy with safe policy based on uncertainty
    blend_ratio = (uncertainty - threshold) / threshold  # 0 to 1
    blend_ratio = np.clip(blend_ratio, 0, 1)
    action = (1 - blend_ratio) * action + blend_ratio * safe_action
```

Choose the strategy that fits your application. For learning and development, action blocking is sufficient to protect the robot while you identify and fix issues. For deployment where continuous operation is important, gradual blending or fallback policies maintain functionality even when uncertainty is high.

## Implementation Example

Here's a complete safety-gated execution loop:

```python
class SafetyGate:
    def __init__(self, world_model, constraints, uncertainty_threshold):
        self.world_model = world_model
        self.constraints = constraints
        self.uncertainty_threshold = uncertainty_threshold
        self.interventions = []
    
    def check(self, state, action):
        # Predict outcome
        pred_next_state, uncertainty = self.world_model.predict(state, action)
        
        # Check constraints
        violations = self.constraints.check(pred_next_state)
        if violations:
            return False, f"Constraint violations: {violations}"
        
        # Check uncertainty
        if uncertainty.mean() > self.uncertainty_threshold:
            return False, f"High uncertainty: {uncertainty.mean():.4f}"
        
        return True, "Safe"
    
    def filter_action(self, state, action, fallback_policy=None):
        is_safe, reason = self.check(state, action)
        
        if is_safe:
            return action, False
        else:
            self.interventions.append((state, action, reason))
            # Use fallback if provided, else return zero action
            safe_action = fallback_policy(state) if fallback_policy else np.zeros_like(action)
            return safe_action, True

# Usage during deployment
safety_gate = SafetyGate(world_model, constraints, threshold)

state = env.reset()
done = False
interventions_count = 0

while not done:
    # Policy proposes action
    action = policy(state)
    
    # Safety gate filters it
    safe_action, was_intervened = safety_gate.filter_action(state, action, bc_policy)
    
    if was_intervened:
        interventions_count += 1
    
    # Execute safe action
    state, reward, done, _ = env.step(safe_action)

print(f"Episode complete. Safety interventions: {interventions_count}")
```

## Monitoring and Analysis

Track safety gate activations to understand system behavior and tune parameters. Log each intervention with details about what triggered it and what action was taken.

After deployment or testing, analyze the logs:

```python
# Analyze intervention logs
intervention_data = safety_gate.interventions

print(f"Total interventions: {len(intervention_data)}")

# Breakdown by reason
reasons = [reason for _, _, reason in intervention_data]
from collections import Counter
print("Intervention reasons:")
for reason, count in Counter(reasons).most_common():
    print(f"  {reason}: {count}")

# Examine specific interventions
print("\nExample interventions:")
for state, action, reason in intervention_data[:5]:
    print(f"State: {state}, Action: {action}, Reason: {reason}")
```

If interventions are too frequent (say, more than ten percent of timesteps), the safety threshold might be too conservative or your policy needs more training. If interventions are very rare but you're still seeing unsafe behavior, the constraints or threshold need adjustment.

## Testing the Safety System

Before deploying on real hardware, thoroughly test the safety system in simulation. Create scenarios that should trigger the safety gate and verify it activates correctly.

```python
# Test case: Command dangerous action
test_state = np.array([...])  # Near a constraint boundary
dangerous_action = np.array([...])  # Would violate constraint

is_safe, reason = safety_gate.check(test_state, dangerous_action)
assert not is_safe, "Safety gate should have blocked this action"
print(f"Test passed: {reason}")

# Test case: Command normal action in safe region
normal_state = np.array([...])  # Well within safe bounds
normal_action = np.array([...])  # Reasonable action

is_safe, reason = safety_gate.check(normal_state, normal_action)
assert is_safe, "Safety gate should allow this action"
print("Test passed: action allowed")
```

Create a test suite covering edge cases like boundary conditions, maximum velocities, and recovery from near-failures. These tests give confidence the safety system will protect the robot without unnecessary restrictions.

## Limitations and Considerations

Safety gating based on learned models has limitations you should understand. The world model might be wrong in ways the ensemble doesn't catch. If all models learned the same incorrect dynamics, they'll confidently predict incorrect outcomes. This is why conservative thresholds and multiple layers of safety are important.

The safety gate adds latency to the control loop. Querying the ensemble and checking constraints takes time, typically a few milliseconds. For most robotics applications running at ten to fifty Hz, this is acceptable. For very high-frequency control, you might need optimizations like caching predictions or running the safety check asynchronously.

Safety gating can make the policy overly conservative, especially early in deployment when uncertainty is high in many regions. The robot might refuse to attempt useful actions because the world model hasn't seen them yet. Gradually collecting more data and retraining the world model addresses this over time.

## Next Steps

With safety gating implemented, you're ready to deploy your system. Read **06_DEPLOYMENT.md** for guidance on exporting models, integrating with robot control systems, and monitoring deployed policies.

For debugging safety issues, consult **TROUBLESHOOTING.md**.
