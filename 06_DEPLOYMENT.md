# Deployment Guide: From Training to Production

This guide walks you through deploying your trained system to real hardware. You'll learn how to export models for efficient inference, integrate with robot control systems, and monitor deployed policies.

## Quick Reference

**Prerequisites:** Trained policy, world model, safety constraints configured  
**Time Required:** 2-3 hours for first deployment  
**Key Scripts:** `scripts/export_models.py`, `scripts/deploy_robot.py`  
**Success Metrics:** <10ms inference latency, stable real-world performance

## Deployment Overview

Moving from training in simulation to deployment on real hardware involves several steps. You need to export your PyTorch models to an efficient inference format, integrate with your robot's control system, implement the safety layer, and set up monitoring and logging for production operation. Each step has specific considerations for reliability and performance.

The goal is a system that runs in real-time on your robot's onboard computer, makes decisions quickly enough for your control loop, handles errors gracefully, and can be monitored and updated as needed.

## Step 1: Export Models to ONNX

ONNX (Open Neural Network Exchange) provides an optimized, platform-independent format for running neural networks. Exporting to ONNX gives you faster inference than PyTorch, compatibility with different programming languages, and the ability to run on embedded systems.

Export your policy model:

```python
import torch
import torch.onnx

# Load trained policy
policy = torch.load('checkpoints/ppo_policy.pt')
policy.eval()

# Create dummy input for tracing
dummy_state = torch.randn(1, state_dim)

# Export to ONNX
torch.onnx.export(
    policy,
    dummy_state,
    'deployment/policy.onnx',
    export_params=True,
    opset_version=11,
    input_names=['state'],
    output_names=['action'],
    dynamic_axes={'state': {0: 'batch_size'}, 'action': {0: 'batch_size'}}
)

print("Policy exported to ONNX")
```

Do the same for the world model ensemble. Since the ensemble consists of multiple models, you can either export each separately or create a wrapper that bundles them:

```python
class EnsembleWrapper(torch.nn.Module):
    def __init__(self, models):
        super().__init__()
        self.models = torch.nn.ModuleList(models)
    
    def forward(self, state, action):
        predictions = [model(state, action) for model in self.models]
        predictions = torch.stack(predictions, dim=0)
        mean = predictions.mean(dim=0)
        variance = predictions.var(dim=0)
        return mean, variance

ensemble_wrapper = EnsembleWrapper(world_model_ensemble)
dummy_state = torch.randn(1, state_dim)
dummy_action = torch.randn(1, action_dim)

torch.onnx.export(
    ensemble_wrapper,
    (dummy_state, dummy_action),
    'deployment/world_model.onnx',
    input_names=['state', 'action'],
    output_names=['mean_prediction', 'variance']
)
```

Verify the exported models work correctly by comparing outputs:

```python
import onnxruntime as ort

# Load ONNX model
ort_session = ort.InferenceSession('deployment/policy.onnx')

# Test input
test_input = np.random.randn(1, state_dim).astype(np.float32)

# PyTorch output
pytorch_output = policy(torch.tensor(test_input)).detach().numpy()

# ONNX output
onnx_output = ort_session.run(None, {'state': test_input})[0]

# Compare
difference = np.abs(pytorch_output - onnx_output).max()
print(f"Max difference: {difference}")
assert difference < 1e-5, "ONNX model doesn't match PyTorch model"
```

## Step 2: Set Up ONNX Runtime

ONNX Runtime is the inference engine that executes your exported models. It's highly optimized and supports execution on different hardware.

Install ONNX Runtime for CPU or GPU depending on your deployment target:

```bash
# For CPU deployment (most common for robots)
pip install onnxruntime

# For GPU deployment (if your robot has an NVIDIA GPU)
pip install onnxruntime-gpu
```

Create an inference wrapper that handles normalization and denormalization:

```python
class PolicyInference:
    def __init__(self, onnx_path, norm_stats_path):
        # Load ONNX model
        self.session = ort.InferenceSession(onnx_path)
        
        # Load normalization statistics
        self.norm_stats = np.load(norm_stats_path, allow_pickle=True).item()
        
    def predict(self, state):
        # Normalize input
        state_norm = (state - self.norm_stats['state_mean']) / self.norm_stats['state_std']
        
        # Run inference
        action_norm = self.session.run(
            None,
            {'state': state_norm.reshape(1, -1).astype(np.float32)}
        )[0][0]
        
        # Denormalize output
        action = action_norm * self.norm_stats['action_std'] + self.norm_stats['action_mean']
        
        return action

# Usage
policy_inference = PolicyInference('deployment/policy.onnx', 'data/norm_stats.npy')
action = policy_inference.predict(current_state)
```

Benchmark the inference latency to ensure it meets your control loop requirements:

```python
import time

# Warm-up
for _ in range(10):
    policy_inference.predict(np.random.randn(state_dim))

# Benchmark
latencies = []
for _ in range(1000):
    state = np.random.randn(state_dim)
    start = time.time()
    action = policy_inference.predict(state)
    latencies.append((time.time() - start) * 1000)  # Convert to ms

print(f"Mean latency: {np.mean(latencies):.2f} ms")
print(f"P95 latency: {np.percentile(latencies, 95):.2f} ms")
print(f"P99 latency: {np.percentile(latencies, 99):.2f} ms")
```

For a typical robot running at twenty to fifty Hz control rate, you need latency under twenty milliseconds. If your latency is too high, consider optimizing the network architecture or using a more powerful onboard computer.

## Step 3: Integration with Robot Control

The specific integration depends on your robot's control system. Common frameworks include ROS (Robot Operating System), direct motor control via vendor SDKs, or custom embedded systems.

Here's an example for ROS integration:

```python
import rospy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

class RobotPolicyNode:
    def __init__(self):
        rospy.init_node('learned_policy')
        
        # Load inference models
        self.policy = PolicyInference('deployment/policy.onnx', 'data/norm_stats.npy')
        self.safety_gate = SafetyGate(...)  # From previous chapter
        
        # Subscribe to robot state
        rospy.Subscriber('/joint_states', JointState, self.state_callback)
        
        # Publish commands
        self.cmd_pub = rospy.Publisher('/joint_commands', Float64MultiArray, queue_size=1)
        
        # Control loop
        self.rate = rospy.Rate(20)  # 20 Hz
        self.current_state = None
        
    def state_callback(self, msg):
        # Extract state from ROS message
        positions = np.array(msg.position)
        velocities = np.array(msg.velocity)
        self.current_state = np.concatenate([positions, velocities])
    
    def run(self):
        while not rospy.is_shutdown():
            if self.current_state is not None:
                # Get policy action
                action = self.policy.predict(self.current_state)
                
                # Safety check
                safe_action, intervened = self.safety_gate.filter_action(
                    self.current_state, action
                )
                
                # Publish command
                cmd_msg = Float64MultiArray()
                cmd_msg.data = safe_action.tolist()
                self.cmd_pub.publish(cmd_msg)
                
                if intervened:
                    rospy.logwarn("Safety intervention occurred")
            
            self.rate.sleep()

if __name__ == '__main__':
    node = RobotPolicyNode()
    node.run()
```

For non-ROS systems, the pattern is similar: read current state from sensors, run inference, apply safety checks, send commands to actuators. The key is ensuring the control loop runs at the required frequency without dropping frames or accumulating delays.

## Step 4: Add Monitoring and Logging

Production deployment requires monitoring to detect issues and logging for debugging. Track several metrics during operation.

Performance metrics include control loop frequency, inference latency, and action execution time. These help identify computational bottlenecks. Safety metrics include number of safety interventions, types of constraint violations detected, and uncertainty levels during operation. Policy metrics include action magnitudes, state trajectory analysis, and task success rate.

Implement comprehensive logging:

```python
import logging
from datetime import datetime

class DeploymentLogger:
    def __init__(self, log_dir='logs'):
        self.log_dir = log_dir
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Set up file logging
        logging.basicConfig(
            filename=f'{log_dir}/deployment_{timestamp}.log',
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        
        # Data logging
        self.episode_data = []
    
    def log_step(self, state, action, safe_action, was_intervened, uncertainty):
        self.episode_data.append({
            'timestamp': time.time(),
            'state': state.tolist(),
            'action': action.tolist(),
            'safe_action': safe_action.tolist(),
            'intervened': was_intervened,
            'uncertainty': float(uncertainty)
        })
        
        if was_intervened:
            logging.warning(f"Safety intervention at state {state}")
    
    def save_episode(self, episode_num, success):
        import json
        filename = f'{self.log_dir}/episode_{episode_num}.json'
        with open(filename, 'w') as f:
            json.dump({
                'episode': episode_num,
                'success': success,
                'steps': self.episode_data
            }, f)
        
        self.episode_data = []
        logging.info(f"Episode {episode_num} completed, success={success}")
```

Set up real-time monitoring dashboards to track system health. You can use tools like Grafana for visualization or build custom monitoring with simple web frameworks.

## Step 5: Sim-to-Real Transfer Considerations

Your policy was trained in simulation but must work on real hardware. The reality gap means simulated physics don't perfectly match real-world dynamics. Several techniques help bridge this gap.

Domain randomization varies simulation parameters during training to make the policy robust to differences. This includes randomizing physics properties like friction, mass, and damping, adding sensor noise to observations, introducing random delays in action execution, and varying visual properties like lighting and textures for vision-based policies.

If you have access to a small amount of real robot data, you can fine-tune your policy. Collect a few episodes of the policy operating on the real robot (with safety supervision), add this data to your training set, retrain the policy (or continue PPO training), and repeat this process. The world model especially benefits from real data since it can learn to correct sim-to-real discrepancies.

The safety system is crucial during initial deployment. Start with conservative uncertainty thresholds and gradually relax them as you gain confidence. Monitor interventions closely in early deployments. If the safety gate triggers frequently, the world model may not have learned real-world dynamics well, and you should collect more real data.

## Step 6: Testing Protocol

Before full deployment, follow a careful testing protocol to validate the system safely. Start with controlled tests where the robot operates in a constrained environment with plenty of safety margins. Have manual emergency stop ready and monitor all actions carefully. Test on simple scenarios first before attempting the full task.

Gradually increase difficulty by introducing variations, adding distractions, and testing edge cases. After each test phase, review logs to identify any concerning patterns or failure modes. Update the safety constraints or retrain models if needed.

Only move to unsupervised operation after extensive supervised testing shows reliable performance. Even then, maintain monitoring and logging systems to detect any degradation or new issues.

## Step 7: Maintenance and Updates

Deployed systems require ongoing maintenance. Periodically review logs to check for drift in performance or increase in safety interventions. If the environment changes or new tasks are introduced, you may need to collect additional data and retrain.

Model updates should be tested thoroughly before deployment. Keep previous model versions as backup in case new versions introduce issues. Implement a rollback procedure to quickly revert to known-good models if problems arise.

Monitor computational resources. Over time, you might need to upgrade hardware if inference latency increases or if you want to add more complex models. The ONNX format makes it relatively easy to move models to new hardware without retraining.

## Common Deployment Issues

Several issues commonly arise during deployment. If actions are jerky or unstable, this might indicate the control loop is running too slowly, or there's excessive latency variance. Check that inference and communication are keeping up with the required rate. Consider reducing model complexity or upgrading compute hardware.

If the safety gate triggers constantly, the uncertainty threshold might be too conservative for real-world operation. Recalibrate using real robot data. Alternatively, the world model might be poorly calibrated to real physics, requiring fine-tuning on real data.

If task success rate is much lower than in simulation, this indicates a sim-to-real gap. Collect real robot data and fine-tune both the policy and world model. Consider domain randomization in future training to improve robustness.

## Next Steps

You now have a complete pipeline from training to deployment. As you operate your robot, you'll collect valuable real-world experience that can be fed back into training to continuously improve performance. This closes the loop from deployment back to learning, enabling progressive improvement over time.

For ongoing issues, consult **TROUBLESHOOTING.md**. To improve your system further, review **02_IMITATION_LEARNING.md** through **04_WORLD_MODELS.md** for optimization techniques.
