"""Policy loading and transfer utilities."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from src.policies.networks import BCPolicy


def load_policy(
    path: str | Path,
    obs_dim: int,
    action_dim: int,
    hidden_size: int = 256,
    dropout: float = 0.0,
    device: str = "cpu",
) -> BCPolicy:
    """Load a BCPolicy from a checkpoint.

    Args:
        path: Path to the .pt checkpoint.
        obs_dim: Observation dimension.
        action_dim: Action dimension.
        hidden_size: Hidden layer size.
        dropout: Dropout rate (use 0.0 for inference).
        device: Device to load to.

    Returns:
        Loaded BCPolicy.
    """
    policy = BCPolicy(obs_dim, action_dim, hidden_size, dropout)
    policy.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    policy.to(device)
    policy.eval()
    return policy


def policy_to_numpy_fn(
    policy: BCPolicy, device: str = "cpu"
) -> Callable[[np.ndarray], np.ndarray]:
    """Wrap a BCPolicy into a numpy-in/numpy-out callable.

    Returns:
        Function mapping np.ndarray obs -> np.ndarray action.
    """

    def fn(obs: np.ndarray) -> np.ndarray:
        obs_t = torch.from_numpy(obs).float().unsqueeze(0).to(device)
        action_t = policy.predict(obs_t)
        return action_t.squeeze(0).cpu().numpy()

    return fn


def load_policy_fn(
    path: str | Path,
    obs_dim: int | None = None,
    action_dim: int | None = None,
    hidden_size: int = 256,
    dropout: float = 0.0,
    device: str = "cpu",
) -> Callable[[np.ndarray], np.ndarray]:
    """Load a checkpoint and return a numpy policy function.

    Supported checkpoints:
    - `.pt`: BCPolicy state_dict
    - `.zip`: Stable-Baselines3 PPO checkpoint
    """
    path = Path(path)
    if path.suffix == ".zip":
        from stable_baselines3 import PPO

        model = PPO.load(str(path), device=device)

        def sb3_fn(obs: np.ndarray) -> np.ndarray:
            action, _ = model.predict(obs, deterministic=True)
            return np.asarray(action, dtype=np.float32)

        return sb3_fn

    if obs_dim is None or action_dim is None:
        raise ValueError(
            "obs_dim and action_dim are required when loading non-SB3 checkpoints."
        )

    policy = load_policy(
        path=path,
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_size=hidden_size,
        dropout=dropout,
        device=device,
    )
    return policy_to_numpy_fn(policy, device=device)


def transfer_weights_to_sb3(
    bc_policy: BCPolicy,
    sb3_model,
) -> None:
    """Transfer BC policy weights into an SB3 PPO model's policy network.

    This copies the weights from the BC MLP into the SB3 policy's mlp_extractor
    and action_net. The architectures must be compatible.

    Args:
        bc_policy: Trained BCPolicy.
        sb3_model: An SB3 model (e.g., PPO) with a compatible MlpPolicy.
    """
    bc_state = bc_policy.state_dict()
    sb3_policy = sb3_model.policy

    # Map BC layers to SB3 mlp_extractor layers
    # BC: net.0 (Linear), net.3 (Linear), net.6 (Linear/output)
    # SB3: mlp_extractor.policy_net.0, .2, then action_net
    layer_mapping = {
        "net.0.weight": "mlp_extractor.policy_net.0.weight",
        "net.0.bias": "mlp_extractor.policy_net.0.bias",
        "net.3.weight": "mlp_extractor.policy_net.2.weight",
        "net.3.bias": "mlp_extractor.policy_net.2.bias",
        "net.6.weight": "action_net.weight",
        "net.6.bias": "action_net.bias",
    }

    sb3_state = sb3_policy.state_dict()
    for bc_key, sb3_key in layer_mapping.items():
        if bc_key in bc_state and sb3_key in sb3_state:
            if bc_state[bc_key].shape == sb3_state[sb3_key].shape:
                sb3_state[sb3_key] = bc_state[bc_key]

    sb3_policy.load_state_dict(sb3_state)
