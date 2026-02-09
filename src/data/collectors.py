"""Data collection utilities: demo generation and rollout collection."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import gymnasium as gym
import h5py
import numpy as np


def _scripted_reacher_policy(obs: np.ndarray) -> np.ndarray:
    """Simple Reacher heuristic using target direction and joint velocity damping.

    Gymnasium Reacher observations typically end with the fingertip-to-target vector.
    This controller biases torques toward reducing that vector magnitude.
    """
    obs = np.asarray(obs, dtype=np.float32)
    if obs.shape[0] >= 3:
        target_vec = obs[-3:-1]
    else:
        target_vec = obs[-2:]

    # qvel is near the tail for Reacher; use if available to damp oscillations.
    qvel = obs[-5:-3] if obs.shape[0] >= 5 else np.zeros(2, dtype=np.float32)
    action = 6.0 * target_vec - 0.1 * qvel
    return np.clip(action, -1.0, 1.0).astype(np.float32)


def _random_policy(env: gym.Env) -> Callable[[np.ndarray], np.ndarray]:
    return lambda _obs: np.asarray(env.action_space.sample(), dtype=np.float32)


def _get_demo_policy(
    env: gym.Env,
    policy_type: str,
) -> Callable[[np.ndarray], np.ndarray]:
    env_id = getattr(getattr(env, "spec", None), "id", "") or ""
    if policy_type == "random":
        return _random_policy(env)

    if "Reacher" in env_id:
        return _scripted_reacher_policy

    return _random_policy(env)


def generate_demos(
    env: gym.Env,
    num_episodes: int = 100,
    save_path: str | Path = "data/demos/demos.h5",
    seed: int = 42,
    policy_type: str = "scripted",
) -> Path:
    """Generate demonstration data using scripted or random rollouts.

    Args:
        env: Gymnasium environment.
        num_episodes: Number of episodes to collect.
        save_path: Path to save the HDF5 file.
        seed: Random seed.
        policy_type: Demo policy type: "scripted" (default) or "random".

    Returns:
        Path to the saved HDF5 file.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    all_obs: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    policy_fn = _get_demo_policy(env, policy_type=policy_type)

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            action = policy_fn(obs)
            all_obs.append(obs.copy())
            all_actions.append(np.array(action, dtype=np.float32))
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

    with h5py.File(save_path, "w") as f:
        f.create_dataset("observations", data=np.stack(all_obs))
        f.create_dataset("actions", data=np.stack(all_actions))

    return save_path


def collect_rollouts(
    policy_fn: Callable[[np.ndarray], np.ndarray],
    env: gym.Env,
    num_episodes: int = 100,
    save_path: str | Path = "data/transitions/transitions.h5",
    seed: int = 42,
) -> Path:
    """Collect transition data from a policy.

    Args:
        policy_fn: Callable that maps observation -> action.
        env: Gymnasium environment.
        num_episodes: Number of episodes.
        save_path: Path to save HDF5 file.
        seed: Random seed.

    Returns:
        Path to the saved HDF5 file.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    all_obs: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    all_next_obs: list[np.ndarray] = []
    all_rewards: list[float] = []

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            action = policy_fn(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            all_obs.append(obs.copy())
            all_actions.append(np.array(action, dtype=np.float32))
            all_next_obs.append(next_obs.copy())
            all_rewards.append(float(reward))
            obs = next_obs
            done = terminated or truncated

    with h5py.File(save_path, "w") as f:
        f.create_dataset("observations", data=np.stack(all_obs))
        f.create_dataset("actions", data=np.stack(all_actions))
        f.create_dataset("next_observations", data=np.stack(all_next_obs))
        f.create_dataset("rewards", data=np.array(all_rewards))

    return save_path
