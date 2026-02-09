"""Policy evaluation metrics."""

from __future__ import annotations

from collections.abc import Callable

import gymnasium as gym
import numpy as np


def evaluate_policy(
    policy_fn: Callable[[np.ndarray], np.ndarray],
    env: gym.Env,
    num_episodes: int = 100,
    seed: int = 42,
) -> dict[str, float]:
    """Evaluate a policy on an environment.

    Args:
        policy_fn: Callable mapping obs -> action.
        env: Gymnasium environment.
        num_episodes: Number of evaluation episodes.
        seed: Random seed for env resets.

    Returns:
        Dict with mean_return, std_return, success_rate, mean_length.
    """
    returns: list[float] = []
    lengths: list[int] = []

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        episode_return = 0.0
        episode_length = 0
        done = False

        while not done:
            action = policy_fn(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            episode_return += reward
            episode_length += 1
            done = terminated or truncated

        returns.append(episode_return)
        lengths.append(episode_length)

    returns_arr = np.array(returns)
    return {
        "mean_return": float(returns_arr.mean()),
        "std_return": float(returns_arr.std()),
        "min_return": float(returns_arr.min()),
        "max_return": float(returns_arr.max()),
        "mean_length": float(np.mean(lengths)),
    }


def compute_action_smoothness(actions: np.ndarray) -> float:
    """Compute action smoothness as mean L2 norm of consecutive action differences.

    Args:
        actions: (T, action_dim) trajectory of actions.

    Returns:
        Mean L2 norm of delta-actions.
    """
    if len(actions) < 2:
        return 0.0
    deltas = np.diff(actions, axis=0)
    return float(np.mean(np.linalg.norm(deltas, axis=-1)))
