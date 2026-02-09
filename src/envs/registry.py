"""Environment factory."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
from omegaconf import DictConfig


def make_env(
    cfg: DictConfig | None = None,
    env_id: str = "Reacher-v4",
    max_episode_steps: int | None = None,
    seed: int | None = None,
    **kwargs: Any,
) -> gym.Env:
    """Create a Gymnasium environment from config or explicit args.

    Args:
        cfg: Hydra env config (uses cfg.env_id, cfg.max_episode_steps).
        env_id: Gymnasium environment ID (used if cfg is None).
        max_episode_steps: Override for max steps per episode.
        seed: Random seed for the environment.
        **kwargs: Additional kwargs passed to gym.make.

    Returns:
        A Gymnasium environment instance.
    """
    if cfg is not None:
        env_id = cfg.env_id
        max_episode_steps = cfg.get("max_episode_steps", max_episode_steps)

    env = gym.make(env_id, max_episode_steps=max_episode_steps, **kwargs)

    if seed is not None:
        env.reset(seed=seed)

    return env
