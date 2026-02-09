"""Custom environment wrappers."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np


class TransitionLoggerWrapper(gym.Wrapper):
    """Logs (obs, action, reward, next_obs, done) transitions during rollout."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.transitions: list[dict[str, Any]] = []
        self._last_obs: np.ndarray | None = None

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict]:
        obs, info = self.env.reset(**kwargs)
        self._last_obs = obs.copy()
        return obs, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        next_obs, reward, terminated, truncated, info = self.env.step(action)
        self.transitions.append(
            {
                "obs": self._last_obs.copy(),
                "action": np.array(action, dtype=np.float32).copy(),
                "reward": float(reward),
                "next_obs": next_obs.copy(),
                "terminated": terminated,
                "truncated": truncated,
            }
        )
        self._last_obs = next_obs.copy()
        return next_obs, reward, terminated, truncated, info

    def get_transitions(self) -> list[dict[str, Any]]:
        """Return collected transitions and clear the buffer."""
        transitions = self.transitions
        self.transitions = []
        return transitions


class NormalizeObservationWrapper(gym.ObservationWrapper):
    """Normalize observations using running mean and variance."""

    def __init__(self, env: gym.Env, clip: float = 10.0):
        super().__init__(env)
        obs_shape = self.observation_space.shape
        self.mean = np.zeros(obs_shape, dtype=np.float64)
        self.var = np.ones(obs_shape, dtype=np.float64)
        self.count = 0
        self.clip = clip

    def observation(self, obs: np.ndarray) -> np.ndarray:
        self._update_stats(obs)
        return np.clip(
            (obs - self.mean) / np.sqrt(self.var + 1e-8),
            -self.clip,
            self.clip,
        ).astype(np.float32)

    def _update_stats(self, obs: np.ndarray) -> None:
        self.count += 1
        delta = obs - self.mean
        self.mean += delta / self.count
        delta2 = obs - self.mean
        self.var += (delta * delta2 - self.var) / self.count
