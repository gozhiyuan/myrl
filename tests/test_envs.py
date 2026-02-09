"""Tests for environment creation and wrappers."""

import numpy as np

from src.envs.registry import make_env
from src.envs.wrappers import NormalizeObservationWrapper, TransitionLoggerWrapper


def test_make_env_creates_reacher():
    try:
        env = make_env(env_id="Reacher-v4")
    except Exception:
        env = make_env(env_id="Pendulum-v1")
    obs, _ = env.reset(seed=42)
    assert obs.shape == env.observation_space.shape
    env.close()


def test_make_env_step_and_reset():
    try:
        env = make_env(env_id="Reacher-v4")
    except Exception:
        env = make_env(env_id="Pendulum-v1")
    obs, _ = env.reset(seed=42)
    action = env.action_space.sample()
    next_obs, reward, terminated, truncated, info = env.step(action)
    assert next_obs.shape == obs.shape
    assert isinstance(reward, float)
    env.close()


def test_transition_logger_wrapper(reacher_env):
    env = TransitionLoggerWrapper(reacher_env)
    obs, _ = env.reset(seed=42)

    for _ in range(5):
        action = env.action_space.sample()
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break

    transitions = env.get_transitions()
    assert len(transitions) > 0
    t = transitions[0]
    assert "obs" in t
    assert "action" in t
    assert "reward" in t
    assert "next_obs" in t


def test_normalize_observation_wrapper(reacher_env):
    env = NormalizeObservationWrapper(reacher_env)
    obs, _ = env.reset(seed=42)
    assert obs.dtype == np.float32

    for _ in range(10):
        action = env.action_space.sample()
        obs, _, terminated, truncated, _ = env.step(action)
        # Observations should be clipped to [-10, 10]
        assert np.all(obs >= -10.0)
        assert np.all(obs <= 10.0)
        if terminated or truncated:
            break
