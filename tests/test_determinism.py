"""Tests for reproducibility and determinism."""

import numpy as np
import torch

from src.utils.seed import set_global_seed


def test_seed_numpy_determinism():
    set_global_seed(42)
    a = np.random.randn(10)
    set_global_seed(42)
    b = np.random.randn(10)
    np.testing.assert_array_equal(a, b)


def test_seed_torch_determinism():
    set_global_seed(42)
    a = torch.randn(10)
    set_global_seed(42)
    b = torch.randn(10)
    assert torch.equal(a, b)


def test_seed_different_seeds_differ():
    set_global_seed(42)
    a = np.random.randn(10)
    set_global_seed(99)
    b = np.random.randn(10)
    assert not np.array_equal(a, b)


def test_env_determinism(reacher_env):
    """Same seed + same actions = same observations."""
    env = reacher_env

    obs1, _ = env.reset(seed=42)
    # We need to re-seed the action space for determinism
    env.action_space.seed(42)
    action1 = env.action_space.sample()
    next_obs1, reward1, _, _, _ = env.step(action1)

    obs2, _ = env.reset(seed=42)
    env.action_space.seed(42)
    action2 = env.action_space.sample()
    next_obs2, reward2, _, _, _ = env.step(action2)

    np.testing.assert_array_equal(obs1, obs2)
    np.testing.assert_array_equal(action1, action2)
    np.testing.assert_allclose(next_obs1, next_obs2, atol=1e-7)
    np.testing.assert_allclose(reward1, reward2, atol=1e-7)
