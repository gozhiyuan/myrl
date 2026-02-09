"""Shared test fixtures."""

from __future__ import annotations

import tempfile
from pathlib import Path

import gymnasium as gym
import h5py
import numpy as np
import pytest

from src.policies.networks import BCPolicy
from src.utils.seed import set_global_seed
from src.world_model.ensemble import EnsembleDynamicsModel


def _has_mujoco_reacher() -> bool:
    try:
        env = gym.make("Reacher-v4")
        env.reset(seed=0)
        env.close()
        return True
    except Exception:
        return False


@pytest.fixture(autouse=True)
def seed_everything():
    """Set global seed before every test."""
    set_global_seed(42)


@pytest.fixture
def tmp_dir():
    """Provide a temporary directory that is cleaned up after the test."""
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


@pytest.fixture
def reacher_env():
    """Create a continuous-control test env (Reacher if available)."""
    env_id = "Reacher-v4" if _has_mujoco_reacher() else "Pendulum-v1"
    env = gym.make(env_id)
    yield env
    env.close()


@pytest.fixture
def cartpole_env():
    """Fallback environment if MuJoCo is unavailable."""
    env = gym.make("CartPole-v1")
    yield env
    env.close()


@pytest.fixture
def demo_h5(tmp_dir, reacher_env):
    """Generate a small demo HDF5 file."""
    env = reacher_env
    all_obs = []
    all_actions = []

    for ep in range(5):
        obs, _ = env.reset(seed=42 + ep)
        done = False
        while not done:
            action = env.action_space.sample()
            all_obs.append(obs.copy())
            all_actions.append(np.array(action, dtype=np.float32))
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

    path = tmp_dir / "demos.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("observations", data=np.stack(all_obs))
        f.create_dataset("actions", data=np.stack(all_actions))
    return path


@pytest.fixture
def transition_h5(tmp_dir, reacher_env):
    """Generate a small transitions HDF5 file."""
    env = reacher_env
    all_obs, all_actions, all_next_obs, all_rewards = [], [], [], []

    for ep in range(5):
        obs, _ = env.reset(seed=42 + ep)
        done = False
        while not done:
            action = env.action_space.sample()
            next_obs, reward, terminated, truncated, _ = env.step(action)
            all_obs.append(obs.copy())
            all_actions.append(np.array(action, dtype=np.float32))
            all_next_obs.append(next_obs.copy())
            all_rewards.append(float(reward))
            obs = next_obs
            done = terminated or truncated

    path = tmp_dir / "transitions.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("observations", data=np.stack(all_obs))
        f.create_dataset("actions", data=np.stack(all_actions))
        f.create_dataset("next_observations", data=np.stack(all_next_obs))
        f.create_dataset("rewards", data=np.array(all_rewards))
    return path


@pytest.fixture
def bc_policy(reacher_env):
    """Create a small BCPolicy for testing."""
    obs_dim = reacher_env.observation_space.shape[0]
    action_dim = reacher_env.action_space.shape[0]
    return BCPolicy(obs_dim, action_dim, hidden_size=64, dropout=0.0)


@pytest.fixture
def ensemble_model(reacher_env):
    """Create a small EnsembleDynamicsModel for testing."""
    obs_dim = reacher_env.observation_space.shape[0]
    action_dim = reacher_env.action_space.shape[0]
    return EnsembleDynamicsModel(
        obs_dim=obs_dim,
        action_dim=action_dim,
        ensemble_size=2,
        hidden_size=64,
    )
