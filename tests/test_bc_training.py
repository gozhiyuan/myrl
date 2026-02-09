"""Tests for BC training pipeline."""

import torch
from torch.utils.data import DataLoader

from src.data.dataset import BCDataset
from src.policies.bc import BCTrainer
from src.policies.networks import BCPolicy


def test_bc_dataset_loads(demo_h5):
    dataset = BCDataset(demo_h5)
    assert len(dataset) > 0
    obs, action = dataset[0]
    assert isinstance(obs, torch.Tensor)
    assert isinstance(action, torch.Tensor)


def test_bc_policy_forward(bc_policy, reacher_env):
    obs_dim = reacher_env.observation_space.shape[0]
    obs = torch.randn(4, obs_dim)
    action = bc_policy(obs)
    assert action.shape == (4, reacher_env.action_space.shape[0])
    # Tanh output should be in [-1, 1]
    assert torch.all(action >= -1.0)
    assert torch.all(action <= 1.0)


def test_bc_training_loss_decreases(demo_h5, reacher_env):
    obs_dim = reacher_env.observation_space.shape[0]
    action_dim = reacher_env.action_space.shape[0]

    dataset = BCDataset(demo_h5)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    policy = BCPolicy(obs_dim, action_dim, hidden_size=64, dropout=0.0)
    trainer = BCTrainer(policy, lr=1e-3)

    history = trainer.train(loader, epochs=5)

    assert len(history["train_loss"]) == 5
    # Loss should decrease over 5 epochs
    assert history["train_loss"][-1] < history["train_loss"][0]


def test_bc_save_and_load(demo_h5, reacher_env, tmp_dir):
    obs_dim = reacher_env.observation_space.shape[0]
    action_dim = reacher_env.action_space.shape[0]

    dataset = BCDataset(demo_h5)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    policy = BCPolicy(obs_dim, action_dim, hidden_size=64, dropout=0.0)
    trainer = BCTrainer(policy, lr=1e-3)
    trainer.train(loader, epochs=2)

    path = tmp_dir / "test_bc.pt"
    trainer.save(path)

    # Load into new policy
    policy2 = BCPolicy(obs_dim, action_dim, hidden_size=64, dropout=0.0)
    trainer2 = BCTrainer(policy2)
    trainer2.load(path)

    # Predictions should match
    obs = torch.randn(4, obs_dim)
    with torch.no_grad():
        pred1 = policy(obs)
        pred2 = policy2(obs)
    torch.testing.assert_close(pred1, pred2)
