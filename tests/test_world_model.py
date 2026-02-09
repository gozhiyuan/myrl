"""Tests for the world model."""

import torch
from torch.utils.data import DataLoader

from src.data.dataset import TransitionDataset
from src.world_model.ensemble import DynamicsModel, EnsembleDynamicsModel
from src.world_model.rollout import multistep_rollout
from src.world_model.training import WorldModelTrainer
from src.world_model.uncertainty import compute_epistemic_uncertainty


def test_dynamics_model_forward(reacher_env):
    obs_dim = reacher_env.observation_space.shape[0]
    action_dim = reacher_env.action_space.shape[0]
    model = DynamicsModel(obs_dim, action_dim, hidden_size=64)

    obs = torch.randn(4, obs_dim)
    action = torch.randn(4, action_dim)
    delta = model(obs, action)
    assert delta.shape == (4, obs_dim)


def test_ensemble_forward(ensemble_model, reacher_env):
    obs_dim = reacher_env.observation_space.shape[0]
    action_dim = reacher_env.action_space.shape[0]

    obs = torch.randn(4, obs_dim)
    action = torch.randn(4, action_dim)
    preds = ensemble_model(obs, action)
    assert preds.shape == (2, 4, obs_dim)  # ensemble_size=2


def test_ensemble_predict(ensemble_model, reacher_env):
    obs_dim = reacher_env.observation_space.shape[0]
    action_dim = reacher_env.action_space.shape[0]

    obs = torch.randn(4, obs_dim)
    action = torch.randn(4, action_dim)
    mean, var = ensemble_model.predict(obs, action)
    assert mean.shape == (4, obs_dim)
    assert var.shape == (4, obs_dim)
    assert torch.all(var >= 0)


def test_world_model_training_loss_decreases(transition_h5, reacher_env):
    obs_dim = reacher_env.observation_space.shape[0]
    action_dim = reacher_env.action_space.shape[0]

    dataset = TransitionDataset(transition_h5)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = EnsembleDynamicsModel(obs_dim, action_dim, ensemble_size=2, hidden_size=64)
    trainer = WorldModelTrainer(model, lr=1e-3)
    history = trainer.train(loader, epochs=5)

    assert len(history["train_loss"]) == 5
    assert history["train_loss"][-1] < history["train_loss"][0]


def test_epistemic_uncertainty(ensemble_model, reacher_env):
    obs_dim = reacher_env.observation_space.shape[0]
    action_dim = reacher_env.action_space.shape[0]

    obs = torch.randn(4, obs_dim)
    action = torch.randn(4, action_dim)
    uncertainty = compute_epistemic_uncertainty(ensemble_model, obs, action)
    assert uncertainty.shape == (4,)
    assert torch.all(uncertainty >= 0)


def test_multistep_rollout(ensemble_model, reacher_env):
    obs_dim = reacher_env.observation_space.shape[0]
    action_dim = reacher_env.action_space.shape[0]
    horizon = 5

    initial_obs = torch.randn(obs_dim)
    actions = torch.randn(horizon, action_dim)

    pred_obs, uncertainties = multistep_rollout(ensemble_model, initial_obs, actions)
    assert pred_obs.shape == (horizon + 1, obs_dim)
    assert uncertainties.shape == (horizon, obs_dim)
