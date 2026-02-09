"""Ensemble dynamics model for world modeling."""

from __future__ import annotations

import torch
import torch.nn as nn


class DynamicsModel(nn.Module):
    """Single MLP dynamics model predicting state deltas.

    Predicts delta_s = s_{t+1} - s_t given (s_t, a_t).
    Uses MSE loss (Phase 1). Gaussian NLL deferred to Phase 2.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_size: int = 256,
    ):
        super().__init__()
        input_dim = obs_dim + action_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, obs_dim),
        )

    def forward(
        self, obs: torch.Tensor, action: torch.Tensor
    ) -> torch.Tensor:
        """Predict state delta.

        Args:
            obs: (batch, obs_dim)
            action: (batch, action_dim)

        Returns:
            Predicted delta_s of shape (batch, obs_dim).
        """
        x = torch.cat([obs, action], dim=-1)
        return self.net(x)


class EnsembleDynamicsModel(nn.Module):
    """Ensemble of DynamicsModel for uncertainty estimation."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        ensemble_size: int = 5,
        hidden_size: int = 256,
    ):
        super().__init__()
        self.ensemble_size = ensemble_size
        self.obs_dim = obs_dim
        self.models = nn.ModuleList(
            [
                DynamicsModel(obs_dim, action_dim, hidden_size)
                for _ in range(ensemble_size)
            ]
        )

    def forward(
        self, obs: torch.Tensor, action: torch.Tensor
    ) -> torch.Tensor:
        """Predict state deltas from all ensemble members.

        Returns:
            Tensor of shape (ensemble_size, batch, obs_dim).
        """
        predictions = [model(obs, action) for model in self.models]
        return torch.stack(predictions, dim=0)

    def predict(
        self, obs: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict mean and variance across ensemble.

        Returns:
            mean: (batch, obs_dim)
            var: (batch, obs_dim) — epistemic uncertainty (ensemble disagreement).
        """
        self.eval()
        with torch.no_grad():
            preds = self.forward(obs, action)  # (K, batch, obs_dim)
            mean = preds.mean(dim=0)
            var = preds.var(dim=0)
        return mean, var
