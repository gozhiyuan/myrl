"""Policy network architectures."""

from __future__ import annotations

import torch
import torch.nn as nn


class BCPolicy(nn.Module):
    """MLP policy for behavior cloning."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_size: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, action_dim),
            nn.Tanh(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)

    def predict(self, obs: torch.Tensor) -> torch.Tensor:
        """Predict action without gradient tracking."""
        self.eval()
        with torch.no_grad():
            return self.forward(obs)
