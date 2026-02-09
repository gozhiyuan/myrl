"""Behavior cloning trainer."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.policies.networks import BCPolicy
from src.utils.logging import log_metrics


class BCTrainer:
    """Train a BCPolicy with supervised learning."""

    def __init__(
        self,
        policy: BCPolicy,
        lr: float = 1e-3,
        device: str = "cpu",
    ):
        self.policy = policy.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        epochs: int = 50,
    ) -> dict[str, list[float]]:
        """Train the policy.

        Args:
            train_loader: DataLoader of (obs, action) pairs.
            val_loader: Optional validation DataLoader.
            epochs: Number of training epochs.

        Returns:
            Dict with 'train_loss' and optionally 'val_loss' history.
        """
        history: dict[str, list[float]] = {"train_loss": []}
        if val_loader is not None:
            history["val_loss"] = []

        for epoch in range(epochs):
            # Training
            self.policy.train()
            epoch_loss = 0.0
            n_batches = 0
            for obs, actions in train_loader:
                obs, actions = obs.to(self.device), actions.to(self.device)
                pred = self.policy(obs)
                loss = self.loss_fn(pred, actions)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_train_loss = epoch_loss / max(n_batches, 1)
            history["train_loss"].append(avg_train_loss)

            metrics = {"bc/train_loss": avg_train_loss, "epoch": epoch}

            # Validation
            if val_loader is not None:
                val_loss = self.validate(val_loader)
                history["val_loss"].append(val_loss)
                metrics["bc/val_loss"] = val_loss

            log_metrics(metrics, step=epoch)

        return history

    def validate(self, val_loader: DataLoader) -> float:
        """Compute validation loss."""
        self.policy.eval()
        total_loss = 0.0
        n_batches = 0
        with torch.no_grad():
            for obs, actions in val_loader:
                obs, actions = obs.to(self.device), actions.to(self.device)
                pred = self.policy(obs)
                total_loss += self.loss_fn(pred, actions).item()
                n_batches += 1
        return total_loss / max(n_batches, 1)

    def save(self, path: str | Path) -> None:
        """Save policy checkpoint."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.policy.state_dict(), path)

    def load(self, path: str | Path) -> None:
        """Load policy checkpoint."""
        self.policy.load_state_dict(torch.load(path, weights_only=True))
