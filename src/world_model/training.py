"""World model training loop with early stopping."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.utils.logging import log_metrics
from src.world_model.ensemble import EnsembleDynamicsModel


class WorldModelTrainer:
    """Train an EnsembleDynamicsModel with MSE loss and early stopping."""

    def __init__(
        self,
        model: EnsembleDynamicsModel,
        lr: float = 1e-3,
        device: str = "cpu",
        patience: int = 10,
    ):
        self.model = model.to(device)
        self.device = device
        self.patience = patience
        self.loss_fn = nn.MSELoss()

        # Separate optimizer per ensemble member
        self.optimizers = [
            torch.optim.AdamW(m.parameters(), lr=lr) for m in model.models
        ]

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        epochs: int = 50,
    ) -> dict[str, list[float]]:
        """Train all ensemble members.

        Args:
            train_loader: DataLoader yielding (obs, action, next_obs, reward).
            val_loader: Optional validation loader.
            epochs: Maximum epochs.

        Returns:
            Training history dict.
        """
        history: dict[str, list[float]] = {"train_loss": []}
        if val_loader is not None:
            history["val_loss"] = []

        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(epochs):
            # Train
            self.model.train()
            epoch_loss = 0.0
            n_batches = 0

            for obs, action, next_obs, _reward in train_loader:
                obs = obs.to(self.device)
                action = action.to(self.device)
                next_obs = next_obs.to(self.device)
                target_delta = next_obs - obs

                member_losses = []
                for i, (member, opt) in enumerate(
                    zip(self.model.models, self.optimizers)
                ):
                    pred_delta = member(obs, action)
                    loss = self.loss_fn(pred_delta, target_delta)

                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    member_losses.append(loss.item())

                epoch_loss += sum(member_losses) / len(member_losses)
                n_batches += 1

            avg_train_loss = epoch_loss / max(n_batches, 1)
            history["train_loss"].append(avg_train_loss)
            metrics = {"wm/train_loss": avg_train_loss, "epoch": epoch}

            # Validate
            if val_loader is not None:
                val_loss = self._validate(val_loader)
                history["val_loss"].append(val_loss)
                metrics["wm/val_loss"] = val_loss

                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= self.patience:
                        break

            log_metrics(metrics, step=epoch)

        return history

    def _validate(self, val_loader: DataLoader) -> float:
        self.model.eval()
        total_loss = 0.0
        n_batches = 0
        with torch.no_grad():
            for obs, action, next_obs, _reward in val_loader:
                obs = obs.to(self.device)
                action = action.to(self.device)
                next_obs = next_obs.to(self.device)
                target_delta = next_obs - obs

                preds = self.model(obs, action)  # (K, batch, obs_dim)
                mean_pred = preds.mean(dim=0)
                total_loss += self.loss_fn(mean_pred, target_delta).item()
                n_batches += 1
        return total_loss / max(n_batches, 1)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)

    def load(self, path: str | Path) -> None:
        self.model.load_state_dict(torch.load(path, weights_only=True))
