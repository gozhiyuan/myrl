"""PyTorch dataset classes for BC and world model training."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class BCDataset(Dataset):
    """Dataset of (observation, action) pairs for behavior cloning."""

    def __init__(self, path: str | Path):
        """Load demonstrations from an HDF5 file.

        Expected HDF5 structure:
            observations: (N, obs_dim)
            actions: (N, action_dim)
        """
        path = Path(path)
        with h5py.File(path, "r") as f:
            self.observations = torch.from_numpy(np.array(f["observations"])).float()
            self.actions = torch.from_numpy(np.array(f["actions"])).float()

        assert len(self.observations) == len(self.actions)

    def __len__(self) -> int:
        return len(self.observations)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.observations[idx], self.actions[idx]


class TransitionDataset(Dataset):
    """Dataset of (obs, action, next_obs) transitions for world model training."""

    def __init__(self, path: str | Path):
        """Load transitions from an HDF5 file.

        Expected HDF5 structure:
            observations: (N, obs_dim)
            actions: (N, action_dim)
            next_observations: (N, obs_dim)
            rewards: (N,)
        """
        path = Path(path)
        with h5py.File(path, "r") as f:
            self.observations = torch.from_numpy(np.array(f["observations"])).float()
            self.actions = torch.from_numpy(np.array(f["actions"])).float()
            self.next_observations = torch.from_numpy(
                np.array(f["next_observations"])
            ).float()
            self.rewards = torch.from_numpy(np.array(f["rewards"])).float()

    def __len__(self) -> int:
        return len(self.observations)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.observations[idx],
            self.actions[idx],
            self.next_observations[idx],
            self.rewards[idx],
        )
