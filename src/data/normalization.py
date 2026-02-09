"""State and action normalization utilities."""

from __future__ import annotations

import numpy as np


class RunningNormalizer:
    """Compute running mean and std for online normalization."""

    def __init__(self, shape: tuple[int, ...]):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 0

    def update(self, batch: np.ndarray) -> None:
        """Update stats with a batch of data."""
        batch_mean = batch.mean(axis=0)
        batch_var = batch.var(axis=0)
        batch_count = batch.shape[0]

        delta = batch_mean - self.mean
        total_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta**2 * self.count * batch_count / total_count

        self.mean = new_mean
        self.var = m2 / total_count
        self.count = total_count

    def normalize(self, data: np.ndarray) -> np.ndarray:
        """Normalize data using current statistics."""
        return ((data - self.mean) / np.sqrt(self.var + 1e-8)).astype(np.float32)

    def denormalize(self, data: np.ndarray) -> np.ndarray:
        """Reverse normalization."""
        return (data * np.sqrt(self.var + 1e-8) + self.mean).astype(np.float32)


def compute_normalization_stats(
    data: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute mean and std from a dataset.

    Args:
        data: Array of shape (N, D).

    Returns:
        Dict with 'mean' and 'std' arrays.
    """
    return {
        "mean": data.mean(axis=0).astype(np.float32),
        "std": data.std(axis=0).astype(np.float32) + 1e-8,
    }
