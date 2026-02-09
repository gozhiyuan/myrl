"""Plotting utilities for evaluation results."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_learning_curve(
    losses: list[float] | np.ndarray,
    title: str = "Learning Curve",
    ylabel: str = "Loss",
    save_path: str | Path | None = None,
) -> None:
    """Plot a learning curve.

    Args:
        losses: Loss values per epoch.
        title: Plot title.
        ylabel: Y-axis label.
        save_path: If given, save figure to this path.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(losses)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_uncertainty_vs_error(
    uncertainties: np.ndarray,
    errors: np.ndarray,
    title: str = "Uncertainty vs Prediction Error",
    save_path: str | Path | None = None,
) -> None:
    """Scatter plot of uncertainty vs prediction error.

    Args:
        uncertainties: (N,) uncertainty scores.
        errors: (N,) prediction errors.
        title: Plot title.
        save_path: If given, save figure to this path.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(uncertainties, errors, alpha=0.3, s=10)
    ax.set_xlabel("Uncertainty")
    ax.set_ylabel("Prediction Error")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    # Correlation
    corr = np.corrcoef(uncertainties, errors)[0, 1]
    ax.text(
        0.05,
        0.95,
        f"Correlation: {corr:.3f}",
        transform=ax.transAxes,
        verticalalignment="top",
    )

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
