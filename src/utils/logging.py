"""Weights & Biases integration wrapper."""

from __future__ import annotations

from typing import Any

_run = None


def init_wandb(
    project: str = "robotics-rl",
    name: str | None = None,
    config: dict | None = None,
    enabled: bool = True,
) -> Any:
    """Initialize a W&B run. No-op if disabled or wandb unavailable.

    Args:
        project: W&B project name.
        name: Run name.
        config: Config dict to log.
        enabled: Set False to skip initialization.

    Returns:
        The wandb run object, or None.
    """
    global _run
    if not enabled:
        return None
    try:
        import wandb

        _run = wandb.init(project=project, name=name, config=config)
        return _run
    except ImportError:
        print("wandb not installed, logging disabled")
        return None


def log_metrics(metrics: dict[str, float], step: int | None = None) -> None:
    """Log metrics to W&B if active, otherwise no-op."""
    if _run is None:
        return
    import wandb

    wandb.log(metrics, step=step)


def finish_wandb() -> None:
    """Finish the active W&B run."""
    global _run
    if _run is not None:
        import wandb

        wandb.finish()
        _run = None
