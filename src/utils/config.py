"""Hydra configuration helpers."""

from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

CONFIGS_DIR = Path(__file__).resolve().parent.parent.parent / "configs"


def load_config(overrides: list[str] | None = None) -> DictConfig:
    """Load Hydra configuration with optional CLI overrides.

    Args:
        overrides: List of Hydra-style overrides, e.g. ["env=pusher", "policy.lr=1e-4"].

    Returns:
        Merged DictConfig.
    """
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose(config_name="config", overrides=overrides or [])
    return cfg


def print_config(cfg: DictConfig) -> None:
    """Pretty-print a config to stdout."""
    print(OmegaConf.to_yaml(cfg))
