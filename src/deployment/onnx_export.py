"""Export PyTorch policy to ONNX format."""

from __future__ import annotations

from pathlib import Path

import torch

from src.policies.networks import BCPolicy


def export_module_to_onnx(
    module: torch.nn.Module,
    obs_dim: int,
    save_path: str | Path = "checkpoints/policy.onnx",
    opset_version: int = 17,
) -> Path:
    """Export a torch module to ONNX.

    Args:
        module: Torch module with signature forward(obs) -> action.
        obs_dim: Observation dimension.
        save_path: Output ONNX file path.
        opset_version: ONNX opset version.

    Returns:
        Path to the saved ONNX file.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    module.eval()
    dummy_input = torch.randn(1, obs_dim)

    torch.onnx.export(
        module,
        dummy_input,
        str(save_path),
        opset_version=opset_version,
        input_names=["observation"],
        output_names=["action"],
        dynamic_axes={
            "observation": {0: "batch_size"},
            "action": {0: "batch_size"},
        },
    )

    return save_path


def export_to_onnx(
    policy: BCPolicy,
    obs_dim: int,
    save_path: str | Path = "checkpoints/policy.onnx",
    opset_version: int = 17,
) -> Path:
    """Backward-compatible BC policy ONNX export."""
    return export_module_to_onnx(
        module=policy,
        obs_dim=obs_dim,
        save_path=save_path,
        opset_version=opset_version,
    )


class DeterministicSB3PolicyWrapper(torch.nn.Module):
    """Wrap an SB3 policy to emit deterministic actions for ONNX export."""

    def __init__(self, sb3_policy: torch.nn.Module):
        super().__init__()
        self.sb3_policy = sb3_policy

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        actions, _, _ = self.sb3_policy(obs, deterministic=True)
        return actions
