"""Uncertainty quantification for ensemble world models."""

from __future__ import annotations

import torch

from src.world_model.ensemble import EnsembleDynamicsModel


def compute_epistemic_uncertainty(
    model: EnsembleDynamicsModel,
    obs: torch.Tensor,
    action: torch.Tensor,
) -> torch.Tensor:
    """Compute epistemic uncertainty as ensemble disagreement.

    Args:
        model: Ensemble dynamics model.
        obs: (batch, obs_dim)
        action: (batch, action_dim)

    Returns:
        Scalar uncertainty per sample, shape (batch,).
    """
    model.eval()
    with torch.no_grad():
        preds = model(obs, action)  # (K, batch, obs_dim)
        # Variance across ensemble, then mean across state dimensions
        var = preds.var(dim=0).mean(dim=-1)  # (batch,)
    return var


def compute_uncertainty_score(
    model: EnsembleDynamicsModel,
    obs: torch.Tensor,
    action: torch.Tensor,
) -> torch.Tensor:
    """Compute combined uncertainty score.

    Phase 1: Only epistemic (ensemble disagreement).
    Phase 2 will add aleatoric (predicted variance) via Gaussian NLL.

    u = Var_ensemble(mu).mean(dim=-1)

    Args:
        model: Ensemble dynamics model.
        obs: (batch, obs_dim)
        action: (batch, action_dim)

    Returns:
        Uncertainty score per sample, shape (batch,).
    """
    return compute_epistemic_uncertainty(model, obs, action)
