"""Multi-step prediction using the world model."""

from __future__ import annotations

import torch

from src.world_model.ensemble import EnsembleDynamicsModel


def multistep_rollout(
    model: EnsembleDynamicsModel,
    initial_obs: torch.Tensor,
    actions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predict a trajectory using the world model.

    Args:
        model: Trained ensemble dynamics model.
        initial_obs: Starting observation, shape (obs_dim,) or (batch, obs_dim).
        actions: Action sequence, shape (horizon, action_dim) or (batch, horizon, action_dim).

    Returns:
        predicted_obs: (horizon+1, obs_dim) or (batch, horizon+1, obs_dim) predicted trajectory.
        uncertainties: (horizon, obs_dim) or (batch, horizon, obs_dim) epistemic uncertainty per step.
    """
    model.eval()

    # Handle unbatched input
    unbatched = initial_obs.dim() == 1
    if unbatched:
        initial_obs = initial_obs.unsqueeze(0)
        actions = actions.unsqueeze(0)

    horizon = actions.shape[1]

    predicted_obs = [initial_obs]
    uncertainties = []

    current_obs = initial_obs
    with torch.no_grad():
        for t in range(horizon):
            action_t = actions[:, t]
            mean_delta, var = model.predict(current_obs, action_t)
            next_obs = current_obs + mean_delta
            predicted_obs.append(next_obs)
            uncertainties.append(var)
            current_obs = next_obs

    predicted_obs = torch.stack(predicted_obs, dim=1)  # (batch, horizon+1, obs_dim)
    uncertainties = torch.stack(uncertainties, dim=1)  # (batch, horizon, obs_dim)

    if unbatched:
        predicted_obs = predicted_obs.squeeze(0)
        uncertainties = uncertainties.squeeze(0)

    return predicted_obs, uncertainties
