#!/usr/bin/env python3
"""Analyze world model predictions and uncertainty."""

import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import TransitionDataset
from src.envs.registry import make_env
from src.evaluation.visualization import plot_uncertainty_vs_error
from src.utils.seed import set_global_seed
from src.world_model.ensemble import EnsembleDynamicsModel
from src.world_model.uncertainty import compute_uncertainty_score


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze world model")
    parser.add_argument("--checkpoint", default="checkpoints/world_model.pt")
    parser.add_argument("--data-path", default="data/transitions/transitions.h5")
    parser.add_argument("--env-id", default="Reacher-v4")
    parser.add_argument("--ensemble-size", type=int, default=5)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true", help="Quick smoke test mode")
    args = parser.parse_args()

    set_global_seed(args.seed)

    env = make_env(env_id=args.env_id)
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    env.close()

    # Load model
    model = EnsembleDynamicsModel(
        obs_dim=obs_dim,
        action_dim=action_dim,
        ensemble_size=args.ensemble_size,
        hidden_size=args.hidden_size,
    )
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True))
    model.eval()

    # Load data
    dataset = TransitionDataset(args.data_path)
    loader = DataLoader(dataset, batch_size=512, shuffle=False)

    # Compute predictions, errors, and uncertainties
    all_errors = []
    all_uncertainties = []

    with torch.no_grad():
        for obs, action, next_obs, _reward in loader:
            target_delta = next_obs - obs
            mean_delta, _ = model.predict(obs, action)
            error = (mean_delta - target_delta).pow(2).mean(dim=-1)  # per-sample MSE
            uncertainty = compute_uncertainty_score(model, obs, action)

            all_errors.append(error.numpy())
            all_uncertainties.append(uncertainty.numpy())

    errors = np.concatenate(all_errors)
    uncertainties = np.concatenate(all_uncertainties)

    corr = np.corrcoef(uncertainties, errors)[0, 1]
    print(f"Uncertainty-error correlation: {corr:.4f}")
    print(f"Mean prediction error (MSE): {errors.mean():.6f}")
    print(f"Mean uncertainty: {uncertainties.mean():.6f}")

    # Plot
    plot_uncertainty_vs_error(
        uncertainties,
        errors,
        save_path="outputs/figures/uncertainty_vs_error.png",
    )
    print("Saved plot to outputs/figures/uncertainty_vs_error.png")


if __name__ == "__main__":
    main()
