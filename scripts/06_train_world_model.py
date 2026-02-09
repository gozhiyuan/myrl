#!/usr/bin/env python3
"""Train the ensemble world model."""

import argparse

from torch.utils.data import DataLoader, random_split

from src.data.dataset import TransitionDataset
from src.envs.registry import make_env
from src.utils.seed import set_global_seed
from src.world_model.ensemble import EnsembleDynamicsModel
from src.world_model.training import WorldModelTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ensemble world model")
    parser.add_argument("--data-path", default="data/transitions/transitions.h5")
    parser.add_argument("--env-id", default="Reacher-v4")
    parser.add_argument("--ensemble-size", type=int, default=5)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="checkpoints/world_model.pt")
    parser.add_argument("--fast", action="store_true", help="Quick smoke test mode")
    args = parser.parse_args()

    if args.fast:
        args.epochs = 5
        args.ensemble_size = 2

    set_global_seed(args.seed)

    # Get env dimensions
    env = make_env(env_id=args.env_id)
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    env.close()

    # Load data
    dataset = TransitionDataset(args.data_path)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)

    # Train
    model = EnsembleDynamicsModel(
        obs_dim=obs_dim,
        action_dim=action_dim,
        ensemble_size=args.ensemble_size,
        hidden_size=args.hidden_size,
    )
    trainer = WorldModelTrainer(model, lr=args.lr)

    print(f"Training ensemble ({args.ensemble_size} models) for {args.epochs} epochs...")
    history = trainer.train(train_loader, val_loader, epochs=args.epochs)

    trainer.save(args.output)
    print(f"Final train loss: {history['train_loss'][-1]:.6f}")
    if "val_loss" in history:
        print(f"Final val loss: {history['val_loss'][-1]:.6f}")
    print(f"Saved world model to {args.output}")


if __name__ == "__main__":
    main()
