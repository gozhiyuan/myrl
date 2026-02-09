#!/usr/bin/env python3
"""Train a behavior cloning policy."""

import argparse

from torch.utils.data import DataLoader, random_split

from src.data.dataset import BCDataset
from src.envs.registry import make_env
from src.policies.bc import BCTrainer
from src.policies.networks import BCPolicy
from src.utils.seed import set_global_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BC policy")
    parser.add_argument("--demo-path", default="data/demos/demos.h5")
    parser.add_argument("--env-id", default="Reacher-v4")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="checkpoints/bc_policy.pt")
    parser.add_argument("--fast", action="store_true", help="Quick smoke test mode")
    args = parser.parse_args()

    if args.fast:
        args.epochs = 5

    set_global_seed(args.seed)

    # Get env dimensions
    env = make_env(env_id=args.env_id)
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    env.close()

    # Load data
    dataset = BCDataset(args.demo_path)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)

    # Train
    policy = BCPolicy(obs_dim, action_dim, args.hidden_size)
    trainer = BCTrainer(policy, lr=args.lr)

    print(f"Training BC for {args.epochs} epochs on {len(dataset)} samples...")
    history = trainer.train(train_loader, val_loader, epochs=args.epochs)

    trainer.save(args.output)
    print(f"Final train loss: {history['train_loss'][-1]:.6f}")
    print(f"Final val loss: {history['val_loss'][-1]:.6f}")
    print(f"Saved policy to {args.output}")


if __name__ == "__main__":
    main()
