#!/usr/bin/env python3
"""Train PPO from scratch using Stable-Baselines3."""

import argparse

from stable_baselines3 import PPO

from src.envs.registry import make_env
from src.utils.seed import set_global_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO from scratch")
    parser.add_argument("--env-id", default="Reacher-v4")
    parser.add_argument("--total-timesteps", type=int, default=100_000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--n-steps", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="checkpoints/ppo_scratch.zip")
    parser.add_argument("--fast", action="store_true", help="Quick smoke test mode")
    args = parser.parse_args()

    if args.fast:
        args.total_timesteps = 2048

    set_global_seed(args.seed)
    env = make_env(env_id=args.env_id, seed=args.seed)

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=args.lr,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        seed=args.seed,
        verbose=1,
    )

    print(f"Training PPO for {args.total_timesteps} timesteps...")
    model.learn(total_timesteps=args.total_timesteps)
    model.save(args.output)
    print(f"Saved model to {args.output}")

    env.close()


if __name__ == "__main__":
    main()
