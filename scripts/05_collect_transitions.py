#!/usr/bin/env python3
"""Collect transition data from a trained policy."""

import argparse

from src.data.collectors import collect_rollouts
from src.envs.registry import make_env
from src.policies.utils import load_policy_fn
from src.utils.seed import set_global_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect transitions from policy")
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/bc_policy.pt",
        help="Path to BC (.pt) or PPO (.zip) checkpoint",
    )
    parser.add_argument("--env-id", default="Reacher-v4")
    parser.add_argument("--num-episodes", type=int, default=100)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="data/transitions/transitions.h5")
    parser.add_argument("--fast", action="store_true", help="Quick smoke test mode")
    args = parser.parse_args()

    if args.fast:
        args.num_episodes = 5

    set_global_seed(args.seed)
    env = make_env(env_id=args.env_id, seed=args.seed)

    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    policy_fn = load_policy_fn(
        args.checkpoint,
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_size=args.hidden_size,
    )

    print(f"Collecting {args.num_episodes} episodes...")
    path = collect_rollouts(
        policy_fn=policy_fn,
        env=env,
        num_episodes=args.num_episodes,
        save_path=args.output,
        seed=args.seed,
    )
    print(f"Saved transitions to {path}")

    env.close()


if __name__ == "__main__":
    main()
