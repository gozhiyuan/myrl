#!/usr/bin/env python3
"""Generate demonstration data from the environment."""

import argparse

from src.data.collectors import generate_demos
from src.envs.registry import make_env
from src.utils.seed import set_global_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate demonstration data")
    parser.add_argument("--env-id", default="Reacher-v4", help="Gymnasium env ID")
    parser.add_argument("--num-episodes", type=int, default=100)
    parser.add_argument(
        "--policy",
        choices=["scripted", "random"],
        default="scripted",
        help="Demonstration policy type",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="data/demos/demos.h5")
    parser.add_argument("--fast", action="store_true", help="Quick smoke test mode")
    args = parser.parse_args()

    if args.fast:
        args.num_episodes = 5

    set_global_seed(args.seed)
    env = make_env(env_id=args.env_id, seed=args.seed)

    print(
        f"Generating {args.num_episodes} demo episodes in {args.env_id} "
        f"with {args.policy} policy..."
    )
    path = generate_demos(
        env=env,
        num_episodes=args.num_episodes,
        save_path=args.output,
        seed=args.seed,
        policy_type=args.policy,
    )
    print(f"Saved demos to {path}")
    env.close()


if __name__ == "__main__":
    main()
