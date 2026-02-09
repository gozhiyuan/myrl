#!/usr/bin/env python3
"""Evaluate a trained policy."""

import argparse
import json
from pathlib import Path

import numpy as np

from src.envs.registry import make_env
from src.evaluation.metrics import evaluate_policy
from src.evaluation.statistical import bootstrap_ci
from src.policies.utils import load_policy_fn
from src.utils.seed import set_global_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained policy")
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/bc_policy.pt",
        help="Path to BC (.pt) or PPO (.zip) checkpoint",
    )
    parser.add_argument("--env-id", default="Reacher-v4")
    parser.add_argument("--num-episodes", type=int, default=100)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="outputs/evaluations/eval_results.json")
    parser.add_argument("--fast", action="store_true", help="Quick smoke test mode")
    args = parser.parse_args()

    if args.fast:
        args.num_episodes = 10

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

    print(f"Evaluating for {args.num_episodes} episodes...")
    results = evaluate_policy(policy_fn, env, num_episodes=args.num_episodes, seed=args.seed)

    # Bootstrap CI on returns
    # Re-collect returns for CI
    returns = []
    for ep in range(args.num_episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        ep_return = 0.0
        done = False
        while not done:
            action = policy_fn(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_return += reward
            done = terminated or truncated
        returns.append(ep_return)

    mean, ci_lo, ci_hi = bootstrap_ci(np.array(returns))
    results["ci_lower"] = ci_lo
    results["ci_upper"] = ci_hi

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Mean return: {results['mean_return']:.2f} [{ci_lo:.2f}, {ci_hi:.2f}]")
    print(f"Results saved to {args.output}")

    env.close()


if __name__ == "__main__":
    main()
