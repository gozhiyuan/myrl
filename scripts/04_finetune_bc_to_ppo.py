#!/usr/bin/env python3
"""Fine-tune a BC policy using PPO."""

import argparse

from stable_baselines3 import PPO

from src.envs.registry import make_env
from src.policies.utils import load_policy, transfer_weights_to_sb3
from src.utils.seed import set_global_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune BC policy with PPO")
    parser.add_argument("--bc-checkpoint", default="checkpoints/bc_policy.pt")
    parser.add_argument("--env-id", default="Reacher-v4")
    parser.add_argument("--total-timesteps", type=int, default=50_000)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="checkpoints/ppo_finetuned.zip")
    parser.add_argument("--fast", action="store_true", help="Quick smoke test mode")
    args = parser.parse_args()

    if args.fast:
        args.total_timesteps = 2048

    set_global_seed(args.seed)
    env = make_env(env_id=args.env_id, seed=args.seed)

    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    # Load BC policy
    bc_policy = load_policy(
        args.bc_checkpoint,
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_size=args.hidden_size,
    )

    # Create PPO with same architecture and transfer weights
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=args.lr,
        policy_kwargs={"net_arch": [args.hidden_size, args.hidden_size]},
        seed=args.seed,
        verbose=1,
    )
    transfer_weights_to_sb3(bc_policy, model)

    print(f"Fine-tuning BC->PPO for {args.total_timesteps} timesteps...")
    model.learn(total_timesteps=args.total_timesteps)
    model.save(args.output)
    print(f"Saved finetuned model to {args.output}")

    env.close()


if __name__ == "__main__":
    main()
