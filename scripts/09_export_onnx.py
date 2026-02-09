#!/usr/bin/env python3
"""Export a trained policy to ONNX and benchmark inference latency."""

import argparse
from pathlib import Path

from stable_baselines3 import PPO

from src.deployment.benchmark import benchmark_latency
from src.deployment.inference import PolicyInference
from src.deployment.onnx_export import (
    DeterministicSB3PolicyWrapper,
    export_module_to_onnx,
    export_to_onnx,
)
from src.envs.registry import make_env
from src.policies.utils import load_policy
from src.utils.seed import set_global_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Export policy to ONNX")
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/bc_policy.pt",
        help="Path to BC (.pt) or PPO (.zip) checkpoint",
    )
    parser.add_argument("--env-id", default="Reacher-v4")
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="checkpoints/policy.onnx")
    parser.add_argument("--benchmark", action="store_true", help="Run latency benchmark")
    parser.add_argument("--fast", action="store_true", help="Quick smoke test mode")
    args = parser.parse_args()

    set_global_seed(args.seed)
    env = make_env(env_id=args.env_id)
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    env.close()

    checkpoint_path = Path(args.checkpoint)
    if checkpoint_path.suffix == ".zip":
        model = PPO.load(str(checkpoint_path), device="cpu")
        wrapped = DeterministicSB3PolicyWrapper(model.policy)
        onnx_path = export_module_to_onnx(
            wrapped, obs_dim=obs_dim, save_path=args.output
        )
    else:
        policy = load_policy(
            args.checkpoint,
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_size=args.hidden_size,
        )
        onnx_path = export_to_onnx(policy, obs_dim=obs_dim, save_path=args.output)

    print(f"Exported ONNX model to {onnx_path}")

    if args.benchmark:
        inference = PolicyInference(onnx_path)
        num_runs = 100 if args.fast else 1000
        results = benchmark_latency(inference, obs_dim=obs_dim, num_runs=num_runs)
        print(f"Latency — p50: {results['p50_ms']:.3f}ms, "
              f"p95: {results['p95_ms']:.3f}ms, "
              f"p99: {results['p99_ms']:.3f}ms, "
              f"mean: {results['mean_ms']:.3f}ms")


if __name__ == "__main__":
    main()
