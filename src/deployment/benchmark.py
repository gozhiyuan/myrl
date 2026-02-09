"""Latency benchmarking for ONNX inference."""

from __future__ import annotations

import time

import numpy as np

from src.deployment.inference import PolicyInference


def benchmark_latency(
    inference: PolicyInference,
    obs_dim: int,
    num_warmup: int = 100,
    num_runs: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Measure inference latency.

    Args:
        inference: PolicyInference instance.
        obs_dim: Observation dimension.
        num_warmup: Warmup iterations.
        num_runs: Timed iterations.
        seed: Random seed.

    Returns:
        Dict with p50, p95, p99, mean latency in milliseconds.
    """
    rng = np.random.RandomState(seed)

    # Warmup
    for _ in range(num_warmup):
        obs = rng.randn(obs_dim).astype(np.float32)
        inference.predict(obs)

    # Timed runs
    latencies = []
    for _ in range(num_runs):
        obs = rng.randn(obs_dim).astype(np.float32)
        start = time.perf_counter()
        inference.predict(obs)
        elapsed = (time.perf_counter() - start) * 1000  # ms
        latencies.append(elapsed)

    latencies_arr = np.array(latencies)
    return {
        "p50_ms": float(np.percentile(latencies_arr, 50)),
        "p95_ms": float(np.percentile(latencies_arr, 95)),
        "p99_ms": float(np.percentile(latencies_arr, 99)),
        "mean_ms": float(latencies_arr.mean()),
    }
