"""Tests for ONNX export and inference."""

import numpy as np
import torch

from src.deployment.benchmark import benchmark_latency
from src.deployment.inference import PolicyInference
from src.deployment.onnx_export import export_to_onnx


def test_onnx_export(bc_policy, reacher_env, tmp_dir):
    obs_dim = reacher_env.observation_space.shape[0]
    path = tmp_dir / "test_policy.onnx"
    result = export_to_onnx(bc_policy, obs_dim=obs_dim, save_path=path)
    assert result.exists()


def test_onnx_inference_matches_pytorch(bc_policy, reacher_env, tmp_dir):
    obs_dim = reacher_env.observation_space.shape[0]
    onnx_path = tmp_dir / "test_policy.onnx"
    export_to_onnx(bc_policy, obs_dim=obs_dim, save_path=onnx_path)

    inference = PolicyInference(onnx_path)
    obs = np.random.randn(obs_dim).astype(np.float32)

    # ONNX prediction
    onnx_action = inference.predict(obs)

    # PyTorch prediction
    bc_policy.eval()
    with torch.no_grad():
        torch_action = bc_policy(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()

    np.testing.assert_allclose(onnx_action, torch_action, atol=1e-5)


def test_onnx_batch_inference(bc_policy, reacher_env, tmp_dir):
    obs_dim = reacher_env.observation_space.shape[0]
    onnx_path = tmp_dir / "test_policy.onnx"
    export_to_onnx(bc_policy, obs_dim=obs_dim, save_path=onnx_path)

    inference = PolicyInference(onnx_path)
    batch_obs = np.random.randn(8, obs_dim).astype(np.float32)
    actions = inference.predict(batch_obs)
    assert actions.shape == (8, reacher_env.action_space.shape[0])


def test_benchmark_latency(bc_policy, reacher_env, tmp_dir):
    obs_dim = reacher_env.observation_space.shape[0]
    onnx_path = tmp_dir / "test_policy.onnx"
    export_to_onnx(bc_policy, obs_dim=obs_dim, save_path=onnx_path)

    inference = PolicyInference(onnx_path)
    results = benchmark_latency(inference, obs_dim=obs_dim, num_warmup=10, num_runs=50)

    assert "p50_ms" in results
    assert "p95_ms" in results
    assert "p99_ms" in results
    assert "mean_ms" in results
    assert results["p50_ms"] > 0
