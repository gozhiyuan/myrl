#!/usr/bin/env python3
"""Verify that all dependencies are installed and importable."""

import sys


def check_import(module_name: str, display_name: str | None = None) -> bool:
    display_name = display_name or module_name
    try:
        mod = __import__(module_name)
        version = getattr(mod, "__version__", "unknown")
        print(f"  [OK] {display_name} ({version})")
        return True
    except ImportError as e:
        print(f"  [FAIL] {display_name}: {e}")
        return False


def main() -> None:
    print("Checking core dependencies...")
    results = []
    results.append(check_import("torch", "PyTorch"))
    results.append(check_import("gymnasium", "Gymnasium"))
    results.append(check_import("stable_baselines3", "Stable-Baselines3"))
    results.append(check_import("hydra", "Hydra"))
    results.append(check_import("omegaconf", "OmegaConf"))
    results.append(check_import("h5py", "h5py"))
    results.append(check_import("numpy", "NumPy"))
    results.append(check_import("scipy", "SciPy"))
    results.append(check_import("matplotlib", "Matplotlib"))
    results.append(check_import("onnx", "ONNX"))
    results.append(check_import("onnxruntime", "ONNX Runtime"))

    print("\nChecking optional dependencies...")
    check_import("wandb", "Weights & Biases")

    print("\nChecking MuJoCo...")
    try:
        import gymnasium as gym

        env = gym.make("Reacher-v4")
        env.reset()
        env.step(env.action_space.sample())
        env.close()
        print("  [OK] MuJoCo Reacher-v4 works")
    except Exception as e:
        print(f"  [WARN] MuJoCo Reacher-v4 failed: {e}")
        print("  Fallback: CartPole-v1 can be used for testing")
        results.append(False)

    print("\nChecking src package...")
    try:
        import src  # noqa: F401

        print("  [OK] src package importable")
    except ImportError as e:
        print(f"  [FAIL] src package: {e}")
        results.append(False)

    print()
    if all(results):
        print("All checks passed!")
    else:
        print("Some checks failed. See above for details.")
        sys.exit(1)


if __name__ == "__main__":
    main()
