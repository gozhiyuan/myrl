"""ONNX Runtime inference wrapper."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort


class PolicyInference:
    """Run policy inference via ONNX Runtime."""

    def __init__(self, model_path: str | Path):
        """Load an ONNX model.

        Args:
            model_path: Path to .onnx file.
        """
        self.session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def predict(self, obs: np.ndarray) -> np.ndarray:
        """Run inference on a single observation or batch.

        Args:
            obs: Observation array, shape (obs_dim,) or (batch, obs_dim).

        Returns:
            Action array, same batch shape.
        """
        single = obs.ndim == 1
        if single:
            obs = obs[np.newaxis, :]

        obs = obs.astype(np.float32)
        result = self.session.run(
            [self.output_name], {self.input_name: obs}
        )[0]

        if single:
            result = result[0]

        return result
