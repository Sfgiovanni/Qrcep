"""Fixed leaky ESN and a causal, dimension-matched lag representation."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.linalg import eigvals

from config import ESNConfig


class EchoStateNetwork:
    def __init__(self, config: ESNConfig, seed: int):
        self.config = config
        if (config.features < 1 or not 0 < config.connectivity <= 1
                or not 0 < config.leak <= 1 or config.spectral_radius < 0):
            raise ValueError("Invalid ESN configuration.")
        rng = np.random.default_rng(seed)
        n = config.features
        weights = rng.uniform(-1, 1, (n, n))
        weights *= rng.random((n, n)) < config.connectivity
        radius = np.max(np.abs(eigvals(weights)))
        if radius == 0 and config.spectral_radius > 0:
            weights[0, 0] = 1.0
            radius = np.max(np.abs(eigvals(weights)))
        self.weights = weights * (config.spectral_radius / radius) if radius else weights
        self.input = config.input_scale * rng.uniform(-1, 1, n)
        self.bias = rng.uniform(-1, 1, n)

    def transform(self, inputs):
        state = np.zeros(self.config.features)
        states = np.empty((len(inputs), len(state)))
        leak = self.config.leak
        for i, value in enumerate(inputs):
            state = (1 - leak) * state + leak * np.tanh(
                self.weights @ state + self.input * value + self.bias
            )
            states[i] = state
        return states


def residual_windows(inputs, features):
    """Return windows ending at each index, with zero-padded warm-up."""
    if features < 1:
        raise ValueError("Window dimension must be positive.")
    return sliding_window_view(np.pad(inputs, (features - 1, 0)), features).copy()
