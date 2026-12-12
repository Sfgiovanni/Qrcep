"""Synthetic benchmarks and chronological loading of real series."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

SYNTHETIC = ("paper-ar", "heteroscedastic-ar", "mackey-glass", "lorenz", "regime-scale")
REAL = ("solar", "beijing", "exchange", "acea")


def chronological_splits(length):
    """Split the original middle 40% into 10% validation and 30% calibration."""
    return int(0.4 * length), int(0.5 * length), int(0.8 * length)


def generate_series(name, length, seed):
    rng = np.random.default_rng(seed)
    regime = np.zeros(length, dtype=int)
    if name == "paper-ar":
        first = int(0.6 * length)
        changes = np.linspace(first, length, 4, dtype=int)[:-1]
        regime = np.searchsorted(changes, np.arange(length), side="right")
        phi = np.array([-0.9, 0.3, -0.5, 0.7])[regime]
        noise = rng.normal(size=length)
        values = np.zeros(length)
        for i in range(1, length):
            values[i] = phi[i] * values[i - 1] + noise[i]
    elif name in {"heteroscedastic-ar", "regime-scale"}:
        noise = rng.normal(size=length)
        if name == "regime-scale":
            regime = np.searchsorted(np.array([0.60, 0.83, 0.92]) * length, np.arange(length))
        scales = np.array([1.0, 0.5, 2.0, 0.8])
        values = np.zeros(length)
        for i in range(1, length):
            scale = (0.4 + 0.65 * abs(values[i - 1])
                     if name == "heteroscedastic-ar" else scales[regime[i]])
            values[i] = 0.5 * values[i - 1] + scale * noise[i]
    elif name == "mackey-glass":
        dt, delay, burn = 0.1, 170, 2000
        history = np.empty(delay + burn + 10 * length)
        history[:delay + 1] = rng.uniform(0.9, 1.3, delay + 1)
        for i in range(delay + 1, len(history)):
            lag = history[i - 1 - delay]
            history[i] = history[i - 1] + dt * (
                0.2 * lag / (1 + lag ** 10) - 0.1 * history[i - 1]
            )
        values = history[delay + burn::10]
    elif name == "lorenz":
        def derivative(_, state):
            x, y, z = state
            return 10 * (y - x), x * (28 - z) - y, x * y - (8 / 3) * z

        times = 0.05 * (np.arange(length) + 400)
        solution = solve_ivp(
            derivative, (0, times[-1]), rng.uniform(-1, 1, 3), t_eval=times,
            rtol=1e-8, atol=1e-10,
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        values = solution.y[0]
    else:
        raise ValueError(f"Unknown synthetic series {name!r}.")
    return pd.DataFrame({"value": values, "regime": regime})


def load_series(name, length, seed, csv=None, column=None, time_column=None):
    if name in SYNTHETIC:
        return generate_series(name, length, seed)
    if csv is None or column is None:
        raise ValueError("Real datasets require --csv and --column.")
    path = Path(csv)
    frame = pd.read_csv(path)
    if time_column:
        time = pd.to_datetime(frame[time_column], errors="raise")
        if time.isna().any() or not time.is_monotonic_increasing or time.duplicated().any():
            raise ValueError("Expected strictly increasing, unique timestamps.")
    values = pd.to_numeric(frame[column], errors="raise").replace([np.inf, -np.inf], np.nan)
    return pd.DataFrame({"value": values, "regime": 0})
