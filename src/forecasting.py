"""Shared direct multi-horizon point forecasting."""

from time import perf_counter

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import Ridge

from config import QuantumConfig
from quantum_reservoir import QuantumReservoir


def standardize_history(values, train_end):
    """Fit scaling on observed training values and carry observations forward."""
    train = values[:train_end]
    finite_train = train[np.isfinite(train)]
    if not finite_train.size:
        raise ValueError("Insufficient training observations.")
    center = finite_train.mean()
    scale = max(finite_train.std(), 1e-12)
    present = np.isfinite(values)
    source = np.maximum.accumulate(np.where(present, np.arange(len(values)), -1))
    available = np.where(source >= 0, values[np.maximum(source, 0)], center)
    return (available - center) / scale, center, scale


def point_forecasts(values, train_end, horizon, seed, model="gru", lags=12, device="cpu",
                    quantum_config=None, ridge_alpha=1.0, *, quantum_features=None):
    """Return forecasts indexed by verification time and a training-only residual scaler."""
    start = perf_counter()
    values = np.asarray(values, dtype=float)
    if not 1 <= horizon < train_end - lags:
        raise ValueError("Insufficient training observations for this horizon.")

    # Carry forward only observations available at each forecast origin.
    series, center, scale = standardize_history(values, train_end)
    present = np.isfinite(values)
    targets = np.arange(lags - 1 + horizon, len(series))
    fit = (targets < train_end) & present[targets]
    y = (values[targets[fit]] - center) / scale
    if len(y) < 2:
        raise ValueError("Insufficient observed training targets.")
    if model == "qrc":
        if quantum_features is None:
            quantum_features, _ = QuantumReservoir(quantum_config or QuantumConfig(), seed, device).transform(series)
        x = quantum_features[targets - horizon]
        fitted = Ridge(alpha=ridge_alpha).fit(x[fit], y).predict(x)
    elif model == "ridge":
        x = sliding_window_view(series, lags)[:len(targets)]
        fitted = Ridge(alpha=ridge_alpha).fit(x[fit], y).predict(x)
    elif model == "gru":
        x = sliding_window_view(series, lags)[:len(targets)]
        fitted = _gru(x, fit, y, seed, device)
    else:
        raise ValueError(f"Unknown forecaster {model!r}.")

    point = np.full(len(values), np.nan)
    point[targets] = fitted * scale + center
    residuals = values - point
    training_errors = residuals[targets[fit]]
    residual_std = max(training_errors.std(), 1e-12)
    normalized = (residuals - training_errors.mean()) / residual_std
    # A missing observation advances time with a neutral input and supplies no label.
    return point, residuals, np.nan_to_num(normalized, nan=0.0), perf_counter() - start


def _gru(x, fit, y, seed, device):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    if device == "cpu":
        torch.set_num_threads(1)
    else:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    recurrent = nn.GRU(1, 32, batch_first=True, device=device)
    readout = nn.Linear(32, 1, device=device)
    optimizer = torch.optim.Adam(
        [*recurrent.parameters(), *readout.parameters()], lr=0.003
    )
    train_x = torch.tensor(x[fit, :, None], dtype=torch.float32, device=device)
    train_y = torch.tensor(y, dtype=torch.float32, device=device)
    rng = np.random.default_rng(seed)
    for _ in range(20):
        for indices in np.array_split(rng.permutation(len(y)), (len(y) + 127) // 128):
            optimizer.zero_grad()
            _, hidden = recurrent(train_x[indices])
            predictions = readout(hidden[0]).squeeze(-1)
            nn.functional.mse_loss(predictions, train_y[indices]).backward()
            optimizer.step()
    with torch.no_grad():
        full = torch.tensor(x[:, :, None].copy(), dtype=torch.float32, device=device)
        return np.concatenate([
            readout(recurrent(batch)[1][0]).squeeze(-1).cpu().numpy()
            for batch in full.split(512)
        ])
