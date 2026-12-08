"""Prequential calibration with labels indexed by their time of arrival."""

from time import perf_counter

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from classical_reservoir import residual_windows
from similarity import similarity_scores, softmax_weights


def weighted_quantiles(values, weights, probabilities):
    """Invert the right-continuous empirical CDF on its positive-mass support."""
    values, weights = np.asarray(values), np.asarray(weights, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    if (values.ndim != 1 or values.shape != weights.shape
            or np.isnan(values).any() or not np.isfinite(weights).all()
            or np.any(weights < 0) or not np.any(weights > 0)
            or not np.all((0 <= probabilities) & (probabilities <= 1))):
        raise ValueError("Invalid values, weights or probabilities.")
    order = np.flatnonzero(weights > 0)
    order = order[np.argsort(values[order], kind="stable")]
    scaled = weights[order] / np.max(weights)
    cumulative = np.cumsum(scaled)
    cumulative /= cumulative[-1]
    indices = np.searchsorted(cumulative, probabilities)
    indices = np.where(probabilities == 1, len(order) - 1, indices)
    return values[order[indices]]


def residual_intervals(values, weights, levels, config, rng):
    alpha = 1 - np.asarray(levels)
    if config.asymmetric:
        beta = alpha[:, None] * np.linspace(0, 1, config.beta_points)
    else:
        beta = alpha[:, None] / 2
    probabilities = np.stack((beta, np.clip(1 - alpha[:, None] + beta, 0, 1)), axis=-1)
    if config.quantiles == "sample":
        sample = rng.choice(values, size=len(values), replace=True, p=weights)
        bounds = np.quantile(sample, probabilities.ravel()).reshape(probabilities.shape)
    elif config.quantiles == "direct":
        bounds = weighted_quantiles(values, weights, probabilities)
    else:
        raise ValueError(f"Unknown quantile estimator {config.quantiles!r}.")
    optimal = (bounds[..., 1] - bounds[..., 0]).argmin(axis=1)
    return bounds[np.arange(len(levels)), optimal]


def calibration_indices(observed_labels, origin, window=None):
    """Select the most recent sorted verification times observed by origin."""
    end = np.searchsorted(observed_labels, origin, side="right")
    first = 0 if window is None else max(0, end - window)
    return observed_labels[first:end]


def recency_prior(labels, origin, config):
    if config.decay == "none":
        return None
    if config.decay == "rank":
        return np.arange(len(labels)) if len(labels) > 1 else np.ones(1)
    if config.decay == "inverse_age":
        return 1 / (origin - labels + 1)
    raise ValueError(f"Unknown recency rule {config.decay!r}.")


class SequentialQuantileForest:
    """SPCI with leaf-frequency conditional weights and scheduled refits."""

    def __init__(self, residuals, seed, lags=10, refit_every=25, min_leaf=5):
        self.features = residual_windows(np.nan_to_num(residuals, nan=0.0), lags)
        self.seed = seed
        self.refit_every = refit_every
        self.next_refit = -1
        self.min_leaf = min_leaf

    def weights(self, labels, origin, horizon, residuals):
        if origin >= self.next_refit:
            self.labels = labels.copy()
            x = self.features[labels - horizon]
            self.forest = RandomForestRegressor(
                n_estimators=24, min_samples_leaf=self.min_leaf, max_features=0.7,
                bootstrap=False, random_state=self.seed, n_jobs=1,
            ).fit(x, residuals[labels])
            self.training_leaves = self.forest.apply(x)
            self.next_refit = origin + self.refit_every
        neighbors = self.training_leaves == self.forest.apply(self.features[origin:origin + 1])
        return self.labels, (neighbors / neighbors.sum(axis=0)).mean(axis=1)


def evaluate_intervals(residuals, point, targets, horizon, calibration_start, levels, method,
                       config, seed, states=None, refit_every=25):
    """Evaluate rolling-origin intervals using a common target grid."""
    if (horizon < 1 or (config.window is not None and config.window < 1)
            or config.beta_points < 2 or not 0 < config.decay_rate <= 1
            or not targets.size or np.any(np.diff(targets) <= 0)
            or np.any(targets < horizon) or np.any(targets >= len(residuals))
            or not np.all((np.asarray(levels) > 0) & (np.asarray(levels) < 1))):
        raise ValueError("Invalid forecast grid or interval configuration.")
    start = perf_counter()
    rng = np.random.default_rng(seed)
    bounds = np.empty((len(targets), len(levels), 2))
    ess = np.empty(len(targets))
    used = np.empty(len(targets), dtype=int)
    if method == "SPCI":
        forest = SequentialQuantileForest(
            residuals, seed, refit_every=refit_every, min_leaf=config.spci_min_leaf
        )
    first_label = max(calibration_start, horizon)
    observed_labels = first_label + np.flatnonzero(np.isfinite(residuals[first_label:]))
    if method == "SCP":
        observed_labels = observed_labels[observed_labels <= targets[0] - horizon]

    for i, target in enumerate(targets):
        origin = target - horizon
        labels = calibration_indices(observed_labels, origin, config.window)
        if not labels.size:
            raise ValueError(f"No observed calibration labels at origin {origin}.")
        if method in {"SCP", "Rolling SCP", "NexCP"}:
            raw = (config.decay_rate ** (target - labels) if method == "NexCP"
                   else np.ones(len(labels)))
            weights = (raw / raw.sum() if method != "NexCP" else
                       softmax_weights((labels - labels[-1]) * np.log(config.decay_rate), 1.0))
            radius = weighted_quantiles(
                np.r_[np.abs(residuals[labels]), np.inf],
                np.r_[raw, 1.0], levels,
            )
            offsets = np.column_stack((-radius, radius))
        elif method == "SPCI":
            labels, weights = forest.weights(labels, origin, horizon, residuals)
            offsets = residual_intervals(residuals[labels], weights, levels, config, rng)
        else:
            scores = similarity_scores(
                states[origin], states[labels - horizon], config.similarity, config.rbf_bandwidth
            )
            weights = softmax_weights(scores, config.temperature, recency_prior(labels, origin, config))
            offsets = residual_intervals(residuals[labels], weights, levels, config, rng)
        bounds[i] = point[target] + offsets
        ess[i] = 1 / np.sum(weights ** 2)
        used[i] = len(labels)
    return bounds, ess, used, perf_counter() - start
