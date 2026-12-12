"""Vector and mixed-state similarities for calibrated neighborhoods."""

import numpy as np
from scipy.special import logsumexp


def density_square_roots(states):
    eigenvalues, eigenvectors = np.linalg.eigh(states)
    return (eigenvectors * np.sqrt(np.maximum(eigenvalues, 0))[..., None, :]) @ (
        eigenvectors.conj().swapaxes(-1, -2)
    )


def similarity_scores(query, history, method, bandwidth=1.0, *, query_root=None):
    if method in {"dot", "cosine"}:
        score = history @ query
        if method == "cosine":
            norm = np.linalg.norm(history, axis=1) * np.linalg.norm(query)
            score = np.divide(score, norm, out=np.zeros_like(score), where=norm > 0)
        return score
    if method == "rbf":
        if not np.isfinite(bandwidth) or bandwidth <= 0:
            raise ValueError("RBF bandwidth must be positive and finite.")
        delta = (history - query) / bandwidth
        return np.exp(-0.5 * np.einsum("ij,ij->i", delta, delta))
    if method == "hs":
        return np.einsum("ij,sji->s", query, history).real
    if method == "fidelity":
        root = density_square_roots(query) if query_root is None else query_root
        product = root @ history @ root
        eigenvalues = np.linalg.eigvalsh(product)
        return np.clip(np.sqrt(np.maximum(eigenvalues, 0)).sum(axis=-1) ** 2, 0, 1)
    raise ValueError(f"Unknown similarity {method!r}.")


def softmax_weights(scores, temperature, prior=None):
    scores = np.asarray(scores, dtype=float)
    if (scores.ndim != 1 or not scores.size or not np.isfinite(scores).all()
            or not np.isfinite(temperature) or temperature <= 0):
        raise ValueError("Expected finite scores and a positive finite temperature.")
    weights = np.ones_like(scores)
    if prior is not None:
        weights = np.asarray(prior, dtype=float)
        if (weights.shape != scores.shape or not np.isfinite(weights).all()
                or np.any(weights < 0) or not np.any(weights > 0)):
            raise ValueError("Expected a nonnegative prior with positive mass.")
    support = weights > 0
    output = np.zeros_like(scores)
    with np.errstate(over="ignore"):
        logits = (scores[support] - scores[support].max()) / temperature
    logits += np.log(weights[support])
    output[support] = np.exp(logits - logsumexp(logits))
    return output / output.sum()
