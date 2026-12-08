"""Immutable settings for point forecasting and interval construction."""

from dataclasses import dataclass


@dataclass(frozen=True)
class QuantumConfig:
    qubits: int = 3
    virtual_nodes: int = 2
    coupling: float = 1.0
    evolution_time: float = 1.0
    encoding: str = "amplitude"
    observables: str = "Z"
    correlations: bool = False


@dataclass(frozen=True)
class ESNConfig:
    features: int = 512
    spectral_radius: float = 0.95
    leak: float = 0.8
    input_scale: float = 0.5
    connectivity: float = 0.2


@dataclass(frozen=True)
class IntervalConfig:
    window: int | None = 300
    temperature: float = 0.1
    similarity: str = "cosine"
    decay: str = "rank"
    quantiles: str = "sample"
    asymmetric: bool = True
    beta_points: int = 100
    decay_rate: float = 0.99
    rbf_bandwidth: float = 1.0
    spci_min_leaf: int = 5


LEVELS = (0.80, 0.85, 0.90, 0.95)
