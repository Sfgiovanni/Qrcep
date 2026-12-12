"""Exact spin reservoir with a local replacement channel."""

from itertools import combinations

import numpy as np

from config import QuantumConfig

PAULI = {
    "I": np.eye(2),
    "X": np.array([[0, 1], [1, 0]]),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1, -1]),
}


def pauli_string(qubits, sites):
    operator = np.ones((1, 1))
    for site in range(qubits):
        operator = np.kron(operator, PAULI[sites.get(site, "I")])
    return operator


def reset_input(rho, injection):
    """Replace the leftmost qubit and preserve the reduced memory state."""
    dimension = rho.shape[-1] // 2
    memory = np.trace(rho.reshape(2, dimension, 2, dimension), axis1=0, axis2=2)
    return np.kron(injection, memory)


class QuantumReservoir:
    def __init__(self, config: QuantumConfig, seed: int, device: str = "cpu"):
        self.config = config
        self.device = device
        n, v = config.qubits, config.virtual_nodes
        if n < 2 or v < 1 or config.evolution_time < 0 or config.coupling < 0:
            raise ValueError("Invalid quantum reservoir configuration.")
        if config.encoding not in {"amplitude", "rotation", "mixed", "phase"}:
            raise ValueError("Unknown input encoding.")
        if (not config.observables or set(config.observables) - {"X", "Y", "Z"}
                or len(set(config.observables)) != len(config.observables)):
            raise ValueError("Observables must be distinct axes from X, Y, Z.")
        self.dimension = 2 ** n
        pairs = list(combinations(range(n), 2))
        rng = np.random.default_rng(seed)
        self.couplings = rng.uniform(-1, 1, len(pairs)) * config.coupling
        self.fields = rng.uniform(0.5, 1.5, n)
        self.hamiltonian = sum(
            strength * pauli_string(n, {i: "X", j: "X"})
            for (i, j), strength in zip(pairs, self.couplings)
        ) + sum(self.fields[i] * pauli_string(n, {i: "Z"}) for i in range(n))
        energies, vectors = np.linalg.eigh(self.hamiltonian)
        phases = np.exp(-1j * energies * config.evolution_time / v)
        self.unitary = (vectors * phases) @ vectors.conj().T
        self.adjoint = self.unitary.conj().T.copy()

        operators = [pauli_string(n, {i: axis})
                     for axis in config.observables for i in range(n)]
        if config.correlations:
            operators += [pauli_string(n, {i: axis, j: axis})
                          for axis in config.observables for i, j in pairs]
        # Pauli strings have one nonzero per row. Read those entries directly.
        operators = np.asarray(operators)
        self.columns = np.argmax(np.abs(operators), axis=-1)
        self.rows = np.arange(self.dimension)
        self.coefficients = np.take_along_axis(operators, self.columns[..., None], axis=-1)[..., 0]
        self.feature_count = len(operators) * v

    def encode(self, value):
        bounded = np.tanh(value)
        probability = (1 + bounded) / 2
        match self.config.encoding:
            case "amplitude":
                vector = np.sqrt([probability, 1 - probability])
            case "rotation":
                angle = np.pi * (1 - bounded) / 4
                vector = np.array([np.cos(angle), np.sin(angle)])
            case "mixed":
                return np.diag([probability, 1 - probability])
            case "phase":
                vector = np.array([1, np.exp(1j * np.pi * bounded / 2)]) / np.sqrt(2)
        return np.outer(vector, vector.conj())

    def transform(self, inputs, *, store_density=False, initial_state=None):
        d = self.dimension
        rho = np.zeros((d, d), dtype=complex)
        rho[0, 0] = 1
        if initial_state is not None:
            rho = np.array(initial_state, dtype=complex, copy=True)
            if (rho.shape != (d, d) or not np.allclose(rho, rho.conj().T)
                    or not np.isclose(np.trace(rho), 1)
                    or np.linalg.eigvalsh(rho).min() < -1e-10):
                raise ValueError("Expected a positive, unit-trace density matrix.")
        injections = np.asarray([self.encode(x) for x in inputs])
        if self.device != "cpu":
            return self._transform_torch(injections, rho, store_density)
        count = len(self.columns)
        features = np.empty((len(inputs), self.feature_count))
        densities = np.empty((len(inputs), d, d), dtype=complex) if store_density else None
        for i, injection in enumerate(injections):
            rho = reset_input(rho, injection)
            for j in range(self.config.virtual_nodes):
                rho = self.unitary @ rho @ self.adjoint
                features[i, j * count:(j + 1) * count] = (
                    self.coefficients * rho[self.columns, self.rows]
                ).sum(axis=1).real
            if densities is not None:
                densities[i] = rho
        return features, densities

    def transform_dephased(self, inputs, *, store_populations=False):
        """Evolve populations with the same propagator and complete dephasing."""
        d = self.dimension
        transition = np.abs(self.unitary) ** 2
        population = np.zeros(d)
        population[0] = 1
        diagonal_readouts = np.where(
            self.columns == self.rows, self.coefficients.real, 0
        )
        features = np.empty((len(inputs), self.feature_count))
        trajectory = np.empty((len(inputs), d)) if store_populations else None
        count = len(self.columns)
        for i, value in enumerate(inputs):
            memory = population[:d // 2] + population[d // 2:]
            injection = np.diag(self.encode(value)).real
            population = (injection[:, None] * memory).ravel()
            for j in range(self.config.virtual_nodes):
                population = transition @ population
                features[i, j * count:(j + 1) * count] = diagonal_readouts @ population
            if trajectory is not None:
                trajectory[i] = population
        return (features, trajectory) if store_populations else features

    def _transform_torch(self, injections, rho, store_density):
        import torch

        if not self.device.startswith("cuda") or not torch.cuda.is_available():
            raise RuntimeError("Requested simulation device requires available CUDA.")
        device, d = self.device, self.dimension
        unitary = torch.as_tensor(self.unitary, device=device)
        adjoint = unitary.mH
        coefficients = torch.as_tensor(self.coefficients, device=device)
        rows = torch.as_tensor(self.rows, device=device)
        columns = torch.as_tensor(self.columns, device=device)
        rho = torch.as_tensor(rho, device=device)
        sources = torch.as_tensor(injections, dtype=rho.dtype, device=device)
        features = torch.empty((len(sources), self.feature_count), dtype=rho.real.dtype, device=device)
        densities = torch.empty((len(sources), d, d), dtype=rho.dtype,
                                device=device) if store_density else None
        count = len(columns)
        for i, source in enumerate(sources):
            memory = rho[:d // 2, :d // 2] + rho[d // 2:, d // 2:]
            rho = torch.kron(source, memory)
            for j in range(self.config.virtual_nodes):
                rho = unitary @ rho @ adjoint
                features[i, j * count:(j + 1) * count] = (
                    coefficients * rho[columns, rows]
                ).sum(dim=1).real
            if densities is not None:
                densities[i] = rho
        return features.cpu().numpy(), None if densities is None else densities.cpu().numpy()


def input_memory_negativity(densities):
    """Negativity across input qubit versus memory. Zero can also occur for PPT entanglement."""
    d = densities.shape[-1] // 2
    partial_transpose = densities.reshape(-1, 2, d, 2, d).swapaxes(1, 3)
    eigenvalues = np.linalg.eigvalsh(partial_transpose.reshape(densities.shape))
    return -np.minimum(eigenvalues, 0).sum(axis=-1)
