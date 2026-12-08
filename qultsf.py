"""Exact state-vector QuLTSF forecaster (arXiv:2412.13769)."""

import torch
from torch import nn


class QuLTSF(nn.Module):
    """Amplitude encoding, strongly entangling layers and a linear readout."""

    def __init__(self, horizons, lookback=12, *, qubits=10, layers=3):
        super().__init__()
        if qubits < 2 or layers < 1:
            raise ValueError("QuLTSF requires at least two qubits and one circuit layer.")
        self.qubits = qubits
        self.layers = layers
        self.encoder = nn.Linear(lookback, 2 ** qubits)
        self.rotations = nn.Parameter(torch.empty(layers, qubits, 3).uniform_(0, 2 * torch.pi))
        self.head = nn.Linear(qubits, horizons)

        basis = torch.arange(2 ** qubits)
        masks = 1 << torch.arange(qubits - 1, -1, -1)
        self.register_buffer("z_sign", 1 - 2 * ((basis[:, None] & masks) != 0).float())
        self.register_buffer("zero_state", (basis == 0).float())
        permutations = []
        for layer in range(layers):
            # Match the default wire ranges of PennyLane StronglyEntanglingLayers.
            distance = layer % (qubits - 1) + 1
            permutation = basis.clone()
            for control in range(qubits):
                target = (control + distance) % qubits
                permutation ^= ((permutation & masks[control]) != 0).long() * masks[target]
            permutations.append(permutation.argsort())
        self.register_buffer("entanglers", torch.stack(permutations))

    def _evolve(self, amplitudes):
        phi, theta, omega = (self.rotations / 2).unbind(dim=-1)
        diagonal = theta.cos() * torch.exp(-1j * (phi + omega))
        off_diagonal = theta.sin() * torch.exp(1j * (phi - omega))
        gates = torch.stack((diagonal, -off_diagonal, off_diagonal.conj(), diagonal.conj()), dim=-1)
        gates = gates.reshape(self.layers, self.qubits, 2, 2)

        batch = len(amplitudes)
        state = amplitudes.to(gates.dtype)
        for rotations, entangler in zip(gates, self.entanglers):
            for wire, gate in enumerate(rotations):
                pairs = state.reshape(batch, 2 ** wire, 2, -1).transpose(-1, -2)
                state = (pairs @ gate.T).transpose(-1, -2).reshape(batch, -1)
            state = state.index_select(-1, entangler)
        return state

    def forward(self, windows):
        amplitudes = self.encoder(windows)
        norm = torch.linalg.vector_norm(amplitudes, dim=-1, keepdim=True)
        zero = norm == 0
        # The circuit is linear in the amplitudes. Evolve the shared columns
        # of the input projection once, then combine them for each window.
        basis = torch.cat((self.encoder.weight.T, self.encoder.bias[None], self.zero_state[None]))
        evolved = self._evolve(basis)
        coefficients = torch.cat((windows, torch.ones_like(windows[:, :1])), dim=-1)
        coefficients = coefficients / norm.masked_fill(zero, 1)
        state = coefficients.to(evolved.dtype) @ evolved[:-1]
        state = torch.where(zero, evolved[-1], state)
        probabilities = state.real.square() + state.imag.square()
        key = probabilities @ self.z_sign
        return self.head(key), key
