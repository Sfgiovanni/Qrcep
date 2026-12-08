"""Differentiable state-vector QLSTM and its classical LSTM control."""

import numpy as np
import torch
from torch import nn

QUBITS = 3


def _forecast_head(horizons):
    head = nn.Linear(QUBITS, horizons)
    nn.init.zeros_(head.bias)
    nn.init.uniform_(head.weight, -0.1, 0.1)
    return head


class ClassicalLSTM(nn.Module):
    """LSTM with the matched forecast head and final hidden state as the key."""

    def __init__(self, horizons):
        super().__init__()
        self.recurrent = nn.LSTM(input_size=1, hidden_size=QUBITS, batch_first=True)
        self.head = _forecast_head(horizons)

    def forward(self, windows):
        _, (hidden, _) = self.recurrent(windows.unsqueeze(-1))
        key = hidden[-1]
        forecast = windows[:, -1, None] + self.head(key)
        return forecast, key


class QuantumGates(nn.Module):
    """Four independent RY–CNOT–RY circuits with exact Pauli-Z readout."""

    def __init__(self, context_size):
        super().__init__()
        self.encoder = nn.Linear(context_size, 4 * QUBITS)
        self.rotations = nn.Parameter(torch.empty(4, QUBITS).uniform_(-0.3, 0.3))
        basis = torch.arange(2 ** QUBITS)
        masks = 1 << torch.arange(QUBITS)
        bits = (basis[:, None] & masks) != 0
        permutation = basis.clone()
        for control in range(QUBITS):
            destination = (control + 1) % QUBITS
            permutation ^= ((permutation >> control) & 1) << destination
        self.register_buffer("bits", bits)
        self.register_buffer("z_sign", 1 - 2 * bits.float())
        self.register_buffer("partners", basis[None, :] ^ masks[:, None])
        self.register_buffer("permutation", permutation.argsort())

    def encoded_angles(self, context):
        return (torch.pi / 2) * self.encoder(context).reshape(-1, 4, QUBITS).tanh()

    def state_vector(self, context, cos_angles, sin_angles):
        angles = self.encoded_angles(context)
        amplitudes = torch.where(
            self.bits, angles.sin().unsqueeze(-2), angles.cos().unsqueeze(-2)
        ).prod(dim=-1)
        amplitudes = amplitudes[..., self.permutation]
        for q in range(QUBITS):
            amplitudes = (amplitudes * cos_angles[:, q, None]
                          - amplitudes[..., self.partners[q]] * sin_angles[:, q, None]
                          * self.z_sign[:, q])
        return amplitudes

    def forward(self, context, cos_angles, sin_angles, *, return_state=False):
        state = self.state_vector(context, cos_angles, sin_angles)
        expectations = state.square() @ self.z_sign
        return (expectations, state) if return_state else expectations


class QLSTM(nn.Module):
    """An LSTM cell driven by quantum expectations and a linear forecast head."""

    def __init__(self, horizons):
        super().__init__()
        self.quantum = QuantumGates(QUBITS + 1)
        self.gate_scale = nn.Parameter(torch.ones(4, QUBITS))
        self.gate_bias = nn.Parameter(torch.zeros(4, QUBITS))
        self.head = _forecast_head(horizons)

    def forward(self, windows, *, return_state=False):
        hidden = windows.new_zeros((len(windows), QUBITS))
        cell = torch.zeros_like(hidden)
        cos = (self.quantum.rotations / 2).cos()
        sin = (self.quantum.rotations / 2).sin()
        for value in windows.unbind(dim=1):
            context = torch.cat((hidden, value[:, None]), dim=1)
            if return_state:
                keys, state = self.quantum(context, cos, sin, return_state=True)
            else:
                keys = self.quantum(context, cos, sin)
            f, i, g, o = (keys * self.gate_scale + self.gate_bias).unbind(dim=1)
            cell = f.sigmoid() * cell + i.sigmoid() * g.tanh()
            hidden = o.sigmoid() * cell.tanh()
        forecast = windows[:, -1, None] + self.head(hidden)
        keys = keys.flatten(start_dim=1)
        return (forecast, keys, state) if return_state else (forecast, keys)


def make_windows(trace, lookback):
    return np.lib.stride_tricks.sliding_window_view(trace, lookback)


def train_qlstm(train_x, train_y, seed, epochs, batch_size, *, model_type=QLSTM):
    torch.manual_seed(seed)
    model = model_type(train_y.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    x = torch.as_tensor(train_x, dtype=torch.float32)
    y = torch.as_tensor(train_y, dtype=torch.float32)
    history = []
    for _ in range(epochs):
        running = 0.0
        for batch in torch.randperm(len(x)).split(batch_size):
            opt_forecast, _ = model(x[batch])
            loss = nn.functional.mse_loss(opt_forecast, y[batch])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += loss.item() * len(batch)
        history.append(running / len(x))
    return model.eval(), history


@torch.inference_mode()
def predict_qlstm(model, series, lookback, batch_size=2048):
    windows = np.ascontiguousarray(make_windows(series, lookback), dtype=np.float32)
    predictions, keys = zip(*(model(batch) for batch in torch.from_numpy(windows).split(batch_size)))
    return torch.cat(predictions).numpy(), torch.cat(keys).numpy()
