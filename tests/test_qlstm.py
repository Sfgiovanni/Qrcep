import numpy as np
import pytest

torch = pytest.importorskip("torch")

from qlstm import QLSTM, ClassicalLSTM, QuantumGates
from qlstm_experiments import forecast_provider_for


def test_quantum_gate_expectations_match_dense_evolution():
    gates = QuantumGates(4).double()
    context = torch.tensor([[0.3, -0.4, 0.2, 0.8]], dtype=torch.float64)
    initial_angles = (torch.pi * gates.encoder(context).reshape(4, 3).tanh()).detach().numpy()
    trainable = gates.rotations.detach().numpy()

    def local_rotations(angles):
        matrix = np.ones((1, 1))
        for angle in angles[::-1]:
            c, s = np.cos(angle / 2), np.sin(angle / 2)
            matrix = np.kron(matrix, [[c, -s], [s, c]])
        return matrix

    expected = []
    for angles, theta in zip(initial_angles, trainable):
        psi = local_rotations(angles)[:, 0]
        for control in range(3):
            result = np.zeros_like(psi)
            for index, amplitude in enumerate(psi):
                destination = index ^ (((index >> control) & 1) << ((control + 1) % 3))
                result[destination] = amplitude
            psi = result
        psi = local_rotations(theta) @ psi
        expected.append([
            sum((-1) ** ((index >> q) & 1) * amplitude ** 2 for index, amplitude in enumerate(psi))
            for q in range(3)
        ])
    output = gates(context, (gates.rotations / 2).cos(), (gates.rotations / 2).sin())
    np.testing.assert_allclose(output.detach().numpy()[0], expected, atol=1e-12)


def test_qlstm_circuit_parameters_receive_forecast_gradients():
    torch.manual_seed(10)
    model = QLSTM(2)
    prediction, key = model(torch.randn(7, 12))
    assert prediction.shape == (7, 2)
    assert key.shape == (7, 12)
    prediction.square().mean().backward()
    gradient = model.quantum.rotations.grad
    assert torch.isfinite(gradient).all()
    assert torch.count_nonzero(gradient) > 0


def test_classical_lstm_key_is_the_hidden_state_used_for_the_forecast():
    model = ClassicalLSTM(3)
    windows = torch.randn(7, 12)
    forecast, key = model(windows)
    _, (hidden, _) = model.recurrent(windows.unsqueeze(-1))
    assert key.shape == (7, 3)
    torch.testing.assert_close(key, hidden[-1])
    torch.testing.assert_close(forecast, windows[:, -1, None] + model.head(key))


@pytest.mark.parametrize("model_type", [ClassicalLSTM, QLSTM])
def test_recurrent_forecast_and_key_do_not_see_past_the_origin(model_type):
    torch.manual_seed(17)
    model = model_type(2).eval()
    trace = np.sin(np.arange(220, dtype=float) / 3)
    origin, horizon = 180, 8
    modified = trace.copy()
    modified[origin + 1:] += 100
    forecasts = []
    for values in (trace, modified):
        predict = forecast_provider_for({17: model}, {}, {"subject": values}, (1, horizon))
        _, point, _, keys, *_ = predict("subject", values, horizon, 17, False)
        forecasts.append((point[origin + horizon], keys[origin]))
    np.testing.assert_allclose(forecasts[0][0], forecasts[1][0], atol=1e-12)
    np.testing.assert_allclose(forecasts[0][1], forecasts[1][1], atol=1e-12)
