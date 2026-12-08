from dataclasses import replace

import numpy as np
import pytest

from classical_reservoir import EchoStateNetwork, residual_windows
from config import ESNConfig, IntervalConfig, QuantumConfig
from conformal_prediction import (
    calibration_indices,
    evaluate_intervals,
    weighted_quantiles,
)
from datasets import chronological_splits, generate_series
from forecasting import point_forecasts
from metrics import interval_metrics
from quantum_reservoir import QuantumReservoir, input_memory_negativity, reset_input
from similarity import similarity_scores, softmax_weights


def test_input_reset_preserves_mixed_memory_and_removes_entanglement():
    bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
    density = np.outer(bell, bell)
    input_density = np.diag([1, 0])
    restored = reset_input(density, input_density)
    np.testing.assert_allclose(restored, np.diag([0.5, 0.5, 0, 0]))
    np.testing.assert_allclose(input_memory_negativity(np.stack([density, restored])), [0.5, 0.0])


@pytest.mark.parametrize("n", range(2, 7))
def test_exact_quantum_state_properties(n):
    args = QuantumConfig(qubits=n, observables="XYZ", correlations=True)
    qrc = QuantumReservoir(args, seed=10)
    inputs = np.linspace(-2, 2, 12)
    x, rho = qrc.transform(inputs, store_density=True)
    assert x.shape == (len(inputs), 2 * 3 * (n + n * (n - 1) // 2))
    np.testing.assert_allclose(qrc.unitary @ qrc.adjoint, np.eye(2 ** n), atol=1e-12)
    np.testing.assert_allclose(rho, rho.conj().swapaxes(-1, -2), atol=1e-12)
    np.testing.assert_allclose(np.trace(rho, axis1=-2, axis2=-1), 1, atol=1e-12)
    assert np.linalg.eigvalsh(rho).min() > -1e-12
    assert np.max(np.abs(x)) <= 1 + 1e-12
    np.testing.assert_allclose(qrc.transform(inputs[:5])[0], x[:5], atol=1e-12)


def test_quantum_features_match_dense_paulis_and_depend_on_past():
    from quantum_reservoir import pauli_string

    settings = QuantumConfig(qubits=3, virtual_nodes=1, observables="XYZ")
    qrc = QuantumReservoir(settings, seed=42)
    inputs = np.r_[np.zeros(10), 0.4]
    features, densities = qrc.transform(inputs, store_density=True)
    expected = [np.trace(densities[-1] @ pauli_string(3, {i: axis})).real
                for axis in settings.observables for i in range(3)]
    np.testing.assert_allclose(features[-1], expected, atol=1e-12)
    shifted = inputs.copy()
    shifted[-2] += 0.7
    assert np.linalg.norm(qrc.transform(shifted)[0][-1] - features[-1]) > 1e-4
    decoupled = QuantumReservoir(replace(settings, coupling=0), seed=42)
    a, rho = decoupled.transform(inputs, store_density=True)
    b, _ = decoupled.transform(shifted)
    np.testing.assert_allclose(a[-1], b[-1], atol=1e-12)
    assert input_memory_negativity(rho).max() < 1e-10


def test_similarities_and_softmax():
    first = np.diag([0.75, 0.25])
    history = np.array([first, np.diag([0.25, 0.75]), np.diag([1.0, 0.0])])
    np.testing.assert_allclose(similarity_scores(first, history, "hs"), [0.625, 0.375, 0.75])
    np.testing.assert_allclose(similarity_scores(first, history, "fidelity"), [1, 0.75, 0.75])
    orthogonal = np.diag([0., 1.])
    np.testing.assert_allclose(similarity_scores(history[-1], orthogonal[None], "fidelity"), [0])
    x, previous = np.array([2., 0.]), np.array([[3., 0.], [0., 0.]])
    np.testing.assert_allclose(similarity_scores(x, previous, "dot"), [6, 0])
    np.testing.assert_allclose(similarity_scores(x, previous, "cosine"), [1, 0])
    np.testing.assert_allclose(similarity_scores(x, previous, "rbf"), np.exp([-0.5, -2]))
    prior = np.array([1, 2, 0])
    p = softmax_weights([2000, 2001, 100000], 0.2, prior)
    np.testing.assert_allclose(p, softmax_weights([0, 1, 100], 0.2, prior))
    assert p.sum() == pytest.approx(1)
    assert p[2] == 0
    np.testing.assert_allclose(softmax_weights([-1e308, 1e308], 1e-308), [0, 1])


def test_weighted_quantile_inverts_empirical_cdf_with_ties_and_zero_masses():
    result = weighted_quantiles([3, 2, 5, 1, 2, 7], [1, 2, 0, 1, 1, 0],
                                [0, 0.2, 0.21, 0.8, 0.81, 1])
    np.testing.assert_array_equal(result, [1, 1, 2, 2, 3, 3])
    with pytest.raises(ValueError):
        weighted_quantiles([1, 2], [0, 0], [0.9])


def test_delayed_label_availability_and_future_perturbation():
    rng = np.random.default_rng(123)
    y = rng.normal(size=150)
    point = np.zeros_like(y)
    target, horizon = 90, 5
    y[83] = np.nan
    q = residual_windows(y, 4)
    labels = calibration_indices(30 + np.flatnonzero(np.isfinite(y[30:])), target - horizon, window=4)
    np.testing.assert_array_equal(labels, [81, 82, 84, 85])
    config = IntervalConfig(window=30, decay="none")
    changed = y.copy()
    changed[target - horizon + 1:] += 1000
    for method in ("SCP", "NexCP", "SPCI", "QResCP observables"):
        old = evaluate_intervals(y, point, np.array([target]), horizon, 30, (0.9,),
                                 method, config, 9, q)[0]
        updated = evaluate_intervals(changed, point, np.array([target]), horizon, 30,
                                     (0.9,), method, config, 9, residual_windows(changed, 4))[0]
        np.testing.assert_array_equal(old, updated)


def test_point_forecast_residual_prefix_and_reproducibility():
    y = generate_series("paper-ar", 500, 123)["value"].to_numpy(copy=True)
    end, val, cal = chronological_splits(len(y))
    assert (end, val, cal) == (200, 250, 400)
    original = point_forecasts(y, end, 3, 0, "ridge")
    y[420:] *= 71
    changed = point_forecasts(y, end, 3, 0, "ridge")
    np.testing.assert_array_equal(original[0][:423], changed[0][:423])
    np.testing.assert_array_equal(original[2][:420], changed[2][:420])
    esn = ESNConfig(features=6)
    np.testing.assert_allclose(EchoStateNetwork(esn, 12).transform(original[2])[:420],
                               EchoStateNetwork(esn, 12).transform(changed[2])[:420])


def test_finite_sample_split_and_winkler():
    y = np.arange(100.0)
    bounds, ess, _, _ = evaluate_intervals(y, np.zeros_like(y), np.array([12, 13]), 1, 10,
                                           (0.95,), "SCP", IntervalConfig(), 0)
    assert np.isinf(bounds).all()
    np.testing.assert_array_equal(ess, [2, 2])
    metrics, _ = interval_metrics(np.array([0., 2.]), np.array([0., 0.]),
                                  np.array([[-1., 1.], [-1., 1.]]), 0.8, np.ones(2))
    assert metrics["coverage"] == 0.5
    assert metrics["winkler"] == pytest.approx(7.0)


def test_dephased_control_matches_population_projection():
    config = QuantumConfig(qubits=3, virtual_nodes=2, observables="XZ")
    reservoir = QuantumReservoir(config, seed=19)
    inputs = [-0.7, 0.2, 0.1, -0.4]
    features = reservoir.transform_dephased(inputs)
    rho = np.zeros((8, 8), dtype=complex)
    rho[0, 0] = 1
    expected = []
    for value in inputs:
        rho = reset_input(rho, np.diag(np.diag(reservoir.encode(value))))
        readout = []
        for _ in range(config.virtual_nodes):
            rho = reservoir.unitary @ rho @ reservoir.adjoint
            rho = np.diag(np.diag(rho))
            readout.extend(
                (reservoir.coefficients * rho[reservoir.columns, reservoir.rows]).sum(axis=1).real
            )
        expected.append(readout)
        assert np.trace(rho) == pytest.approx(1)
        assert input_memory_negativity(rho[None])[0] < 1e-12
    np.testing.assert_allclose(features, expected, atol=1e-12)


def test_real_csv_preserves_missing_outcomes_and_validates_order(tmp_path):
    import pandas as pd

    from datasets import load_series

    source = tmp_path / "site.csv"
    y = np.sin(np.arange(220) / 30)
    y[183] = np.nan
    table = pd.DataFrame({"time": pd.date_range("2020-01-01", periods=len(y), freq="h"), "PM10": y})
    table.to_csv(source, index=False)
    data = load_series("beijing", 10_000, 0, source, "PM10", "time")
    points, residuals, normalized, _ = point_forecasts(data["value"], 88, 3, 0, "ridge")
    assert np.isfinite(points[186])
    assert np.isnan(residuals[183])
    assert normalized[183] == 0
    assert 183 not in calibration_indices(np.flatnonzero(np.isfinite(residuals)), 185)
    table.iloc[::-1].to_csv(source, index=False)
    with pytest.raises(ValueError, match="strictly increasing"):
        load_series("beijing", 10_000, 0, source, "PM10", "time")


def test_qrc_forecaster_has_causal_multi_step_inputs():
    y = generate_series("paper-ar", 240, 17)["value"].to_numpy(copy=True)
    point, _, inputs, _ = point_forecasts(y, 96, 3, 7, "qrc")
    y[140:] += 100
    changed, _, changed_inputs, _ = point_forecasts(y, 96, 3, 7, "qrc")
    np.testing.assert_array_equal(point[:143], changed[:143])
    np.testing.assert_array_equal(inputs[:140], changed_inputs[:140])
    assert np.isfinite(point[14:]).all()


def test_rolling_scp_admits_matured_labels_only():
    residuals = np.zeros(20)
    residuals[10] = 9
    targets = np.array([10, 11, 12])
    bounds, _, used, _ = evaluate_intervals(
        residuals, np.zeros(20), targets, 2, 2, (0.8,), "Rolling SCP",
        IntervalConfig(window=4), 0,
    )
    np.testing.assert_array_equal(used, [4, 4, 4])
    np.testing.assert_array_equal(bounds[:, 0], [[0, 0], [0, 0], [-9, 9]])


def test_qrescp_similarity_matches_the_historical_origin_to_its_delayed_label():
    horizon = 3
    residuals = np.arange(12, dtype=float) * 10
    point = np.zeros_like(residuals)
    states = np.tile([-1.0, 0.0], (len(point), 1))
    states[3] = states[8] = [1.0, 0.0]
    config = IntervalConfig(
        quantiles="direct", asymmetric=False, decay="none", temperature=0.01,
    )
    bounds, ess, count, _ = evaluate_intervals(
        residuals, point, np.array([11]), horizon, 4, (0.9,), "QResCP",
        config, 11, states,
    )
    # At origin 8 the closest historical state is 3, whose label arrived at 6.
    np.testing.assert_array_equal(bounds[0, 0], [60.0, 60.0])
    np.testing.assert_array_equal(count, [5])
    np.testing.assert_allclose(ess, [1.0])
