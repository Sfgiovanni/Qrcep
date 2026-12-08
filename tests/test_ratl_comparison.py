import numpy as np

from ratl_comparison import CANDIDATES, correction_matrix


def test_retrieval_attaches_residual_to_forecast_origin():
    residuals = np.arange(15, dtype=float) * 10
    features = np.tile([-1.0, 0.0], (len(residuals), 1))
    features[3] = features[9] = [1.0, 0.0]
    targets = np.array([12])
    index = CANDIDATES.index(("quantum", 8, "cosine", 0.05))
    actual = correction_matrix(targets, residuals, features, horizon=3, first_label=4)
    # The state at origin 3 carries the residual that settled at index 6.
    np.testing.assert_allclose(actual[0, index], 60, atol=1e-12)
    assert actual[0, 0] == 65.0

    changed = residuals.copy()
    changed[10:] = 10000
    changed_keys = features.copy()
    changed_keys[10:] = [0.0, 1.0]
    np.testing.assert_array_equal(
        actual,
        correction_matrix(targets, changed, changed_keys, horizon=3, first_label=4),
    )


def test_fixed_memory_excludes_newly_settled_errors():
    residuals = np.arange(15, dtype=float) * 10
    keys = np.ones((len(residuals), 1))
    targets = np.array([12])
    direct = correction_matrix(targets, residuals, keys, 3, 4, frozen_before=7)
    np.testing.assert_allclose(direct, 50.0)


def test_retrieval_caps_online_memory_to_latest_observed_labels():
    residuals = np.arange(20, dtype=float) * 10
    keys = np.ones((len(residuals), 1))
    result = correction_matrix(np.array([15]), residuals, keys, 3, 4, memory_size=3)
    np.testing.assert_allclose(result, 110.0)
