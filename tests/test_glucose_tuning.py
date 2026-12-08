import numpy as np
import pandas as pd

from glucose_tuning import choose_setting, make_cases


def test_selection_prefers_coverage_then_width():
    rows = pd.DataFrame([
        {"candidate_id": 0, "calibration_level": 0.90, "coverage": 0.89,
         "mean_width": 10, "winkler_at_90": 20},
        {"candidate_id": 1, "calibration_level": 0.94, "coverage": 0.90,
         "mean_width": 14, "winkler_at_90": 21},
        {"candidate_id": 2, "calibration_level": 0.96, "coverage": 0.93,
         "mean_width": 17, "winkler_at_90": 22},
    ])
    assert choose_setting(rows)["candidate_id"] == 1
    assert choose_setting(rows.iloc[[0, 2]].assign(coverage=[0.85, 0.88]))["candidate_id"] == 2


def test_validation_cutoff_and_training_label_gap():
    trace = 110 + 15 * np.sin(np.arange(500) / 11)
    changed = trace.copy()
    changed[400:] += 300
    original, = make_cases({"trace": trace}, 12, [11], 0, validation=True)
    perturbed, = make_cases({"trace": changed}, 12, [11], 0, validation=True)
    _, available, targets, calibration_start, _, point, _, _ = original
    assert len(available) == 400
    assert (targets[0], targets[-1]) == (325, 399)
    assert calibration_start - 12 == 199
    np.testing.assert_array_equal(point, perturbed[5])
