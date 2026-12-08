import numpy as np
import pandas as pd

from glucose_comparison import GLUCOSE, TIMESTAMP, load_cgm


def test_cgm_bins_use_only_available_measurements(tmp_path):
    path = tmp_path / "dexcom.csv"
    pd.DataFrame({
        TIMESTAMP: ["2020-01-01 00:02:00", "2020-01-01 00:03:00", "2020-01-01 00:11:00"],
        "Event Type": ["EGV", "Insulin", "EGV"],
        GLUCOSE: [100, 900, 120],
    }).to_csv(path, index=False)
    trace = load_cgm(path)
    assert trace.index.minute.tolist() == [5, 10, 15]
    np.testing.assert_equal(trace.to_numpy(), [100, np.nan, 120])


def test_temperature_selection_does_not_use_calibration_or_test_observations():
    from config import IntervalConfig
    from glucose_comparison import forecast_cases, select_temperature

    x = np.arange(500)
    values = pd.Series(120 + 15 * np.sin(x / 7) + 4 * np.cos(x / 31))
    changed = values.copy()
    changed.iloc[250:] += 200
    config = IntervalConfig(window=30)
    original, scores = select_temperature(list(forecast_cases(values, "trace", [11])), config)
    perturbed, changed_scores = select_temperature(
        list(forecast_cases(changed, "trace", [11])), config
    )
    assert original == perturbed
    pd.testing.assert_frame_equal(
        scores.drop(columns="interval_seconds"), changed_scores.drop(columns="interval_seconds")
    )
