"""Recompute every pilot NRMSE using NumPy and the saved bitstrings. No IBM access."""

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATASETS = ("m4-daily", "m5-daily", "wikipedia-daily", "aus-weather")


def hardware(seed):
    with np.load(ROOT / f"output-{seed}.npz") as file:
        # axes after unpacking: node, time, shot, series, Z observable.
        bits = np.unpackbits(file["packed"], axis=1, count=380)
        assert bits.shape == (2, 380, 512, 4, 3)
        result = np.concatenate([1 - 2 * item.mean(axis=1) for item in bits], axis=2)
        np.testing.assert_array_equal(result, file["keys"])
    return result


def main():
    with (ROOT / "metrics.csv").open() as source:
        rows = list(csv.DictReader(source))
    with np.load(ROOT / "residuals.npz") as archive:
        data = dict(archive)
    checked = 0
    for seed in (11, 22, 33):
        with np.load(ROOT / f"controls-{seed}.npz") as archive:
            controls = dict(archive)
        controls["kingston_512"] = hardware(seed)
        for row in rows:
            if int(row["seed"]) != seed:
                continue
            series = DATASETS.index(row["dataset"])
            features = controls[row["condition"]][:, series]
            horizon = int(row["horizon_days"])
            prefix = f"{seed}_{series}_{horizon}"
            residuals, scale = data[prefix], data[prefix + "_sd"].item()
            # At each forecast origin, the previous 200 verified errors are available.
            # The key of a past residual belongs to its own forecast origin.
            origin = np.arange(614, 768) - horizon
            history = origin[:, None] + np.arange(-199, 1)
            a = features[origin - 387].astype(float)
            b = features[history - horizon - 387].astype(float)
            sim = np.exp(-0.5 * ((a[:, None] - b) ** 2).sum(axis=-1))
            order = np.argsort(sim, axis=1, kind="stable")[:, ::-1][:, : int(row["k"])]
            vals = np.take_along_axis(sim, order, axis=1)
            weights = np.exp((vals - vals[:, :1]) / float(row["temperature"]))
            y = np.take_along_axis(residuals[history], order, axis=1)
            delta = (weights * y).sum(axis=1) / weights.sum(axis=1)
            fixed = residuals[614:] - float(row["gamma"]) * delta
            baseline = np.sqrt(np.mean(residuals[614:] ** 2)) / scale
            corrected = np.sqrt(np.mean(fixed**2)) / scale
            np.testing.assert_allclose(
                [baseline, corrected],
                [float(row["baseline"]), float(row["nrmse"])],
                rtol=0,
                atol=1e-10,
            )
            checked += 1
    assert checked == 144
    print("All 144 NRMSE rows, including 36 real-device comparisons, verified.")


if __name__ == "__main__":
    main()
