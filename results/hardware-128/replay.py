"""Independent NRMSE replay from saved IBM bitstrings, controls and frozen errors. NumPy only."""

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def main():
    with (ROOT / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    with np.load(ROOT / "replay_inputs.npz") as z:
        inputs = dict(z)
    done = set()
    for seed in (11, 22, 33):
        with np.load(ROOT / f"controls-{seed}.npz") as z:
            controls = dict(z)
        with np.load(ROOT / f"output-{seed}.npz") as z:
            bits = np.unpackbits(z["packed"], axis=-1, bitorder="little")
            assert bits.shape == (1189, 128, 32)
        with np.load(ROOT / f"daily-{seed}.npz") as z:
            old = np.unpackbits(z["packed"], axis=2)
            assert old.shape == (2, 380, 128, 4, 3)
            assert len(set(z["indices"])) == 128
        raw = {}
        offset = 0
        for i, width in enumerate([8, 6, 6, 6, 6]):
            n = len(controls[f"origins_{i}"])
            raw[i] = 1.0 - 2 * bits[:n, :, offset : offset + width].mean(axis=1)
            offset += width
        for i in range(4):
            raw[i + 5] = np.hstack(
                [1.0 - 2 * node[:, :, i, :].mean(axis=1) for node in old]
            )
        for row in rows:
            if int(row["seed"]) != seed:
                continue
            i, h, k = int(row["block"]), int(row["step"]), int(row["k"])
            cond = row["condition"]
            tag = f"{seed}_{i}_{h}"
            assert (tag, cond) not in done
            done.add((tag, cond))
            z = (
                raw[i]
                if cond == "kingston_128"
                else controls[f"{cond}_{i}"].astype(float)
            )
            queries, history = inputs[tag + "_q"], inputs[tag + "_prev"]
            base = inputs[tag + "_target"]
            errors = inputs[tag + "_errors"]
            weights = np.exp(
                -0.5 * np.sum((z[queries, None, :] - z[history]) ** 2, axis=2)
            )
            weights[history < 0] = -np.inf
            order = np.argsort(weights, axis=1, kind="stable")[:, ::-1][:, :k]
            selected = np.take_along_axis(weights, order, axis=1)
            donors = np.take_along_axis(history, order, axis=1)
            values = np.where(donors >= 0, errors[donors], 0.0)
            w = np.exp((selected - selected[:, :1]) / float(row["temperature"]))
            corrected = base - float(row["gamma"]) * (w * values).sum(axis=1) / w.sum(
                axis=1
            )
            expected = np.sqrt(np.mean([base**2, corrected**2], axis=1))
            np.testing.assert_allclose(
                expected,
                [float(row["baseline"]), float(row["nrmse"])],
                atol=1e-10,
                rtol=0,
            )
    assert len(done) == 288
    print("All 288 rows verified, including 72 hardware NRMSE values.")


if __name__ == "__main__":
    main()
