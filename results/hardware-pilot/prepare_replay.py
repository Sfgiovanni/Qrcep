"""Create frozen residuals from the original test series. Run from the project root."""

import numpy as np

from config import QuantumConfig
from forecasting import point_forecasts
from hardware_pilot import DS, ROOT, SEEDS, load
from quantum_reservoir import QuantumReservoir
from similarity_experiments import neighborhoods

scores = {}
for seed in SEEDS:
    for ix, dataset in enumerate(DS):
        _, y, x = load(dataset)
        reservoir = QuantumReservoir(QuantumConfig(), seed)
        features = reservoir.transform(x)[0]
        for h, _, batch in neighborhoods(
            y, (1, 7, 14), 200, False, memories=("online",)
        ):
            _, errors, _, _ = point_forecasts(
                y,
                307,
                h,
                seed,
                "qrc",
                quantum_config=QuantumConfig(),
                quantum_features=features,
            )
            key = f"{seed}_{ix}_{h}"
            errors[: 387 + h] = np.nan
            scores[key] = errors
            scores[key + "_sd"] = np.std(y[614:])
np.savez_compressed(ROOT / "residuals.npz", **scores)
