"""Evaluate residual retrieval with a frozen QRC on PTB-XL lead II."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ecg_comparison import read_waveform, select_records
from glucose_tuning import READOUT_GRID, readout_options
from ratl_comparison import evaluate


def read_fold(root, fold, count, cohort_seed):
    records, lead = select_records("ptb-xl", root, count, cohort_seed, ptb_fold=fold)
    traces = {}
    for record, path in records:
        values, frequency = read_waveform(path, lead)
        if frequency != 100 or len(values) != 1000:
            raise ValueError(f"Expected 10 seconds at 100 Hz for PTB-XL record {record}.")
        traces[record] = values
    return traces


def paired_rmse(metrics):
    """Bootstrap mean paired RMSE differences using patients as sampling units."""
    rng = np.random.default_rng(2026)
    groups = ["memory", "horizon_ms"]
    means = metrics.groupby([*groups, "subject", "method"])["rmse"].mean()
    rows = []
    for (memory, horizon), group in means.groupby(level=groups):
        paired = group.droplevel(groups).unstack("method")
        for method in ("Quantum Direct", "Quantum tuned"):
            for reference in ("QRC", "Recent mean"):
                differences = (paired[method] - paired[reference]).to_numpy()
                bootstrap = rng.choice(differences, (4000, len(differences))).mean(axis=1)
                lower, upper = np.quantile(bootstrap, [0.025, 0.975])
                rows.append({
                    "memory": memory, "horizon_ms": horizon, "method": method, "reference": reference,
                    "n_patients": len(differences), "patients_with_lower_rmse": (differences < 0).sum(),
                    "rmse_difference_mv": differences.mean(), "ci_95_lower_mv": lower, "ci_95_upper_mv": upper,
                })
    return pd.DataFrame(rows)


def run(root, output, development_count, test_count, cohort_seed, seeds):
    development = read_fold(root, 9, development_count, cohort_seed)
    holdout = read_fold(root, 10, test_count, cohort_seed)
    metadata = pd.read_csv(root / "ptbxl_database.csv", usecols=["ecg_id", "patient_id"])
    patients = metadata.set_index(metadata["ecg_id"].astype(str))["patient_id"]
    if set(patients.loc[list(development)]) & set(patients.loc[list(holdout)]):
        raise ValueError("PTB-XL development and test records must have disjoint patients.")

    horizons = (1, 5, 10)
    candidate = READOUT_GRID.index(((3, 2, 1.0), 1.0))
    reservoir, ridge_alpha = readout_options(candidate)
    readouts = dict.fromkeys(horizons, candidate)
    output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        evaluate(
            development, holdout, seeds, readouts, output, horizons=horizons, sample_period=10,
            horizon_column="horizon_ms", memory_size=200,
        )
    paired_rmse(pd.read_csv(output / "metrics.csv")).to_csv(output / "paired_rmse.csv", index=False)
    (output / "run.json").write_text(json.dumps({
        "dataset": "PTB-XL", "lead": "II", "sampling_hz": 100, "cohort_seed": cohort_seed,
        "development_fold": 9, "development_records": list(development),
        "test_fold": 10, "test_records": list(holdout), "seeds": seeds,
        "horizons_ms": [h * 10 for h in horizons], "max_memory_labels": 200,
        "base_qrc": asdict(reservoir), "ridge_alpha": ridge_alpha,
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/ptb-xl-ratl"))
    parser.add_argument("--development-records", type=int, default=64)
    parser.add_argument("--test-records", type=int, default=64)
    parser.add_argument("--cohort-seed", type=int, default=2026)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    args = parser.parse_args()
    if (min(args.development_records, args.test_records) < 2 or args.cohort_seed < 0
            or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds)):
        parser.error("Require at least two records per cohort and distinct nonnegative seeds.")
    run(args.root, args.output, args.development_records, args.test_records, args.cohort_seed, args.seeds)
