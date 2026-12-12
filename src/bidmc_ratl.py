"""Test RATL-style correction on BIDMC respiratory-rate monitoring."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from datasets import chronological_splits
from glucose_tuning import READOUT_GRID
from ratl_comparison import evaluate

HORIZONS = (1, 10, 30)


def read_respiratory_rate(path):
    """Read respiration monitoring values and preserve missing one-second slots."""
    frame = pd.read_csv(path, skipinitialspace=True)
    seconds = pd.to_numeric(frame["Time [s]"]).to_numpy(dtype=float)
    if (not len(seconds) or not np.isfinite(seconds).all()
            or np.any(seconds != np.rint(seconds)) or np.any(np.diff(seconds) <= 0)):
        raise ValueError(f"Invalid one-second time grid in {path.name}.")
    times = seconds.astype(int)
    rate = pd.to_numeric(frame["RESP"], errors="raise")
    return pd.Series(rate.to_numpy(dtype=float), index=times).reindex(
        np.arange(times[0], times[-1] + 1)
    ).to_numpy()


def run(files, output, seeds, cohort_seed):
    traces = {}
    excluded = []
    for path in sorted(files):
        values = read_respiratory_rate(path)
        train, _, test = chronological_splits(len(values))
        validation = int(0.65 * len(values))
        earliest_label = train + max(HORIZONS) - 1
        first_val_origin = validation - max(HORIZONS)
        if (train <= 12 + max(HORIZONS)
                or np.isfinite(values[12 + max(HORIZONS) - 1:train]).sum() < 2
                or not np.isfinite(values[earliest_label:first_val_origin + 1]).any()
                or not np.isfinite(values[validation:test]).any()
                or not np.isfinite(values[test:]).any()):
            excluded.append(path.stem)
            continue
        if path.stem in traces:
            raise ValueError(f"Duplicate recording {path.stem}.")
        traces[path.stem] = values
    if len(traces) < 6:
        raise ValueError("Need at least six eligible BIDMC recordings.")

    records = np.random.default_rng(cohort_seed).permutation(sorted(traces))
    middle = len(records) // 2
    development = {str(key): traces[key] for key in records[:middle]}
    holdout = {str(key): traces[key] for key in records[middle:]}
    readout = READOUT_GRID.index(((3, 2, 1.0), 1.0))
    output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        evaluate(
            development, holdout, seeds, dict.fromkeys(HORIZONS, readout), output,
            horizons=HORIZONS, sample_period=1, horizon_column="horizon_s",
            memory_size=200, include_persistence=True,
        )
    (output / "run.json").write_text(json.dumps({
        "dataset": "BIDMC PPG and Respiration Dataset v1.0.0", "target": "RESP",
        "units": "breaths/min", "sampling_hz": 1, "horizons_s": HORIZONS,
        "cohort_seed": cohort_seed, "seeds": seeds, "max_memory_labels": 200,
        "development_records": list(development), "test_records": list(holdout),
        "development_observed": {name: int(np.isfinite(trace).sum()) for name, trace in development.items()},
        "test_observed": {name: int(np.isfinite(trace).sum()) for name, trace in holdout.items()},
        "excluded_records": excluded,
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+", help="BIDMC Numerics CSV recordings")
    parser.add_argument("--output", type=Path, default=Path("results/bidmc-ratl"))
    parser.add_argument("--cohort-seed", type=int, default=2026)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    args = parser.parse_args()
    if args.cohort_seed < 0 or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide nonnegative cohort and distinct model seeds.")
    run(args.files, args.output, args.seeds, args.cohort_seed)
