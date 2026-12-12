"""Test residual retrieval on held-out CHB-MIT scalp EEG subjects."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from glucose_tuning import READOUT_GRID
from ratl_comparison import evaluate

HORIZONS = (1, 8, 32)
CONDITION = "interictal"
SAMPLING_HZ = 256
SEGMENT_LENGTH = 3072


def read_cohort(root, cohort_seed):
    index = json.loads((root / "segment_index.json").read_text())
    if index["sampling_rate_hz"] != SAMPLING_HZ or index["channel"] != "FP1-F7":
        raise ValueError("Expected CHB-MIT FP1-F7 at 256 Hz.")
    manifest = json.loads((root / "segment_manifest.json").read_text())
    chosen = {}
    for entry in sorted(manifest, key=lambda row: row["segment_id"]):
        # chb01 and chb21 are two recordings from the same person.
        if entry["condition"] == CONDITION and entry["subject"] != "chb21":
            chosen.setdefault(entry["subject"], entry)
    traces = {}
    for subject, entry in chosen.items():
        path = root / "sets" / CONDITION / f'{entry["segment_id"]}.npy'
        values = np.load(path, allow_pickle=False)
        if hashlib.sha256(values.tobytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Signal hash mismatch for {path.name}.")
        if values.ndim != 1 or len(values) < SEGMENT_LENGTH or not np.isfinite(values).all():
            raise ValueError(f"Invalid signal shape or values in {path.name}.")
        traces[subject] = values[:SEGMENT_LENGTH]

    if len(traces) < 6:
        raise ValueError("Need at least six eligible CHB-MIT subjects.")
    subjects = np.random.default_rng(cohort_seed).permutation(sorted(traces))
    middle = len(subjects) // 2
    development = {str(key): traces[key] for key in subjects[:middle]}
    holdout = {str(key): traces[key] for key in subjects[middle:]}
    return development, holdout, chosen


def run(root, output, seeds, cohort_seed):
    development, holdout, manifest = read_cohort(root, cohort_seed)
    readout = READOUT_GRID.index(((3, 2, 1.0), 1.0))
    output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        evaluate(
            development, holdout, seeds, dict.fromkeys(HORIZONS, readout), output,
            horizons=HORIZONS, sample_period=1000 / SAMPLING_HZ, horizon_column="horizon_ms",
            memory_size=512, include_persistence=True,
        )
    (output / "run.json").write_text(json.dumps({
        "dataset": "CHB-MIT Scalp EEG Database v1.0.0", "condition": CONDITION,
        "channel": "FP1-F7", "units": "ADC counts", "sampling_hz": SAMPLING_HZ,
        "horizons_samples": HORIZONS, "max_memory_labels": 512,
        "initial_samples_per_segment": SEGMENT_LENGTH, "cohort_seed": cohort_seed,
        "seeds": seeds, "development": {key: manifest[key] for key in development},
        "test": {key: manifest[key] for key in holdout},
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Local CHB-MIT segment archive")
    parser.add_argument("--output", type=Path, default=Path("results/chbmit-ratl"))
    parser.add_argument("--cohort-seed", type=int, default=2026)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    args = parser.parse_args()
    if args.cohort_seed < 0 or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide a nonnegative cohort seed and distinct nonnegative model seeds.")
    run(args.root, args.output, args.seeds, args.cohort_seed)
