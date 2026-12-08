"""Tune glucose interval procedures before evaluating unseen participants."""

import argparse
import json
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from config import IntervalConfig, QuantumConfig
from conformal_prediction import evaluate_intervals
from datasets import chronological_splits
from forecasting import point_forecasts
from glucose_comparison import load_cgm
from quantum_reservoir import QuantumReservoir

TARGET = 0.90
HORIZONS = (6, 12)
WINDOWS = (144, 288, 576, None)
LEVELS = np.array([0.80, 0.83, 0.86, 0.88, 0.90, 0.92, 0.94, 0.95,
                   0.96, 0.97, 0.98, 0.99, 0.995])
READOUT_GRID = tuple(product(
    ((2, 2, 1.0), (3, 1, 1.0), (3, 2, 0.5), (3, 2, 1.0), (3, 4, 1.0), (4, 2, 1.0)),
    (0.1, 1.0, 10.0),
))
RESERVOIRS = (QuantumConfig(qubits=2), QuantumConfig(), QuantumConfig(qubits=4, virtual_nodes=3))


def interval_grid():
    standard = [
        (method, None, IntervalConfig(window=window, decay="none", quantiles="rank", asymmetric=False))
        for method in ("SCP", "Rolling SCP") for window in WINDOWS
    ]
    default = IntervalConfig(window=288)
    # Explicitly include the original procedure and weakly localized configurations.
    quantum = [(1, default)] + [
        (1, replace(default, window=window, temperature=10.0, decay="none",
                    quantiles="direct", asymmetric=False))
        for window in WINDOWS
    ]
    remaining = list(product(
        range(len(RESERVOIRS)), WINDOWS, (0.03, 0.1, 0.3, 1.0, 3.0, 10.0),
        ("cosine", "rbf"), ("rank", "none"), ("direct", "sample"), (False, True),
    ))
    rng = np.random.default_rng(2026)
    for index in rng.permutation(len(remaining)):
        reservoir, window, temp, similarity, decay, quantiles, asymmetric = remaining[index]
        candidate = (reservoir, replace(
            default, window=window, temperature=temp, similarity=similarity, decay=decay,
            quantiles=quantiles, asymmetric=asymmetric,
        ))
        if candidate not in quantum:
            quantum.append(candidate)
        if len(quantum) == 48:
            break
    return standard + [("QResCP", reservoir, config) for reservoir, config in quantum]


def readout_options(index):
    (qubits, virtual_nodes, evolution_time), alpha = READOUT_GRID[index]
    return QuantumConfig(qubits=qubits, virtual_nodes=virtual_nodes, evolution_time=evolution_time), alpha


def make_cases(participants, horizon, seeds, readout, validation):
    quantum, alpha = readout_options(readout)
    for name, values in participants.items():
        train, calibration, test = chronological_splits(len(values))
        start = int(0.65 * len(values)) if validation else test
        data = values[:test] if validation else values
        targets = start + np.flatnonzero(np.isfinite(data[start:]))
        if not len(targets):
            raise ValueError(f"No observed evaluation targets for {name}.")
        calibration_start = max(train + horizon - 1, train if validation else calibration)
        for seed in seeds:
            point, residuals, inputs, _ = point_forecasts(
                data, train, horizon, seed, "qrc", quantum_config=quantum, ridge_alpha=alpha,
            )
            yield name, data, targets, calibration_start, seed, point, residuals, inputs


def point_search(participants, seeds):
    rows = []
    for horizon in HORIZONS:
        for candidate in range(len(READOUT_GRID)):
            errors = [
                np.abs(values[targets] - point[targets]).mean()
                for _, values, targets, _, _, point, _, _ in make_cases(
                    participants, horizon, seeds, candidate, validation=True
                )
            ]
            quantum, alpha = readout_options(candidate)
            rows.append({
                "horizon_min": horizon * 5, "readout_id": candidate, **asdict(quantum),
                "ridge_alpha": alpha, "validation_mae": np.mean(errors),
            })
        print(f"Point-forecast search finished at {horizon * 5} minutes.", flush=True)
    scores = pd.DataFrame(rows)
    best = scores.loc[scores.groupby("horizon_min")["validation_mae"].idxmin()]
    selected = dict(zip(best["horizon_min"], best["readout_id"]))
    return scores, selected


def interval_scores(case, horizon, method, config, levels, features):
    _, values, targets, start, seed, point, residuals, _ = case
    bounds, ess, used, _ = evaluate_intervals(
        residuals, point, targets, horizon, start, levels, method, config, seed, features,
    )
    observed = values[targets, None]
    lower, upper = bounds[..., 0], bounds[..., 1]
    width = upper - lower
    winkler = width + (2 / (1 - TARGET)) * (
        np.maximum(lower - observed, 0) + np.maximum(observed - upper, 0)
    )
    return pd.DataFrame({
        "calibration_level": levels,
        "coverage": ((lower <= observed) & (observed <= upper)).mean(axis=0),
        "mean_width": width.mean(axis=0),
        "winkler_at_90": winkler.mean(axis=0),
        "mean_ess": ess.mean(),
        "mean_calibration_count": used.mean(),
        "n_test": len(targets),
    })


def choose_setting(group):
    valid = group[np.isfinite(group["mean_width"])]
    if valid.empty:
        raise ValueError("No finite intervals in validation grid.")
    covered = valid[valid["coverage"] >= TARGET]
    if not covered.empty:
        return covered.sort_values(["mean_width", "winkler_at_90", "candidate_id", "calibration_level"]).iloc[0]
    return valid.sort_values(
        ["coverage", "mean_width", "winkler_at_90", "candidate_id", "calibration_level"],
        ascending=[False, True, True, True, True],
    ).iloc[0]


def interval_search(participants, seeds, readouts, grid):
    rows = []
    for horizon in HORIZONS:
        cases = list(make_cases(participants, horizon, seeds, readouts[horizon * 5], validation=True))
        features = [
            [QuantumReservoir(config, case[4]).transform(case[7])[0] for config in RESERVOIRS]
            for case in cases
        ]
        for index, (method, reservoir, config) in enumerate(grid):
            scores = [
                interval_scores(case, horizon, method, config, LEVELS,
                                None if reservoir is None else states[reservoir])
                for case, states in zip(cases, features)
            ]
            pooled = pd.concat(scores).groupby("calibration_level", as_index=False).mean()
            rows.append(pooled.assign(horizon_min=horizon * 5, method=method, candidate_id=index))
        print(f"Interval search finished at {horizon * 5} minutes.", flush=True)
    validation = pd.concat(rows, ignore_index=True)
    selected = pd.DataFrame([
        choose_setting(group) for _, group in validation.groupby(["horizon_min", "method"])
    ])
    return validation, selected


def test_settings(participants, seeds, readouts, grid, selected, cohort):
    rows = []
    for horizon in HORIZONS:
        settings = selected[selected["horizon_min"].eq(horizon * 5)]
        for case in make_cases(participants, horizon, seeds, readouts[horizon * 5], validation=False):
            name, values, targets, _, seed, point, _, inputs = case
            errors = values[targets] - point[targets]
            mae = np.abs(errors).mean()
            rmse = np.sqrt(np.mean(errors ** 2))
            for choice in settings.itertuples():
                method, reservoir, config = grid[choice.candidate_id]
                features = None if reservoir is None else QuantumReservoir(
                    RESERVOIRS[reservoir], seed
                ).transform(inputs)[0]
                results = interval_scores(case, horizon, method, config, [choice.calibration_level], features)
                rows.append(results.assign(
                    cohort=cohort, subject=name, seed=seed, horizon_min=horizon * 5, method=method,
                    mae=mae, rmse=rmse, coverage_gap_pp=100 * (results["coverage"] - TARGET),
                    candidate_id=choice.candidate_id,
                ))
    return rows


def summarize_test_scores(score_rows):
    keys = ["cohort", "horizon_min", "method", "calibration_level"]
    metrics = ["coverage", "coverage_gap_pp", "mean_width", "winkler_at_90", "mean_ess", "mae", "rmse"]
    per_subject = score_rows.groupby([*keys, "subject"])[metrics].mean()
    summary = per_subject.groupby(keys)[metrics].agg(["mean", "std"])
    summary.columns = ["_".join(col) for col in summary.columns]
    return summary.reset_index()


def read_participants(files):
    participants = {}
    for path in files:
        if path.stem in participants:
            raise ValueError(f"Participant filename repeats: {path.stem}")
        participants[path.stem] = load_cgm(path).to_numpy()
    return participants


def run(development, holdout, seeds, output):
    if set(development) & set(holdout):
        raise ValueError("Use disjoint participants for development and holdout.")
    output.mkdir(parents=True, exist_ok=True)
    grid = interval_grid()
    with threadpool_limits(limits=1):
        point_validation, readouts = point_search(development, seeds)
        point_validation.to_csv(output / "point_validation.csv", index=False)
        validation, selected = interval_search(development, seeds, readouts, grid)
        validation.to_csv(output / "interval_validation.csv", index=False)
        selected.to_csv(output / "selected.csv", index=False)
        rows = test_settings(development, seeds, readouts, grid, selected, "development_test")
        rows.extend(test_settings(holdout, seeds, readouts, grid, selected, "held_out_participants"))
    score_rows = pd.concat(rows, ignore_index=True)
    score_rows.to_csv(output / "metrics.csv", index=False)
    summarize_test_scores(score_rows).to_csv(output / "summary.csv", index=False)

    def candidate_config(index):
        method, reservoir, config = grid[index]
        return {
            "candidate_id": index, "method": method, "interval": asdict(config),
            "residual_reservoir": None if reservoir is None else asdict(RESERVOIRS[reservoir]),
        }

    (output / "run.json").write_text(json.dumps({
        "development": list(development), "held_out_participants": list(holdout),
        "seeds": seeds, "target_coverage": TARGET, "selected_readout_ids": readouts,
        "selected_readouts": {h: {"reservoir": asdict(readout_options(i)[0]),
                                  "ridge_alpha": readout_options(i)[1]} for h, i in readouts.items()},
        "interval_grid": [candidate_config(index) for index in range(len(grid))],
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", nargs="+", type=Path, required=True)
    parser.add_argument("--holdout", nargs="+", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    parser.add_argument("--output", type=Path, default=Path("results/glucose-qrc-tuning"))
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Provide distinct nonnegative seeds.")
    run(read_participants(args.development), read_participants(args.holdout), args.seeds, args.output)
