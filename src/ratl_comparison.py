"""Test causal residual retrieval with a frozen QRC forecaster on glucose."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from conformal_prediction import calibration_indices
from datasets import chronological_splits
from forecasting import point_forecasts, standardize_history
from glucose_tuning import READOUT_GRID, read_participants, readout_options
from quantum_reservoir import QuantumReservoir
from similarity import similarity_scores

HORIZONS = (1, 6, 12)
NEIGHBORS = (8, 16, 32, 64, 128)
TEMPERATURES = (0.05, 0.2, 1.0)
GAIN = (0.0, 0.25, 0.5, 0.75, 1.0)
MEMORY_MODES = ("online", "fixed")
MEMORY_SIZE = 576

RECENCY = [("recent", k, None, None) for k in NEIGHBORS]
RETRIEVAL = [("quantum", k, metric, tau) for metric, k, tau
             in product(("cosine", "rbf"), NEIGHBORS, TEMPERATURES)]
CANDIDATES = RECENCY + RETRIEVAL


def forecast_trace(values, horizon, seed, readout, validation, *, with_keys=True):
    train, memory_end, test_start = chronological_splits(len(values))
    eval_start = int(0.65 * len(values)) if validation else test_start
    available = values[:test_start] if validation else values
    targets = eval_start + np.flatnonzero(np.isfinite(available[eval_start:]))
    quantum, alpha = readout_options(readout)
    point, residuals, _, _ = point_forecasts(
        available, train, horizon, seed, "qrc", quantum_config=quantum, ridge_alpha=alpha,
    )
    features = None
    if with_keys:
        normalized, _, _ = standardize_history(available, train)
        features, _ = QuantumReservoir(quantum, seed).transform(normalized)
    return targets, point, residuals, features, train + horizon - 1, memory_end


def correction_matrix(targets, residuals, features, horizon, first_label, frozen_before=None,
                      *, memory_size=MEMORY_SIZE):
    """Return candidate corrections. Label j carries the key from origin j - horizon."""
    labels = first_label + np.flatnonzero(np.isfinite(residuals[first_label:]))
    if frozen_before is not None:
        labels = labels[labels < frozen_before]
    output = np.zeros((len(targets), len(CANDIDATES)))
    for row, target in enumerate(targets):
        origin = target - horizon
        eligible = calibration_indices(labels, origin, memory_size)
        if not eligible.size:
            continue
        sizes = np.minimum(NEIGHBORS, len(eligible))
        recent_labels = eligible[-NEIGHBORS[-1]:][::-1]
        output[row, :len(RECENCY)] = np.cumsum(residuals[recent_labels])[sizes - 1] / sizes
        position = len(RECENCY)
        for metric in ("cosine", "rbf"):
            scores = similarity_scores(features[origin], features[eligible - horizon], metric)
            order = np.argsort(scores, kind="stable")[-NEIGHBORS[-1]:][::-1]
            selected_scores = scores[order]
            selected_residuals = residuals[eligible[order]]
            logits = (selected_scores[:, None] - selected_scores[0]) / TEMPERATURES
            weights = np.exp(logits)
            corrected = (
                np.cumsum(weights * selected_residuals[:, None], axis=0)[sizes - 1]
                / np.cumsum(weights, axis=0)[sizes - 1]
            )
            output[row, position:position + corrected.size] = corrected.ravel()
            position += corrected.size
    return output


def point_search_one_step(development, seeds):
    scores = []
    for index in range(len(READOUT_GRID)):
        errors = []
        for trace in development.values():
            for seed in seeds:
                targets, _, residuals, *_ = forecast_trace(
                    trace, 1, seed, index, validation=True, with_keys=False,
                )
                errors.append(np.abs(residuals[targets]).mean())
        scores.append(np.mean(errors))
    return int(np.argmin(scores)), scores


def evaluate(development, holdout, seeds, readouts, output, *, horizons=HORIZONS,
             sample_period=5, horizon_column="horizon_min", memory_size=MEMORY_SIZE,
             include_persistence=False, forecast_provider=None, base_method="QRC",
             retrieval_name="Quantum"):
    def predict(subject, trace, horizon, seed, validation):
        if forecast_provider is not None:
            return forecast_provider(subject, trace, horizon, seed, validation)
        return forecast_trace(trace, horizon, seed, readouts[horizon], validation=validation)

    retrieval_key = retrieval_name.lower()
    direct, tuned = f"{retrieval_name} Direct", f"{retrieval_name} tuned"
    validation = []
    selected = {}
    for horizon in horizons:
        val_traces = [
            predict(subject, trace, horizon, seed, validation=True)
            for subject, trace in development.items() for seed in seeds
        ]
        for mode in MEMORY_MODES:
            errors = []
            for targets, _, residuals, features, first, memory_end in val_traces:
                corrections = correction_matrix(
                    targets, residuals, features, horizon, first,
                    memory_end if mode == "fixed" else None,
                    memory_size=memory_size,
                )
                error = residuals[targets, None, None] - corrections[:, :, None] * GAIN
                errors.append((error ** 2).mean(axis=0))
            mse = np.mean(errors, axis=0)
            candidates = pd.DataFrame([
                {
                    horizon_column: horizon * sample_period, "memory": mode, "candidate_id": i,
                    "key": "recent" if key == "recent" else retrieval_key,
                    "neighbors": k, "similarity": metric, "temperature": tau,
                    "gamma": gamma, "mse": mse[i, j],
                }
                for i, (key, k, metric, tau) in enumerate(CANDIDATES) for j, gamma in enumerate(GAIN)
            ])
            retrieval = candidates[candidates.key.eq(retrieval_key)]
            for label, pool in (
                ("Recent mean", candidates[candidates.key.eq("recent")]),
                (direct, retrieval[retrieval.gamma.eq(1.0)]),
                (tuned, retrieval),
            ):
                best = pool.sort_values(["mse", "gamma", "candidate_id"]).iloc[0].to_dict()
                selected[horizon, mode, label] = {**best, "method": label}
            validation.append(candidates)
    pd.concat(validation).to_csv(output / "validation.csv", index=False)
    pd.DataFrame(selected.values()).to_csv(output / "selected.csv", index=False)

    scored = []
    for horizon in horizons:
        for subject, trace in holdout.items():
            persistent_error = None
            if include_persistence:
                train_end, _, test_start = chronological_splits(len(trace))
                available, center, scale = standardize_history(trace, train_end)
                observed = test_start + np.flatnonzero(np.isfinite(trace[test_start:]))
                persistent_error = trace[observed] - (available[observed - horizon] * scale + center)
            for seed in seeds:
                targets, _, residuals, features, first, memory_end = predict(
                    subject, trace, horizon, seed, validation=False
                )
                for mode in MEMORY_MODES:
                    corrections = correction_matrix(
                        targets, residuals, features, horizon, first,
                        memory_end if mode == "fixed" else None,
                        memory_size=memory_size,
                    )
                    base = residuals[targets]
                    candidates = [(base_method, base)]
                    if persistent_error is not None:
                        candidates.append(("Persistence", persistent_error))
                    for label in ("Recent mean", direct, tuned):
                        choice = selected[horizon, mode, label]
                        delta = choice["gamma"] * corrections[:, choice["candidate_id"]]
                        candidates.append((label, base - delta))
                    for method, error in candidates:
                        scored.append({
                            horizon_column: horizon * sample_period, "memory": mode, "subject": subject,
                            "seed": seed, "method": method, "n_test": len(targets),
                            "mae": np.abs(error).mean(), "rmse": np.sqrt(np.mean(error ** 2)),
                            "bias": error.mean(),
                        })
    metrics = pd.DataFrame(scored)
    metrics.to_csv(output / "metrics.csv", index=False)
    group = ["memory", horizon_column, "method"]
    fields = ["mae", "rmse", "bias"]
    by_subject = metrics.groupby([*group, "subject"])[fields].mean()
    summary = by_subject.groupby(group)[fields].agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    summary.reset_index().to_csv(output / "summary.csv", index=False)


def run(development, holdout, seeds, base_manifest, output):
    if set(development) & set(holdout):
        raise ValueError("Development and test participants must be disjoint.")
    manifest = json.loads(base_manifest.read_text())
    if set(manifest["development"]) != set(development):
        raise ValueError("The frozen QRC settings must have been selected on the specified development cohort.")
    readouts = {h: manifest["selected_readout_ids"][str(h * 5)] for h in (6, 12)}
    output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        readouts[1], one_step_scores = point_search_one_step(development, seeds)
        evaluate(development, holdout, seeds, readouts, output)
    (output / "run.json").write_text(json.dumps({
        "development": list(development), "test": list(holdout), "seeds": seeds,
        "readout_ids_by_horizon": readouts, "one_step_validation_mae": one_step_scores,
        "max_memory_labels": MEMORY_SIZE,
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", nargs="+", required=True, type=Path)
    parser.add_argument("--holdout", nargs="+", required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--base-manifest", type=Path, default=Path("results/glucose-qrc-tuning/run.json"))
    parser.add_argument("--output", type=Path, default=Path("results/glucose-ratl"))
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide distinct nonnegative seeds.")
    run(read_participants(args.development), read_participants(args.holdout),
        args.seeds, args.base_manifest, args.output)
