"""Compare QRC interval procedures on independent WFDB ECG recordings."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wfdb
from threadpoolctl import threadpool_limits

from config import LEVELS, IntervalConfig, QuantumConfig
from conformal_prediction import evaluate_intervals
from datasets import chronological_splits
from forecasting import point_forecasts
from metrics import interval_metrics
from quantum_reservoir import QuantumReservoir


def select_records(dataset, root, count, cohort_seed, *, ptb_fold=10):
    rng = np.random.default_rng(cohort_seed)
    if dataset == "ptb-xl":
        metadata = pd.read_csv(
            root / "ptbxl_database.csv",
            usecols=["ecg_id", "patient_id", "strat_fold", "filename_lr"],
        )
        cohort = metadata.loc[metadata["strat_fold"].eq(ptb_fold)].sort_values("ecg_id")
        cohort = cohort.loc[cohort["filename_lr"].map(
            lambda path: (root / f"{path}.hea").is_file() and (root / f"{path}.dat").is_file()
        )]
        cohort = cohort.sample(frac=1, random_state=cohort_seed).drop_duplicates("patient_id")
        records = [(str(row.ecg_id), root / row.filename_lr) for row in cohort.itertuples()]
        lead = "II"
    else:
        # Records 201 and 202 are from the same subject. Keep one representative.
        record_paths = sorted(root.glob("[0-9][0-9][0-9].hea"))
        records = [
            (path.stem, path.with_suffix("")) for path in record_paths
            if path.stem != "202" and path.with_suffix(".dat").is_file()
            and "MLII" in wfdb.rdheader(str(path.with_suffix(""))).sig_name
        ]
        records = [records[index] for index in rng.permutation(len(records))]
        lead = "MLII"
    if len(records) < count:
        raise ValueError(f"Requested {count} eligible records in {root}, found {len(records)}.")
    return records[:count], lead


def read_waveform(path, lead, seconds=None):
    header = wfdb.rdheader(str(path))
    channel = next(i for i, name in enumerate(header.sig_name) if name.upper() == lead.upper())
    if header.units[channel].lower() != "mv":
        raise ValueError(f"Expected ECG amplitude in mV for {path.name}.")
    end = None if seconds is None else min(header.sig_len, round(header.fs * seconds))
    record = wfdb.rdrecord(str(path), channels=[channel], sampto=end)
    return record.p_signal[:, 0], float(header.fs)


def evaluate_record(record_id, signal, frequency, seed, dataset, window_seconds):
    train, validation, calibration = chronological_splits(len(signal))
    observed_targets = np.flatnonzero(np.isfinite(signal[calibration:])) + calibration
    config = IntervalConfig(window=max(1, round(window_seconds * frequency)))
    uniform = replace(config, window=None, quantiles="rank", decay="none", asymmetric=False)
    methods = (
        ("SCP", uniform, None),
        ("Rolling SCP", replace(uniform, window=config.window), None),
        ("QResCP", config, "states"),
    )
    metrics = []
    for milliseconds in (50, 100):
        horizon = round(frequency * milliseconds / 1000)
        forecasts, residuals, inputs, point_time = point_forecasts(
            signal, train, horizon, seed, "qrc"
        )
        states, _ = QuantumReservoir(QuantumConfig(), seed).transform(inputs)
        for name, settings, representation in methods:
            bounds, ess, _, elapsed = evaluate_intervals(
                residuals, forecasts, observed_targets, horizon, validation, LEVELS, name,
                settings, seed, states if representation else None,
            )
            for j, nominal in enumerate(LEVELS):
                scores, _ = interval_metrics(
                    signal[observed_targets], forecasts[observed_targets], bounds[:, j], nominal, ess,
                )
                metrics.append({
                    "dataset": dataset, "record": record_id, "sampling_hz": frequency,
                    "seed": seed, "horizon_ms": milliseconds, "horizon_samples": horizon,
                    "method": name, "nominal": nominal, "n_test": len(observed_targets),
                    **scores, "forecast_seconds": point_time, "interval_seconds": elapsed,
                })
    return metrics


def summarize(results):
    settings = ["dataset", "horizon_ms", "method", "nominal"]
    scores = ["coverage", "coverage_gap_pp", "mean_width", "winkler", "mean_ess", "mae", "rmse"]
    records = results.groupby([*settings, "record"], as_index=False)[scores].mean()
    summary = records.groupby(settings)[scores].agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    return records, summary.reset_index()


def paired_intervals(records):
    rows = []
    rng = np.random.default_rng(2026)
    groups = ["dataset", "horizon_ms", "nominal"]
    for key, group in records.groupby(groups):
        for metric in ("coverage", "mean_width", "winkler"):
            paired = group.pivot(index="record", columns="method", values=metric)
            differences = (paired["QResCP"] - paired["Rolling SCP"]).to_numpy()
            bootstrap = rng.choice(differences, (2000, len(differences))).mean(axis=1)
            lower, upper = np.quantile(bootstrap, [0.025, 0.975])
            rows.append({
                **dict(zip(groups, key)), "metric": metric, "n_records": len(differences),
                "qrescp_minus_rolling_scp": differences.mean(), "ci_95_lower": lower,
                "ci_95_upper": upper,
            })
    return pd.DataFrame(rows)


def plot_summary(summary, destination):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for (horizon, group), axis in zip(summary.groupby("horizon_ms"), axes):
        for method, curve in group.groupby("method", sort=False):
            axis.plot(curve["coverage_mean"], curve["mean_width_mean"], marker="o", label=method)
        axis.axvline(0.9, color="0.5", linestyle=":", linewidth=1)
        axis.set(title=f"{horizon} ms ahead", xlabel="Mean empirical coverage",
                 ylabel="Mean interval width (mV)")
    axes[0].legend()
    for extension in ("png", "pdf"):
        fig.savefig(destination / f"width_coverage.{extension}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("mit-bih", "ptb-xl"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--records", type=int)
    parser.add_argument("--cohort-seed", type=int, default=2026)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--window-seconds", type=float, default=2)
    parser.add_argument("--mit-seconds", type=float, default=30)
    args = parser.parse_args()
    if args.records is None:
        args.records = 64 if args.dataset == "ptb-xl" else 16
    if (args.records < 2 or len(set(args.seeds)) != len(args.seeds)
            or min(args.seeds) < 0 or args.cohort_seed < 0
            or not np.isfinite(args.window_seconds) or args.window_seconds <= 0
            or not np.isfinite(args.mit_seconds) or args.mit_seconds < 5):
        parser.error("Require at least two records, distinct nonnegative seeds and valid durations.")
    selected, lead = select_records(args.dataset, args.root, args.records, args.cohort_seed)
    destination = args.output or Path("results") / f"{args.dataset}-qrc-comparison"
    rows = []
    with threadpool_limits(limits=1):
        for index, (record, path) in enumerate(selected, start=1):
            signal, sample_rate = read_waveform(
                path, lead, args.mit_seconds if args.dataset == "mit-bih" else None
            )
            for seed in args.seeds:
                rows.extend(evaluate_record(
                    record, signal, sample_rate, seed, args.dataset, args.window_seconds
                ))
            if index % 8 == 0 or index == len(selected):
                print(f"{args.dataset}: {index}/{len(selected)} records complete", flush=True)
    destination.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    records, summary = summarize(results)
    results.to_csv(destination / "metrics.csv", index=False)
    summary.to_csv(destination / "summary.csv", index=False)
    paired_intervals(records).to_csv(destination / "paired_intervals.csv", index=False)
    plot_summary(summary, destination)
    (destination / "run.json").write_text(json.dumps({
        **vars(args), "record_ids": [record for record, _ in selected], "lead": lead,
        "quantum_config": vars(QuantumConfig()), "levels": LEVELS,
        "wfdb_version": wfdb.__version__,
    }, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
