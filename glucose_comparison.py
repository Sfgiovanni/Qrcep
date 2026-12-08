"""Compare conventional QRC interval procedures on Dexcom CGM time series."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from threadpoolctl import threadpool_limits

from config import LEVELS, IntervalConfig, QuantumConfig
from conformal_prediction import evaluate_intervals
from datasets import chronological_splits
from forecasting import point_forecasts
from metrics import interval_metrics
from quantum_reservoir import QuantumReservoir

TIMESTAMP = "Timestamp (YYYY-MM-DDThh:mm:ss)"
GLUCOSE = "Glucose Value (mg/dL)"
TEMPERATURES = (0.05, 0.1, 0.25, 0.5, 1.0)


def load_cgm(path):
    frame = pd.read_csv(path, usecols=[TIMESTAMP, "Event Type", GLUCOSE])
    egv = frame.loc[frame["Event Type"].eq("EGV")]
    times = pd.to_datetime(egv[TIMESTAMP], errors="raise", format="mixed")
    glucose = pd.to_numeric(egv[GLUCOSE], errors="coerce")
    series = pd.Series(glucose.to_numpy(dtype=float), index=times).sort_index(kind="stable")
    if series.empty or series.index.hasnans:
        raise ValueError(f"Missing EGV timestamps in {path}.")
    # Each value is available by the right edge. Empty bins remain missing.
    return series.resample("5min", label="right", closed="right").last()


def forecast_cases(series, subject, seeds):
    values = series.to_numpy()
    train_end, val_end, test_start = chronological_splits(len(values))
    validation_start = (train_end + val_end) // 2
    timeline = np.arange(len(values))
    observed = np.isfinite(values)
    validation = timeline[observed & (timeline >= validation_start) & (timeline < val_end)]
    targets = timeline[observed & (timeline >= test_start)]
    for horizon in (6, 12):
        for seed in seeds:
            point, residuals, inputs, _ = point_forecasts(values, train_end, horizon, seed, "qrc")
            features, _ = QuantumReservoir(QuantumConfig(), seed).transform(inputs)
            yield {
                "subject": subject, "seed": seed, "horizon": horizon,
                "values": values, "point": point, "residuals": residuals, "features": features,
                "train_end": train_end, "val_end": val_end, "validation": validation,
                "targets": targets,
            }


def score(case, targets, calibration_start, levels, method, settings, features):
    bounds, ess, used, seconds = evaluate_intervals(
        case["residuals"], case["point"], targets, case["horizon"],
        calibration_start, levels, method, settings, case["seed"], features,
    )
    for j, level in enumerate(levels):
        metrics, _ = interval_metrics(case["values"][targets], case["point"][targets], bounds[:, j], level, ess)
        yield {
            "subject": case["subject"], "seed": case["seed"], "horizon_min": case["horizon"] * 5,
            "method": method, "nominal": level, "n_test": len(targets),
            "mean_calibration_labels": used.mean(), "interval_seconds": seconds, **metrics,
        }


def select_temperature(cases, config):
    rows = []
    for case in cases:
        for tau in TEMPERATURES:
            result, = score(
                case, case["validation"], case["train_end"], (0.90,), "QResCP",
                replace(config, temperature=tau), case["features"],
            )
            rows.append({**result, "temperature": tau})
    validation = pd.DataFrame(rows)
    mean_scores = validation.groupby(["horizon_min", "temperature"], as_index=False)["winkler"].mean()
    best = mean_scores.loc[mean_scores.groupby("horizon_min")["winkler"].idxmin()]
    selected = dict(zip(best["horizon_min"], best["temperature"]))
    validation["selected"] = validation["temperature"].eq(validation["horizon_min"].map(selected))
    return selected, validation


def evaluate_cases(cases, config, audit, selected):
    scp = replace(config, window=None, quantiles="rank", asymmetric=False, decay="none")
    direct = replace(config, quantiles="direct")
    equal_tail = replace(direct, asymmetric=False)
    for case in cases:
        features = case["features"]
        settings = [
            ("SCP", scp, None),
            ("Rolling SCP", replace(scp, window=config.window), None),
            ("QResCP", config, features),
        ]
        if audit:
            flat = np.ones((len(features), 1))
            settings.extend([
                ("Direct", direct, features),
                ("Direct equal tails", equal_tail, features),
                ("Cosine only", replace(equal_tail, decay="none"), features),
                ("Rank decay only", equal_tail, flat),
                ("Uniform signed", replace(equal_tail, decay="none"), flat),
                ("Validation temperature", replace(config, temperature=selected[case["horizon"] * 5]),
                 features),
            ])
        for name, interval_config, states in settings:
            yield from score(case, case["targets"], case["val_end"], LEVELS, name, interval_config, states)


def compare(series, subject, seeds):
    """Evaluate the fixed comparison for one participant."""
    cases = forecast_cases(series, subject, seeds)
    return list(evaluate_cases(cases, IntervalConfig(window=288), False, {}))


def run(files, output, seeds, audit=False):
    output.mkdir(parents=True, exist_ok=True)
    cases, rows, sources = [], [], []
    config = IntervalConfig(window=288)
    with threadpool_limits(limits=1):
        for filename in files:
            series = load_cgm(filename)
            if audit:
                cases.extend(forecast_cases(series, filename.stem, seeds))
            else:
                rows.extend(compare(series, filename.stem, seeds))
            sources.append({
                "file": filename.name, "sha256": hashlib.sha256(filename.read_bytes()).hexdigest(),
                "n_slots": len(series), "n_observed": int(series.count()),
            })
        selected = {}
        if audit:
            selected, validation = select_temperature(cases, config)
            validation.to_csv(output / "validation.csv", index=False)
            rows.extend(evaluate_cases(cases, config, audit, selected))
        metrics = pd.DataFrame(rows)
    metrics.to_csv(output / "metrics.csv", index=False)
    group = ["horizon_min", "method", "nominal"]
    fields = ["coverage", "coverage_gap_pp", "mean_width", "winkler", "mean_ess", "mae", "rmse"]
    participants = metrics.groupby(["subject", *group])[fields].mean()
    summary = participants.groupby(group)[fields].agg(["mean", "std"])
    summary.columns = ["_".join(col) for col in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(output / "summary.csv", index=False)
    (output / "run.json").write_text(json.dumps({
        "inputs": sources, "seeds": seeds, "audit": audit,
        "validation_temperature_by_horizon_min": selected,
    }, indent=2) + "\n")

    if audit:
        summary = summary[summary["method"].isin(("SCP", "Rolling SCP", "QResCP", "Validation temperature"))]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6), layout="constrained")
    for ax, (horizon, subset) in zip(axes, summary.groupby("horizon_min")):
        for method, estimates in subset.groupby("method"):
            ax.plot(estimates["coverage_mean"], estimates["mean_width_mean"], "o-", label=method)
        ax.axvline(0.9, color="0.5", linestyle=":", linewidth=1)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set(title=f"{horizon} min ahead", xlabel="Empirical coverage", ylabel="Mean width (mg/dL)")
    axes[0].legend()
    for extension in ("png", "pdf"):
        fig.savefig(output / f"width_coverage.{extension}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+", help="One Dexcom CSV per participant")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--audit", action="store_true", help="Run ablations and validation-only temperature selection")
    args = parser.parse_args()
    if len({file.stem for file in args.files}) != len(args.files):
        parser.error("Each file must have a distinct participant filename.")
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide distinct nonnegative seeds.")
    folder = "glucose-qrc-audit" if args.audit else "glucose-qrc-comparison"
    run(args.files, args.output or Path("results") / folder, args.seeds, audit=args.audit)
