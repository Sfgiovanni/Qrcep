"""Evaluate residual retrieval with learned forecasters on frozen cohorts."""

import argparse
import json
from pathlib import Path

import numpy as np

from datasets import chronological_splits
from forecasting import standardize_history

SPECS = {
    "glucose": ((1, 6, 12), 5, "horizon_min", 576, "mg/dL"),
    "ptb-xl": ((1, 5, 10), 10, "horizon_ms", 200, "mV"),
    "bidmc": ((1, 10, 30), 1, "horizon_s", 200, "breaths/min"),
    "chbmit": ((1, 8, 32), 1000 / 256, "horizon_ms", 512, "ADC counts"),
}
LOOKBACK = 12
MAX_TRAIN_WINDOWS = 192


def prepare(path, glucose, glucose_holdout, ptb, bidmc, eeg):
    from bidmc_ratl import read_respiratory_rate
    from chbmit_ratl import read_cohort
    from ecg_ratl import read_fold
    from glucose_comparison import load_cgm

    manifests = {
        name: json.loads((Path("results") / f"{name}-ratl" / "run.json").read_text())
        for name in SPECS
    }
    glucose_info = manifests["glucose"]
    ptb_info = manifests["ptb-xl"]
    bidmc_info = manifests["bidmc"]
    eeg_info = manifests["chbmit"]

    def read_files(root, names, loader):
        return {name: loader(root / f"{name}.csv") for name in names}

    ptb_dev = read_fold(ptb, 9, len(ptb_info["development_records"]), ptb_info["cohort_seed"])
    ptb_test = read_fold(ptb, 10, len(ptb_info["test_records"]), ptb_info["cohort_seed"])
    if list(ptb_dev) != ptb_info["development_records"] or list(ptb_test) != ptb_info["test_records"]:
        raise ValueError("PTB-XL cohort differs from the previous run.")
    eeg_dev, eeg_test, _ = read_cohort(eeg, eeg_info["cohort_seed"])
    if list(eeg_dev) != list(eeg_info["development"]) or list(eeg_test) != list(eeg_info["test"]):
        raise ValueError("CHB-MIT cohort differs from the previous run.")

    def glucose_values(csv):
        return load_cgm(csv).to_numpy()

    cohorts = {
        "glucose": (read_files(glucose, glucose_info["development"], glucose_values),
                    read_files(glucose_holdout, glucose_info["test"], glucose_values)),
        "ptb-xl": (ptb_dev, ptb_test),
        "bidmc": (read_files(bidmc, bidmc_info["development_records"], read_respiratory_rate),
                  read_files(bidmc, bidmc_info["test_records"], read_respiratory_rate)),
        "chbmit": (eeg_dev, eeg_test),
    }
    path.mkdir(parents=True, exist_ok=True)
    for name, (development, holdout) in cohorts.items():
        if set(development) & set(holdout):
            raise ValueError(f"Overlapping cohorts for {name}.")
        np.savez_compressed(path / f"{name}.npz", development=np.array(list(development)),
                            test=np.array(list(holdout)), **development, **holdout)


def training_windows(development, horizons):
    from qlstm import make_windows

    train_x, train_y = [], []
    offsets = np.array(horizons)
    for trace in development.values():
        train_end, _, _ = chronological_splits(len(trace))
        normalized, center, scale = standardize_history(trace[:train_end], train_end)
        origins = np.arange(LOOKBACK - 1, train_end - max(horizons))
        future = (trace[origins[:, None] + offsets] - center) / scale
        observed = np.flatnonzero(np.isfinite(future).all(axis=1))
        if not observed.size:
            raise ValueError("Trace has no complete training windows.")
        selected = observed[np.linspace(0, len(observed) - 1, min(MAX_TRAIN_WINDOWS, len(observed)), dtype=int)]
        train_x.append(make_windows(normalized, LOOKBACK)[origins[selected] - LOOKBACK + 1])
        train_y.append(future[selected])
    return np.concatenate(train_x), np.concatenate(train_y)


def forecast_provider_for(models, development, holdout, horizons):
    from qlstm import predict_qlstm

    cache = {}
    for validation, cohort in ((True, development), (False, holdout)):
        for subject, trace in cohort.items():
            train, memory_end, test = chronological_splits(len(trace))
            values = trace[:test] if validation else trace
            eval_start = int(0.65 * len(trace)) if validation else test
            targets = eval_start + np.flatnonzero(np.isfinite(values[eval_start:]))
            normalized, center, scale = standardize_history(values, train)
            for seed, model in models.items():
                predictions, keys = predict_qlstm(model, normalized, LOOKBACK)
                features = np.zeros((len(values), keys.shape[-1]), dtype=float)
                features[LOOKBACK - 1:] = keys
                for j, horizon in enumerate(horizons):
                    point = np.full(len(values), np.nan)
                    point[LOOKBACK - 1 + horizon:] = predictions[:-horizon, j].astype(float) * scale + center
                    cache[subject, horizon, seed, validation] = (
                        targets, point, values - point, features, train + horizon - 1, memory_end,
                    )

    def forecast(subject, trace, horizon, seed, validation):
        return cache[subject, horizon, seed, validation]

    return forecast


def run(dataset, bundle, output, seeds, epochs, architecture="qlstm"):
    import pandas as pd
    import torch
    from threadpoolctl import threadpool_limits

    from qlstm import QLSTM, QUBITS, ClassicalLSTM, train_qlstm
    from ratl_comparison import evaluate

    torch.set_num_threads(1)
    if architecture == "qultsf":
        from functools import partial

        from qultsf import QuLTSF

        model_type = partial(QuLTSF, lookback=LOOKBACK)
    else:
        model_type = {"qlstm": QLSTM, "lstm": ClassicalLSTM}[architecture]
    retrieval_name = "Hidden-state" if architecture == "lstm" else "Quantum"
    horizons, period, horizon_column, memory, units = SPECS[dataset]
    with np.load(bundle, allow_pickle=False) as data:
        development = {name: data[name] for name in data["development"]}
        holdout = {name: data[name] for name in data["test"]}
    if set(development) & set(holdout):
        raise ValueError("Development and test participants must be disjoint.")
    output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        x, y = training_windows(development, horizons)
        batch = min(384, max(32, len(x) // 12))
        models, losses = {}, []
        for seed in seeds:
            model, history = train_qlstm(x, y, seed, epochs, batch, model_type=model_type)
            models[seed] = model
            losses.extend({"seed": seed, "epoch": i, "training_mse": loss}
                          for i, loss in enumerate(history, start=1))
            print(f"{dataset}: {architecture} seed={seed}, normalized training MSE={history[-1]:.4f}", flush=True)
        pd.DataFrame(losses).to_csv(output / "training.csv", index=False)
        provider = forecast_provider_for(models, development, holdout, horizons)
        evaluate(
            development, holdout, seeds, {}, output, horizons=horizons,
            sample_period=period, horizon_column=horizon_column, memory_size=memory,
            include_persistence=True, forecast_provider=provider, base_method=architecture.upper(),
            retrieval_name=retrieval_name,
        )
    hidden_size = QUBITS
    key_size = QUBITS
    model_metadata = {}
    if architecture == "qlstm":
        key_size = 4 * QUBITS
        model_metadata = {"qubits_per_circuit": QUBITS, "circuits_per_cell": 4}
    elif architecture == "qultsf":
        hidden_size = key_size = model.qubits
        model_metadata = {"qubits_per_circuit": model.qubits, "vqc_layers": model.layers,
                          "input_encoding": "amplitude"}
    (output / "run.json").write_text(json.dumps({
        "dataset": dataset, "development": list(development), "test": list(holdout),
        "seeds": seeds, "horizons": [step * period for step in horizons],
        "horizon_column": horizon_column, "units": units,
        "memory_labels": memory, "lookback": LOOKBACK, "epochs": epochs,
        "training_windows": len(x), "batch_size": batch, "device": "cpu",
        "architecture": architecture, "hidden_size": hidden_size, "retrieval_key_size": key_size,
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()),
        **model_metadata,
    }, indent=2) + "\n")


def report(root):
    import pandas as pd

    rows = []
    for dataset, (_, _, horizon_column, _, units) in SPECS.items():
        metrics = pd.read_csv(root / dataset / "summary.csv")
        formatted = metrics.pivot(index=["memory", horizon_column], columns="method", values="rmse_mean")
        formatted = formatted.rename(columns={
            "QLSTM": "qlstm_rmse", "Quantum Direct": "direct_rmse", "Quantum tuned": "tuned_rmse",
            "Recent mean": "recent_rmse", "Persistence": "persistence_rmse",
        })
        for variant in ("direct", "tuned"):
            formatted[f"{variant}_gain_pct"] = 100 * (
                1 - formatted[f"{variant}_rmse"] / formatted["qlstm_rmse"]
            )
        rows.append(formatted.reset_index().rename(columns={horizon_column: "horizon"}).assign(
            dataset=dataset, horizon_unit=horizon_column.split("_")[-1], error_unit=units,
        ))
    pd.concat(rows, ignore_index=True).to_csv(root / "comparison.csv", index=False)


def report_nrmse(bundles, results, output):
    import pandas as pd

    rows = []
    for dataset, (_, _, horizon_column, _, _) in SPECS.items():
        with np.load(bundles / f"{dataset}.npz", allow_pickle=False) as data:
            subjects = data["test"].tolist()
            counts, scales = {}, {}
            for subject in subjects:
                trace = data[subject]
                _, _, test_start = chronological_splits(len(trace))
                observed = trace[test_start:][np.isfinite(trace[test_start:])]
                scale = observed.std() if observed.size else 0
                if not np.isfinite(scale) or scale <= 0:
                    raise ValueError(f"{dataset}: invalid test standard deviation for {subject}.")
                counts[subject], scales[subject] = len(observed), scale

        folders = {
            "QRC": results / f"{dataset}-ratl",
            "QLSTM": results / "qlstm-ratl" / dataset,
            "QuLTSF": results / "qultsf-ratl" / dataset,
        }
        for model, folder in folders.items():
            manifest = json.loads((folder / "run.json").read_text())
            if set(manifest.get("test", manifest.get("test_records"))) != set(subjects):
                raise ValueError(f"{dataset}: {model} used a different test cohort.")
            metrics = pd.read_csv(folder / "metrics.csv", dtype={"subject": str})
            if not metrics["n_test"].eq(metrics["subject"].map(counts)).all():
                raise ValueError(f"{dataset}: {model} used different test observation counts.")
            metrics["nrmse"] = metrics["rmse"] / metrics["subject"].map(scales)
            groups = ["memory", horizon_column, "method"]
            by_subject = metrics.groupby([*groups, "subject"])["nrmse"].mean()
            means = by_subject.groupby(groups).mean().unstack("method").reset_index()
            means = means.rename(columns={
                horizon_column: "horizon", model.upper(): "base_nrmse", "Recent mean": "recent_nrmse",
                "Quantum Direct": "direct_nrmse", "Quantum tuned": "tuned_nrmse",
            })
            means["tuned_gain_pct"] = 100 * (1 - means["tuned_nrmse"] / means["base_nrmse"])
            rows.append(means.assign(dataset=dataset, model=model, horizon_unit=horizon_column.split("_")[-1]))

    columns = ["dataset", "model", "memory", "horizon", "horizon_unit", "base_nrmse",
               "recent_nrmse", "direct_nrmse", "tuned_nrmse", "tuned_gain_pct"]
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True)[columns].to_csv(output, index=False)


def compare(lstm_root, qlstm_root, output):
    import pandas as pd

    matched_settings = (
        "dataset", "development", "test", "seeds", "horizons", "horizon_column", "units",
        "memory_labels", "lookback", "epochs", "training_windows", "batch_size",
    )
    rows = []
    for dataset, (_, _, horizon_column, _, units) in SPECS.items():
        lstm_dir, qlstm_dir = lstm_root / dataset, qlstm_root / dataset
        lstm_run, qlstm_run = [json.loads((path / "run.json").read_text()) for path in (lstm_dir, qlstm_dir)]
        for setting in matched_settings:
            if lstm_run[setting] != qlstm_run[setting]:
                raise ValueError(f"{dataset}: unmatched {setting}.")

        group = ["memory", horizon_column]
        persistence = []
        summaries = []
        for path, model, retrieval in ((lstm_dir, "LSTM", "Hidden-state"), (qlstm_dir, "QLSTM", "Quantum")):
            metrics = pd.read_csv(path / "metrics.csv")
            index = [*group, "subject", "seed"]
            control = metrics.loc[metrics.method.eq("Persistence")].set_index(index).sort_index()
            persistence.append(control[["n_test", "mae", "rmse", "bias"]])
            samples = metrics.set_index(["method", *index])["n_test"]
            for name in metrics.method.unique():
                pd.testing.assert_series_equal(samples.loc[name].sort_index(), control["n_test"])
            prefix = model.lower()
            method_names = {
                model: prefix, f"{retrieval} Direct": f"{prefix}_direct",
                f"{retrieval} tuned": f"{prefix}_tuned", "Recent mean": f"{prefix}_recent",
            }
            if model == "LSTM":
                method_names["Persistence"] = "persistence"
            summary = pd.read_csv(path / "summary.csv").replace({"method": method_names})
            summaries.append(summary[summary.method.isin(method_names.values())])
        pd.testing.assert_frame_equal(*persistence, check_exact=True)

        combined = pd.concat(summaries, ignore_index=True)
        for metric in ("rmse", "mae"):
            scores = combined.pivot(index=group, columns="method", values=f"{metric}_mean")
            for prefix in ("lstm", "qlstm"):
                for variant in ("direct", "tuned", "recent"):
                    scores[f"{prefix}_{variant}_gain_pct"] = 100 * (
                        1 - scores[f"{prefix}_{variant}"] / scores[prefix]
                    )
            rows.append(scores.reset_index().rename(columns={horizon_column: "horizon"}).assign(
                dataset=dataset, horizon_unit=horizon_column.split("_")[-1], error_unit=units, metric=metric,
            ))

    comparison = pd.concat(rows, ignore_index=True)
    columns = ["dataset", "memory", "horizon", "horizon_unit", "error_unit", "metric"]
    output.parent.mkdir(parents=True, exist_ok=True)
    comparison[[*columns, *comparison.columns.difference(columns, sort=False)]].to_csv(output, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare")
    for name in ("output", "glucose", "glucose-holdout", "ptb", "bidmc", "eeg"):
        build.add_argument(f"--{name}", type=Path, required=True)
    experiment = commands.add_parser("run")
    experiment.add_argument("--dataset", choices=SPECS, required=True)
    experiment.add_argument("--bundle", type=Path, required=True)
    experiment.add_argument("--output", type=Path, required=True)
    experiment.add_argument("--model", choices=("qlstm", "lstm", "qultsf"), default="qlstm")
    experiment.add_argument("--epochs", type=int, default=12)
    experiment.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    summary = commands.add_parser("report")
    summary.add_argument("--root", type=Path, required=True)
    normalized = commands.add_parser("nrmse")
    normalized.add_argument("--bundles", type=Path, required=True)
    normalized.add_argument("--results", type=Path, default=Path("results"))
    normalized.add_argument("--output", type=Path, required=True)
    matched = commands.add_parser("compare")
    for name in ("lstm", "qlstm", "output"):
        matched.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.output, args.glucose, args.glucose_holdout, args.ptb, args.bidmc, args.eeg)
    elif args.command == "run":
        if args.epochs < 1 or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
            parser.error("Provide positive epochs and distinct nonnegative seeds.")
        run(args.dataset, args.bundle, args.output, args.seeds, args.epochs, args.model)
    elif args.command == "report":
        report(args.root)
    elif args.command == "nrmse":
        report_nrmse(args.bundles, args.results, args.output)
    else:
        compare(args.lstm, args.qlstm, args.output)
