"""Reproducible benchmark, validation, sensitivity, and figure generation."""

import argparse
import importlib.metadata
import json
import platform
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from classical_reservoir import EchoStateNetwork, residual_windows
from config import LEVELS, ESNConfig, IntervalConfig, QuantumConfig
from conformal_prediction import evaluate_intervals
from datasets import REAL, SYNTHETIC, chronological_splits, load_series
from forecasting import point_forecasts
from metrics import interval_metrics, paired_tests
from quantum_reservoir import QuantumReservoir, input_memory_negativity
from similarity import similarity_scores


def validation_candidates(method, config):
    if method == "NexCP":
        return [replace(config, decay_rate=value) for value in (0.999, 0.99, 0.95, 0.90)]
    if method == "SPCI":
        return [replace(config, spci_min_leaf=value) for value in (5, 10, 20, 30)]
    return [replace(config, temperature=value) for value in (0.05, 0.1, 0.25, 1.0)]


def benchmark(seed, frame, args, horizon, records, details, selection, similarities):
    values, regimes = frame["value"].to_numpy(), frame["regime"].to_numpy()
    train_end, val_end, cal_end = chronological_splits(len(values))
    if horizon >= (val_end - train_end) // 2:
        raise ValueError("Horizon is too long for the available chronological validation block.")
    point, residuals, inputs, forecast_seconds = point_forecasts(
        values, train_end, horizon, seed, args.forecaster, device=args.device
    )
    observed = np.isfinite(residuals)
    val_start = (train_end + val_end) // 2
    val = np.flatnonzero(observed & (np.arange(len(values)) >= val_start)
                        & (np.arange(len(values)) < val_end))[-160:]
    test = np.flatnonzero(observed & (np.arange(len(values)) >= cal_end))
    if not val.size or not test.size:
        raise ValueError("Validation and test each require observed outcomes.")
    base_quantum = QuantumConfig()
    base_rescp = IntervalConfig(window=args.window)
    base_esn = ESNConfig()
    identifiers = {"dataset": args.dataset, "seed": seed, "horizon": horizon}

    def save_run(method, config, states=None, *, prep_seconds=0.0, quantum=None,
                 esn=None, negativity=None, features=0, scenario="main", tune=False,
                 interval_method=None):
        estimator = method if interval_method is None else interval_method
        if tune:
            best = None
            for candidate in validation_candidates(method, config):
                bounds, ess, _, _ = evaluate_intervals(
                    residuals, point, val, horizon, train_end, (0.9,), estimator, candidate,
                    seed, states, args.refit_every,
                )
                score, _ = interval_metrics(values[val], point[val], bounds[:, 0], 0.9, ess)
                selection.append({
                    **identifiers, "method": method, "scenario": scenario,
                    "temperature": candidate.temperature, "decay_rate": candidate.decay_rate,
                    "spci_min_leaf": candidate.spci_min_leaf if method == "SPCI" else None,
                    "validation_winkler": score["winkler"],
                })
                if best is None or score["winkler"] < best[0]:
                    best = (score["winkler"], candidate)
            config = best[1]

        bounds, ess, used, seconds = evaluate_intervals(
            residuals, point, test, horizon, val_end, LEVELS, estimator, config, seed,
            states, args.refit_every,
        )
        for j, coverage in enumerate(LEVELS):
            metrics, series = interval_metrics(values[test], point[test], bounds[:, j], coverage, ess)
            settings = {
                "features": features, "window": config.window, "temperature": config.temperature,
                "similarity": config.similarity if states is not None else None,
                "decay": config.decay, "decay_rate": config.decay_rate,
                "quantiles": config.quantiles, "asymmetric": config.asymmetric,
                "spci_min_leaf": config.spci_min_leaf if method == "SPCI" else None,
                "quantum_qubits": None, "quantum_virtual_nodes": None,
                "quantum_observables": None, "quantum_correlations": None,
                "quantum_coupling": None, "quantum_evolution_time": None,
                "quantum_encoding": None,
            }
            if quantum is not None:
                settings.update({f"quantum_{k}": v for k, v in asdict(quantum).items()})
            if esn is not None:
                settings.update({f"esn_{k}": v for k, v in asdict(esn).items()})
            records.append({
                **identifiers, "scenario": scenario, "method": method, "nominal": coverage,
                **metrics, **settings, "n_test": len(test), "mean_calibration_count": used.mean(),
                "forecast_seconds": forecast_seconds, "representation_seconds": prep_seconds,
                "interval_seconds": seconds, "total_cp_seconds": prep_seconds + seconds,
                "representation_bytes": 0 if states is None else states.nbytes,
                "mean_input_memory_negativity": None if negativity is None else negativity.mean(),
                "fraction_nonzero_negativity": None if negativity is None else (negativity > 1e-9).mean(),
            })
            if scenario == "main":
                details.append(pd.DataFrame({
                    **identifiers, "method": method, "nominal": coverage, "target": test,
                    "origin": test - horizon, "regime": regimes[test],
                    "observed": values[test], "prediction": point[test],
                    "lower": bounds[:, j, 0], "upper": bounds[:, j, 1],
                    "ess": ess, "calibration_count": used, **series,
                }))

    def esn_representation(config):
        start = perf_counter()
        states = EchoStateNetwork(config, seed).transform(inputs)
        return states, perf_counter() - start

    def quantum_representation(config, with_density=False):
        start = perf_counter()
        reservoir = QuantumReservoir(config, seed, args.device)
        features, density = reservoir.transform(inputs, store_density=with_density)
        return features, density, perf_counter() - start

    if args.suite == "qrc-comparison":
        uniform = replace(base_rescp, quantiles="rank", decay="none", asymmetric=False)
        for name, model in (("GRU", "gru"), ("QRC", "qrc")):
            if model != args.forecaster:
                point, residuals, inputs, forecast_seconds = point_forecasts(
                    values, train_end, horizon, seed, model, device=args.device
                )
            save_run(f"{name} + SCP", replace(uniform, window=None), interval_method="SCP")
            save_run(f"{name} + Rolling SCP", uniform, interval_method="Rolling SCP")
            states, _, seconds = quantum_representation(base_quantum)
            save_run(f"{name} + QResCP", base_rescp, states, prep_seconds=seconds,
                     quantum=base_quantum, features=states.shape[1])

    if args.suite in {"main", "all"}:
        save_run("SCP", replace(base_rescp, window=None, quantiles="rank", decay="none",
                                asymmetric=False))
        save_run("NexCP", replace(base_rescp, window=None, quantiles="rank",
                                  decay="exponential", asymmetric=False), tune=True)
        save_run("SPCI", replace(base_rescp, window=100, quantiles="direct", decay="none"),
                 features=10, tune=True)
        classical, cp_seconds = esn_representation(base_esn)
        save_run("ResCP", base_rescp, classical, prep_seconds=cp_seconds, esn=base_esn,
                 features=base_esn.features)
        features, density, q_seconds = quantum_representation(base_quantum, with_density=True)
        negativity = input_memory_negativity(density[cal_end:])
        feature_count = features.shape[1]
        matched_esn = replace(base_esn, features=feature_count)
        matched, seconds = esn_representation(matched_esn)
        save_run("ResCP matched ESN", base_rescp, matched, prep_seconds=seconds,
                 esn=matched_esn, features=feature_count)
        start = perf_counter()
        windows = residual_windows(inputs, feature_count)
        save_run("Residual window", base_rescp, windows, prep_seconds=perf_counter() - start,
                 features=feature_count)
        save_run("QResCP observables", base_rescp, features, prep_seconds=q_seconds,
                 quantum=base_quantum, negativity=negativity, features=feature_count)
        for kernel, name in (("hs", "QResCP Hilbert-Schmidt"), ("fidelity", "QResCP fidelity")):
            save_run(name, replace(base_rescp, similarity=kernel), density,
                     prep_seconds=q_seconds, quantum=base_quantum,
                     negativity=negativity, features=density.shape[1] ** 2, tune=True)

        if seed == args.seeds[0] and horizon == args.horizons[0]:
            chosen = np.unique(np.linspace(val_end, len(values) - 1, 80, dtype=int))
            for name, state, kernel in (
                ("ResCP cosine", classical, "cosine"),
                ("QResCP cosine", features, "cosine"),
                ("QResCP Hilbert-Schmidt", density, "hs"),
                ("QResCP fidelity", density, "fidelity"),
            ):
                heatmap = np.array([similarity_scores(state[t], state[chosen], kernel)
                                    for t in chosen])
                similarities.append((name, chosen, heatmap))

    if args.suite in {"sensitivity", "all"}:
        for qconfig, tag in [(replace(base_quantum, qubits=n), f"qubits={n}") for n in range(2, 7)]:
            states, density, seconds = quantum_representation(qconfig, with_density=True)
            negativity = input_memory_negativity(density[cal_end:])
            save_run("QResCP observables", base_rescp, states, prep_seconds=seconds,
                     quantum=qconfig, negativity=negativity, features=states.shape[1], scenario=tag)
            esn = replace(base_esn, features=states.shape[1])
            classic, seconds = esn_representation(esn)
            save_run("ResCP matched ESN", base_rescp, classic, prep_seconds=seconds, esn=esn,
                     features=esn.features, scenario=tag)

        for parameter, alternatives in {
            "virtual_nodes": (1, 4), "coupling": (0.0, 0.5, 2.0),
            "evolution_time": (0.25, 2.0), "encoding": ("rotation", "mixed", "phase"),
            "observables": ("XYZ",), "correlations": (True,),
        }.items():
            for alternative in alternatives:
                qconfig = replace(base_quantum, **{parameter: alternative})
                states, density, seconds = quantum_representation(qconfig, with_density=True)
                save_run("QResCP observables", base_rescp, states, prep_seconds=seconds,
                         quantum=qconfig, features=states.shape[1],
                         negativity=input_memory_negativity(density[cal_end:]),
                         scenario=f"{parameter}={alternative}")

        states, _, seconds = quantum_representation(base_quantum)
        for parameter, alternatives in {
            "temperature": (0.05, 0.25, 1.0), "window": (100, None),
            "similarity": ("dot", "rbf"), "quantiles": ("direct",),
            "asymmetric": (False,), "decay": ("none", "inverse_age"),
        }.items():
            for alternative in alternatives:
                config = replace(base_rescp, **{parameter: alternative})
                save_run("QResCP observables", config, states, prep_seconds=seconds,
                         quantum=base_quantum, features=states.shape[1],
                         scenario=f"{parameter}={alternative}")

        for count in (16, 64, 128):
            esn = replace(base_esn, features=count)
            classical, seconds = esn_representation(esn)
            save_run("ResCP", base_rescp, classical, prep_seconds=seconds, esn=esn,
                     features=count, scenario=f"esn_features={count}")

    if args.suite in {"ablation", "all", "sensitivity"}:
        classical, seconds = esn_representation(base_esn)
        for tag, config in {
            "ablation-full": base_rescp,
            "ablation-no-decay": replace(base_rescp, decay="none"),
            "ablation-no-window": replace(base_rescp, window=None),
            "ablation-neither": replace(base_rescp, decay="none", window=None),
        }.items():
            save_run("ResCP", config, classical, prep_seconds=seconds, esn=base_esn,
                     features=base_esn.features, scenario=tag)

    if args.suite == "ablation":
        reservoir = QuantumReservoir(base_quantum, seed, args.device)
        start = perf_counter()
        states, density = reservoir.transform(inputs, store_density=True)
        save_run("QResCP coherent", base_rescp, states,
                 prep_seconds=perf_counter() - start, quantum=base_quantum,
                 negativity=input_memory_negativity(density[cal_end:]),
                 features=states.shape[1], scenario="coherence")
        start = perf_counter()
        states = reservoir.transform_dephased(inputs)
        save_run("QResCP dephased", base_rescp, states,
                 prep_seconds=perf_counter() - start, quantum=base_quantum,
                 negativity=np.zeros(len(test)), features=states.shape[1],
                 scenario="coherence")

    return {"train_end": train_end, "validation_end": val_end, "calibration_end": cal_end}


def make_figures(rows, details, similarities, directory, horizon):
    def save(fig, name):
        for extension in ("png", "pdf"):
            fig.savefig(directory / f"{name}.{extension}", dpi=180, bbox_inches="tight")
        plt.close(fig)

    rows = rows[rows["horizon"] == horizon]
    main = rows[rows["scenario"] == "main"]
    if not main.empty:
        groups = main.groupby(["method", "nominal"], sort=False)
        averaged = groups[["coverage", "mean_width", "winkler", "total_cp_seconds"]].mean()
        for metric, xmetric, xlabel, ylabel, filename in [
            ("coverage", "nominal", "Nominal coverage", "Empirical coverage", "calibration"),
            ("mean_width", "coverage", "Empirical coverage", "Mean interval width", "width_coverage"),
        ]:
            fig, ax = plt.subplots(figsize=(7.6, 4.3))
            if metric == "coverage":
                ax.plot([0.76, 0.98], [0.76, 0.98], ls="--", lw=1, color="0.4")
            for name, curve in averaged.reset_index().groupby("method", sort=False):
                dashes = "--" if "QResCP" in name else "-"
                ax.plot(curve[xmetric], curve[metric], marker="o", ms=4, ls=dashes, label=name)
            ax.set(xlabel=xlabel, ylabel=ylabel)
            ax.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
            save(fig, filename)

        for metric, label, filename in [
            ("winkler", "Mean Winkler score", "winkler"),
            ("total_cp_seconds", "Wall time (s) per run", "runtime"),
        ]:
            score = main[main["nominal"] == 0.90].groupby("method", sort=False)[metric]
            fig, ax = plt.subplots(figsize=(7.0, 4.0))
            ax.barh(score.mean().index, score.mean(), xerr=score.std().fillna(0), alpha=0.8)
            if metric == "total_cp_seconds":
                ax.set_xscale("log")
            ax.set_xlabel(label)
            save(fig, filename)

        sample = details[(details["seed"] == rows["seed"].iloc[0]) & (details["horizon"] == horizon)
                         & (details["nominal"] == 0.9)]
        names = (("ResCP", "QResCP observables") if "ResCP" in sample["method"].values
                 else ("QRC + Rolling SCP", "QRC + QResCP"))
        fig, axes = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True)
        reference = sample[sample["method"] == names[0]]
        changes = reference.loc[reference["regime"].diff().fillna(0) != 0, "target"]
        center = int(changes.iloc[0]) if len(changes) else int(reference["target"].iloc[0]) + 60
        for ax, name in zip(axes, names):
            subset = sample[(sample["method"] == name) & sample["target"].between(center - 60, center + 60)]
            ax.fill_between(subset["target"], subset["lower"], subset["upper"],
                            color="#4997be", alpha=0.27, label="90% interval")
            ax.plot(subset["target"], subset["observed"], lw=0.9, color="0.18", label="Observed")
            ax.plot(subset["target"], subset["prediction"], lw=0.9, color="#b54b29", label="Point forecast")
            ax.set_ylabel(name)
        axes[0].legend(ncols=3, fontsize=8, loc="upper right")
        axes[-1].set_xlabel("Verification time")
        save(fig, "forecast_intervals")

        fig, ax = plt.subplots(figsize=(9, 4))
        for name, subset in sample.groupby("method", sort=False):
            ax.plot(subset["target"], subset["local_coverage"], lw=0.85, label=name)
        for change in changes:
            ax.axvline(change, color="0.5", lw=0.8, ls=":")
        ax.axhline(0.90, color="0.15", lw=0.75, ls="--")
        ax.set(xlabel="Verification time", ylabel="Trailing empirical coverage")
        ax.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
        save(fig, "local_coverage")

    if similarities:
        fig, axes = plt.subplots(2, 2, figsize=(8.3, 7.0), layout="constrained")
        for ax, (name, indices, matrix) in zip(axes.ravel(), similarities):
            image = ax.imshow(matrix, origin="lower", interpolation="none",
                              extent=(indices[0], indices[-1], indices[0], indices[-1]),
                              vmin=-1 if "cosine" in name else 0, vmax=1, cmap="viridis")
            ax.set(title=name, xlabel="Reference origin", ylabel="Query origin")
            fig.colorbar(image, ax=ax, shrink=0.8)
        save(fig, "state_similarity")

    qubits = rows[rows["scenario"].str.startswith("qubits=") & np.isclose(rows["nominal"], 0.90)]
    if not qubits.empty:
        fig, ax = plt.subplots(figsize=(7, 4))
        for method, group in qubits.groupby("method", sort=False):
            curve = group.assign(qubits=group["scenario"].str.split("=").str[1].astype(int))
            cover = curve.groupby("qubits")["coverage"]
            ax.errorbar(cover.mean().index, cover.mean(), yerr=cover.std().fillna(0),
                        marker="o", capsize=3, label=method)
        ax.axhline(0.90, color="0.35", ls="--", lw=1)
        ax.set(xlabel="Qubits (matched ESN dimension = 2 × qubits)", ylabel="Empirical coverage")
        ax.set_xticks(range(2, 7))
        ax.legend()
        save(fig, "coverage_by_qubits")


def run(args):
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    figures = destination / "figures"
    figures.mkdir(exist_ok=True)
    records, details, selection, similarities = [], [], [], []
    with threadpool_limits(limits=1):
        for seed in args.seeds:
            frame = load_series(args.dataset, args.length, seed, args.csv, args.column, args.time_column)
            for horizon in args.horizons:
                splits = benchmark(seed, frame, args, horizon, records, details, selection, similarities)
                print(f"{args.dataset}: seed={seed} horizon={horizon} finished", flush=True)

    rows = pd.DataFrame(records)
    rows.to_csv(destination / "metrics.csv", index=False)
    keys = ["dataset", "horizon", "scenario", "method", "nominal"]
    numeric = ["coverage", "coverage_gap_pp", "mean_width", "winkler", "mae", "rmse", "mean_ess",
               "total_cp_seconds", "representation_bytes", "mean_input_memory_negativity"]
    grouped = rows.groupby(keys)[numeric].agg(["mean", "std"])
    grouped.columns = ["_".join(column) for column in grouped.columns]
    grouped.reset_index().to_csv(destination / "summary.csv", index=False)
    pd.DataFrame(selection, columns=[
        "dataset", "seed", "horizon", "method", "scenario", "temperature", "decay_rate",
        "spci_min_leaf", "validation_winkler"
    ]).to_csv(destination / "validation.csv", index=False)
    detail = pd.concat(details, ignore_index=True) if details else pd.DataFrame()
    if not detail.empty:
        detail.to_csv(destination / "intervals.csv.gz", index=False)
        by_regime = detail.groupby([*keys[:2], "seed", "method", "nominal", "regime"]).agg(
            coverage=("covered", "mean"), mean_width=("width", "mean"),
            winkler=("winkler", "mean"), n=("target", "size")
        )
        by_regime.reset_index().to_csv(destination / "regimes.csv", index=False)
    comparisons = [("QResCP coherent", "QResCP dephased")] + [(quantum, baseline) for quantum in (
        "QResCP observables", "QResCP Hilbert-Schmidt", "QResCP fidelity"
    ) for baseline in ("ResCP", "Residual window", "ResCP matched ESN")]
    if args.suite == "qrc-comparison":
        comparisons = [
            (f"{model} + QResCP", f"{model} + {baseline}")
            for model in ("GRU", "QRC") for baseline in ("Rolling SCP", "SCP")
        ]
    if args.dataset in SYNTHETIC:
        paired_tests(rows, comparisons, ["dataset", "horizon", "scenario", "nominal"]).to_csv(
            destination / "paired_tests.csv", index=False
        )
    for name, indices, matrix in similarities:
        pd.DataFrame(matrix, index=indices, columns=indices).rename_axis("origin").to_csv(
            destination / f"similarity_{name.lower().replace(' ', '_')}.csv"
        )
    make_figures(rows, detail, similarities, figures, args.horizons[0])
    versions = {}
    for name in ("numpy", "scipy", "pandas", "matplotlib", "scikit-learn", "torch"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    (destination / "run.json").write_text(json.dumps({
        **vars(args), **splits, "n_series": len(frame), "levels": LEVELS,
        "versions": versions, "platform": platform.platform(), "python": platform.python_version(),
        "threads_per_blas_pool": 1,
    }, indent=2) + "\n")
    return rows


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SYNTHETIC + REAL, default="paper-ar")
    parser.add_argument("--length", type=int, default=10000)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33, 44, 55])
    parser.add_argument("--horizons", nargs="+", type=int, default=[1])
    parser.add_argument("--forecaster", choices=("gru", "ridge"), default="gru")
    parser.add_argument("--window", type=int, default=300)
    parser.add_argument("--refit-every", type=int, default=25)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--suite", choices=("main", "sensitivity", "ablation", "all", "qrc-comparison"),
                        default="main")
    parser.add_argument("--csv")
    parser.add_argument("--column")
    parser.add_argument("--time-column")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    if args.suite == "qrc-comparison" and args.forecaster != "gru":
        parser.error("The QRC comparison includes the GRU reference forecaster.")
    if args.output is None:
        folder = args.dataset if args.suite == "main" else f"{args.dataset}-{args.suite}"
        args.output = str(Path("results") / folder)
    if (args.length < 200 or args.window < 1 or args.refit_every < 1
            or min(args.seeds) < 0 or min(args.horizons) < 1
            or max(args.horizons) >= args.length // 20
            or len(set(args.seeds)) != len(args.seeds)
            or len(set(args.horizons)) != len(args.horizons)):
        parser.error("Require length >= 200, positive window and refit interval, and distinct nonnegative seeds and positive horizons below 5% of the length.")
    return args


if __name__ == "__main__":
    run(parse_args())
