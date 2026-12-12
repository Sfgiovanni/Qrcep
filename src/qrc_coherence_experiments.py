"""Measure how QRC memory and dephasing affect causal residual retrieval."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from datasets import SYNTHETIC, chronological_splits, generate_series
from forecasting import point_forecasts, standardize_history
from qlstm import make_windows
from qlstm_experiments import LOOKBACK, SPECS
from quantum_reservoir import QuantumReservoir
from ratl_comparison import TEMPERATURES
from similarity_experiments import (
    neighbor_order,
    neighborhoods,
    pair_indices,
    prepare_benchmark,
    ranked_corrections,
    select,
    state_scores,
    vector_scores,
    write_results,
)

COHERENT = "coherent_state"
FIDELITY_KEYS = (COHERENT, "input_only", "memory_only", "diagonal_memory",
                 "dephased_dynamics_memory", "dephased_state")
NEIGHBOR_K = 32


@dataclass
class ReservoirStates:
    injection: np.ndarray
    memory: np.ndarray
    diagonal_memory: np.ndarray
    dephased_memory: np.ndarray
    dephased_state: np.ndarray
    observables: np.ndarray


@dataclass
class Case:
    values: np.ndarray
    residuals: dict
    windows: np.ndarray
    states: dict
    regime: np.ndarray | None


def reservoir_states(reservoir, normalized):
    observables, density = reservoir.transform(normalized, store_density=True)
    _, population = reservoir.transform_dephased(normalized, store_populations=True)
    dimension = reservoir.dimension // 2
    initial = np.zeros((1, dimension, dimension), dtype=complex)
    initial[0, 0, 0] = 1
    # The memory presented at time t is the partial trace at time t-1.
    previous = density[:-1].reshape(-1, 2, dimension, 2, dimension)
    memory = np.concatenate((initial, np.trace(previous, axis1=1, axis2=3)))
    diagonal = np.diagonal(memory, axis1=1, axis2=2).real
    dephased = population[:-1].reshape(-1, 2, dimension).sum(axis=1)
    dephased = np.concatenate((diagonal[:1], dephased))
    injection = np.array([reservoir.encode(value) for value in normalized])
    return ReservoirStates(injection, memory, diagonal, dephased, population, observables)


def make_case(values, horizons, seed, readouts, regime=None):
    train, _, _ = chronological_splits(len(values))
    normalized, _, _ = standardize_history(values, train)
    windows = np.pad(make_windows(normalized, LOOKBACK), ((LOOKBACK - 1, 0), (0, 0)))
    configurations = dict.fromkeys(config for config, _ in readouts.values())
    states = {config: reservoir_states(QuantumReservoir(config, seed), normalized)
              for config in configurations}
    residuals = {}
    for horizon in horizons:
        config, alpha = readouts[horizon]
        _, residual, _, _ = point_forecasts(values, train, horizon, seed, "qrc",
                                             quantum_config=config, ridge_alpha=alpha,
                                             quantum_features=states[config].observables)
        residuals[horizon] = residual[:, None]
    return Case(values, residuals, windows, states, regime)


def real_cases(development, holdout, horizons, seeds, readouts, _epochs):
    def cases(cohort):
        for index, (subject, values) in enumerate(cohort.items()):
            for seed in seeds:
                yield subject, seed, make_case(values, horizons, seed, readouts)
            if (index + 1) % 8 == 0:
                print(f"Processed {index + 1}/{len(cohort)} records", flush=True)
    return cases(development), cases(holdout)


def synthetic_cases(dataset, length, horizons, seeds, readouts, _epochs):
    cases = []
    for seed in seeds:
        frame = generate_series(dataset, length, seed)
        regime = frame["regime"].to_numpy()
        case = make_case(frame["value"].to_numpy(), horizons, seed, readouts,
                         regime if np.any(regime != regime[0]) else None)
        cases.append((str(seed), seed, case))
    return cases, cases


def qubit_fidelity(states, origins, histories):
    # For 2x2 density matrices F = Tr(rho sigma) + 2 sqrt(det(rho) det(sigma)).
    determinants = np.sqrt(np.maximum(np.linalg.det(states).real, 0))
    overlap = np.einsum("pij,pji->p", states[origins], states[histories]).real
    return np.clip(overlap + 2 * determinants[origins] * determinants[histories], 0, 1)


def diagonal_fidelity(populations, origins, histories):
    roots = np.sqrt(np.maximum(populations, 0))
    overlap = np.einsum("ij,ij->i", roots[origins], roots[histories])
    return np.clip(overlap**2, 0, 1)


def fidelity_scores(states, origins, histories):
    incoming = qubit_fidelity(states.injection, origins, histories)
    coherent_memory = state_scores(states.memory, origins, histories, "density")
    # The common final unitary cancels under fidelity; the replacement state
    # is a product, so the input and memory contributions multiply exactly.
    return {
        COHERENT: incoming * coherent_memory,
        "input_only": incoming,
        "memory_only": coherent_memory,
        "diagonal_memory": incoming * diagonal_fidelity(states.diagonal_memory, origins, histories),
        "dephased_dynamics_memory": incoming * diagonal_fidelity(states.dephased_memory, origins, histories),
        "dephased_state": diagonal_fidelity(states.dephased_state, origins, histories),
    }


def retrieval_batches(case, horizons, readouts, memory_size, validation):
    batches = {(h, m): batch for h, m, batch in neighborhoods(case.values, horizons, memory_size, validation)}
    for config, states in case.states.items():
        group = {key: batch for key, batch in batches.items() if readouts[key[0]][0] == config}
        origins, histories, indices = pair_indices(group, len(case.values))
        kernels = fidelity_scores(states, origins, histories)
        kernels["window_rbf"] = vector_scores(case.windows, origins, histories)["rbf"]
        for (h, m), batch in group.items():
            pair = indices[h, m]
            scores = {name: kernel[pair] for name, kernel in kernels.items()}
            scores["recent"] = np.zeros(batch.labels.shape)
            yield h, m, batch, scores


def correction_settings(representation):
    if representation == "recent":
        return "recency", (1.,)
    return ("rbf" if representation == "window_rbf" else "fidelity"), TEMPERATURES


def corrections(case, horizons, readouts, memory_size, validation):
    for h, m, batch, scores in retrieval_batches(case, horizons, readouts, memory_size, validation):
        for name, kernel in scores.items():
            similarity, temperatures = correction_settings(name)
            delta = ranked_corrections(batch, case.residuals[h], kernel, temperatures)
            yield (h, m, name, similarity), batch.targets, delta


def neighbor_metrics(case, horizon, batch, order, reference, scale):
    top = order[:, :NEIGHBOR_K]
    valid = np.take_along_axis(batch.valid, top, axis=1)
    count = valid.sum(axis=1)
    common = np.take_along_axis(reference, top, axis=1) & valid
    overlap = np.divide(common.sum(axis=1), count, out=np.full(len(count), np.nan), where=count > 0)
    labels = np.take_along_axis(batch.labels, top, axis=1)
    differences = case.residuals[horizon][labels, 0] - case.residuals[horizon][batch.targets, 0, None]
    donor_nrmse = np.sqrt(np.mean(differences[valid]**2)) / scale
    ages = batch.origins[:, None] - (labels - horizon)
    regime_match = (np.mean((case.regime[batch.origins, None] == case.regime[labels - horizon])[valid])
                    if case.regime is not None else np.nan)
    return {"overlap_at_32": np.nanmean(overlap), "donor_nrmse": donor_nrmse,
            "mean_neighbor_age": ages[valid].mean(), "same_regime_fraction": regime_match}


def score(cases, horizons, readouts, memory_size, choices):
    rows, diagnostics = [], []
    for subject, seed, case in cases:
        _, _, start = chronological_splits(len(case.values))
        observed = case.values[start:][np.isfinite(case.values[start:])]
        scale = observed.std()
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"Invalid observed test scale for {subject}.")
        for h, m, batch, scores in retrieval_batches(case, horizons, readouts, memory_size, False):
            residuals = case.residuals[h]
            base = residuals[batch.targets, 0]
            info = {"subject": subject, "seed": seed, "model": "QRC", "horizon": h,
                    "memory": m, "n_test": len(batch.targets)}
            rmse = np.sqrt(np.mean(base**2))
            rows.append({**info, "representation": "none", "similarity": "none", "settings": "baseline",
                         "rmse": rmse, "nrmse": rmse / scale})

            reference_order = neighbor_order(batch, scores[COHERENT])
            top = reference_order[:, :NEIGHBOR_K]
            reference = np.zeros(batch.labels.shape, dtype=bool)
            np.put_along_axis(reference, top, np.take_along_axis(batch.valid, top, axis=1), axis=1)
            reference_choice = choices[h, m, COHERENT, "fidelity", 0]
            for name, kernel in scores.items():
                order = reference_order if name == COHERENT else neighbor_order(batch, kernel)
                similarity, temperatures = correction_settings(name)
                delta = ranked_corrections(batch, residuals, kernel, temperatures, order=order)
                chosen = {"tuned": choices[h, m, name, similarity, 0]}
                if name in FIDELITY_KEYS:
                    chosen["matched"] = reference_choice
                for settings, (gain, neighbors, temperature) in chosen.items():
                    errors = base - gain * delta[:, neighbors, temperature, 0]
                    rmse = np.sqrt(np.mean(errors**2))
                    rows.append({**info, "representation": name, "similarity": similarity,
                                 "settings": settings, "rmse": rmse, "nrmse": rmse / scale})
                diagnostics.append({**info, "representation": name,
                                    **neighbor_metrics(case, h, batch, order, reference, scale)})
    return pd.DataFrame(rows), pd.DataFrame(diagnostics)


def run(dataset, bundles, output):
    benchmark = prepare_benchmark(dataset, bundles, None, real_provider=real_cases,
                                  synthetic_provider=synthetic_cases)
    settings = (benchmark.horizons, benchmark.readouts, benchmark.memory_size)
    print(f"Selecting correction settings on {dataset}", flush=True)
    choices, selection = select(benchmark.validation, *settings, correction_provider=corrections, models=("QRC",))
    print(f"Scoring held-out forecasts on {dataset}", flush=True)
    metrics, neighbors = score(benchmark.holdout, *settings, choices)
    benchmark.metadata.pop("epochs")
    benchmark.metadata["neighbor_k"] = NEIGHBOR_K
    benchmark.metadata["matched_reference"] = COHERENT
    write_results(output, benchmark, selection, metrics, extra_groups=("settings",))
    neighbors["horizon"] *= benchmark.period
    neighbors["horizon_unit"] = benchmark.unit
    neighbors.assign(dataset=dataset).to_csv(output / "neighbors.csv", index=False)


def paired_intervals(results):
    rng = np.random.default_rng(2026)
    matched = results[results.settings.eq("matched")]
    index = ["dataset", "memory", "subject", "seed", "horizon"]
    scores = matched.pivot(index=index, columns="representation", values="nrmse")
    contrasts = [(name, COHERENT) for name in FIDELITY_KEYS if name != COHERENT]
    contrasts.append(("dephased_dynamics_memory", "diagonal_memory"))
    differences = pd.DataFrame({(name, reference): scores[name] - scores[reference]
                                for name, reference in contrasts})
    per_subject = differences.groupby(["dataset", "memory", "subject"]).mean()
    rows = []
    for memory in per_subject.index.get_level_values("memory").unique():
        within = per_subject.xs(memory, level="memory")
        draws, observed = {}, {}
        for dataset, group in within.groupby(level="dataset"):
            data = group.to_numpy()
            sampled = rng.integers(len(data), size=(4000, len(data)))
            draws[dataset] = data[sampled].mean(axis=1)
            observed[dataset] = data.mean(axis=0)
        scopes = {dataset: [dataset] for dataset in draws}
        scopes.update({"all": list(draws), "real": list(SPECS), "synthetic": list(SYNTHETIC)})
        for scope, datasets in scopes.items():
            mean = np.mean([observed[dataset] for dataset in datasets], axis=0)
            sample = np.mean([draws[dataset] for dataset in datasets], axis=0)
            low, high = np.quantile(sample, [0.025, 0.975], axis=0)
            for (method, reference), effect, lower, upper in zip(contrasts, mean, low, high):
                rows.append({"scope": scope, "memory": memory, "representation": method,
                             "reference": reference, "delta_nrmse": effect, "ci95_lower": lower, "ci95_upper": upper})
    return pd.DataFrame(rows)


def plot_ablation(comparison, neighbors, output):
    import matplotlib.pyplot as plt

    methods = {"input_only": "Só entrada", "memory_only": "Só memória",
               "diagonal_memory": "Diagonal da memória coerente",
               "dephased_dynamics_memory": "Memória da dinâmica desfasada",
               "dephased_state": "Estado com desfasamento completo"}
    datasets = (*SPECS, *SYNTHETIC)
    labels = ("Glicose", "PTB-XL", "BIDMC", "CHB-MIT", "AR", "AR hetero.",
              "Mackey–Glass", "Lorenz", "Regime-scale")
    matched = comparison.query("memory == 'online' and settings == 'matched'")
    means = matched.groupby(["representation", "dataset"])["nrmse"].mean().unstack()
    change = means.subtract(means.loc[COHERENT], axis=1).reindex(index=methods, columns=datasets)
    overlap = neighbors.query("memory == 'online'").groupby(["representation", "dataset"])["overlap_at_32"]
    overlap = 100 * overlap.mean().unstack().reindex(index=methods, columns=datasets)
    limit = max(float(np.quantile(np.abs(change.to_numpy()), 0.95)), 1e-6)
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.2), layout="constrained")
    panels = ((change, "Diferença de NRMSE frente ao estado coerente", "RdBu_r", -limit, limit, 3),
              (overlap, "Vizinhos em comum entre os 32 primeiros (%)", "Blues", 0, 100, 0))
    for ax, (data, title, cmap, low, high, digits) in zip(axes, panels):
        matrix = data.to_numpy()
        image = ax.imshow(matrix, cmap=cmap, vmin=low, vmax=high, aspect="auto")
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_xticks(range(len(datasets)), labels, fontsize=9)
        ax.set_yticks(range(len(methods)), methods.values(), fontsize=9)
        ax.tick_params(length=0)
        ax.axvline(3.5, color="white", linewidth=2)
        for (i, j), value in np.ndenumerate(matrix):
            dark_cell = abs(value) > 0.60 * limit if digits else value > 58
            text_color = "white" if dark_cell else "#21262d"
            label = f"{value:+.{digits}f}" if digits and round(value, digits) != 0 else f"{abs(value):.{digits}f}"
            ax.text(j, i, label.replace(".", ","), ha="center", va="center", fontsize=8, color=text_color)
        fig.colorbar(image, ax=ax, shrink=0.83, extend="both" if digits else "neither")
    fig.suptitle("Desfasamento e memória na recuperação de resíduos do QRC · memória online", fontsize=14)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def report(root):
    datasets = (*SPECS, *SYNTHETIC)
    comparison = pd.concat([pd.read_csv(root / dataset / "summary.csv") for dataset in datasets], ignore_index=True)
    comparison.to_csv(root / "comparison.csv", index=False)
    groups = ["memory", "representation", "settings"]
    means = comparison.groupby(["dataset", *groups])["nrmse"].mean().reset_index()
    panels = [("all", means), ("real", means[means.dataset.isin(SPECS)]),
              ("synthetic", means[means.dataset.isin(SYNTHETIC)])]
    aggregate = pd.concat([frame.groupby(groups)["nrmse"].mean().reset_index().assign(scope=name)
                           for name, frame in panels], ignore_index=True)
    aggregate.to_csv(root / "aggregate.csv", index=False)
    neighbors = pd.concat([pd.read_csv(root / dataset / "neighbors.csv", dtype={"subject": str})
                           for dataset in datasets], ignore_index=True)
    keys = ["dataset", "memory", "horizon", "horizon_unit", "representation"]
    measures = ["overlap_at_32", "donor_nrmse", "mean_neighbor_age", "same_regime_fraction"]
    by_subject = neighbors.groupby([*keys, "subject"])[measures].mean()
    neighbor_summary = by_subject.groupby(keys).mean().reset_index()
    neighbor_summary.to_csv(root / "neighbor_summary.csv", index=False)
    detailed = pd.concat([pd.read_csv(root / dataset / "metrics.csv", dtype={"subject": str}).assign(dataset=dataset)
                          for dataset in datasets], ignore_index=True)
    paired_intervals(detailed).to_csv(root / "paired_intervals.csv", index=False)
    plot_ablation(comparison, neighbor_summary, root / "ablation.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--dataset", choices=(*SPECS, *SYNTHETIC))
    actions.add_argument("--report", type=Path)
    parser.add_argument("--bundles", type=Path, default=Path("/tmp/qlstm-cohorts"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.report:
        report(args.report)
    elif args.output is None:
        parser.error("A dataset run requires --output.")
    else:
        with threadpool_limits(limits=1):
            run(args.dataset, args.bundles, args.output)


if __name__ == "__main__":
    main()
