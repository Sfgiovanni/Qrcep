"""Attribute changes in residual retrieval to input encoding and circuit dynamics."""

import argparse
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from datasets import SYNTHETIC, chronological_splits, generate_series
from forecasting import point_forecasts, standardize_history
from qlstm import make_windows, train_qlstm
from qlstm_experiments import LOOKBACK, SPECS, training_windows
from qrc_coherence_experiments import NEIGHBOR_K, diagonal_fidelity, qubit_fidelity
from quantum_reservoir import QuantumReservoir
from ratl_comparison import GAIN, NEIGHBORS, TEMPERATURES
from similarity_experiments import (
    LEARNED,
    amplitude_coordinates,
    neighbor_order,
    neighborhoods,
    pair_indices,
    prepare_benchmark,
    ranked_corrections,
    state_scores,
    vector_scores,
    write_results,
)

MODELS = ("QRC", "QLSTM", "QuLTSF")
CONTRASTS = {
    "QRC": (
        ("input_only", "state"),
        ("coherent_diagonal", "state"),
        ("dephased_history", "coherent_diagonal"),
        ("window_rbf", "state"),
        ("gru_rbf", "state"),
    ),
    "QLSTM": (
        ("encoded", "state"),
        ("input_only", "state"),
        ("no_entanglers_history", "state"),
        ("no_circuit_history", "state"),
        ("no_entanglers_z", "pauli_z"),
        ("no_circuit_z", "pauli_z"),
        ("window_rbf", "state"),
        ("gru_rbf", "state"),
    ),
    "QuLTSF": (
        ("encoded", "state"),
        ("raw_cosine_squared", "state"),
        ("encoded_z", "pauli_z"),
        ("window_rbf", "state"),
        ("gru_rbf", "state"),
    ),
}


@dataclass
class Case:
    values: np.ndarray
    residuals: dict
    keys: dict
    reservoirs: dict


@dataclass
class ReservoirKeys:
    injection: np.ndarray
    memory: np.ndarray
    diagonal: np.ndarray
    dephased: np.ndarray
    observables: np.ndarray | None = None


def dephased_memory(reservoir, injections):
    """Dephase after each substep, retaining the same injected state."""
    d = reservoir.dimension
    incoming = reservoir.unitary.reshape(d, 2, d // 2)
    # For each pure basis state of the diagonal memory, compute the
    # populations after evolving the full injection and that memory state.
    first_step = np.einsum("iak,tab,ibk->tik", incoming, injections, incoming.conj(),
                           optimize=True).real
    transition = np.linalg.matrix_power(np.abs(reservoir.unitary)**2,
                                         reservoir.config.virtual_nodes - 1)
    memory = np.zeros((len(injections), d // 2))
    memory[0, 0] = 1
    for t, step in enumerate(first_step[:-1]):
        populations = transition @ (step @ memory[t])
        memory[t + 1] = populations.reshape(2, -1).sum(axis=0)
    return memory


def reservoir_keys(normalized, config, seed):
    reservoir = QuantumReservoir(config, seed)
    observables, density = reservoir.transform(normalized, store_density=True)
    dimension = reservoir.dimension // 2
    previous = density[:-1].reshape(-1, 2, dimension, 2, dimension)
    memory = np.zeros((len(normalized), dimension, dimension), dtype=complex)
    memory[0, 0, 0] = 1
    memory[1:] = np.trace(previous, axis1=1, axis2=3)
    injections = np.stack([reservoir.encode(value) for value in normalized])
    return ReservoirKeys(injections, memory, np.diagonal(memory, axis1=1, axis2=2).real,
                         dephased_memory(reservoir, injections), observables)


def train_forecasters(development, horizons, seed, epochs):
    train_x, train_y = training_windows(development, horizons)
    batch_size = min(384, max(32, len(train_x) // 12))
    models = {name: train_qlstm(train_x, train_y, seed, epochs, batch_size,
                              model_type=LEARNED[name])[0]
              for name in ("GRU", "QLSTM", "QuLTSF")}
    for name in ("no_entanglers", "no_circuit"):
        model = deepcopy(models["QLSTM"])
        model.quantum.permutation.copy_(torch.arange(len(model.quantum.permutation)))
        if name == "no_circuit":
            with torch.no_grad():
                model.quantum.rotations.zero_()
        models[name] = model
    return models


def qlstm_trace(model, windows, *, dense=False):
    contexts, forecasts, readouts = [], [], []
    context = None

    def capture(_module, args):
        nonlocal context
        context, = args

    hook = model.quantum.encoder.register_forward_pre_hook(capture)
    try:
        for batch in windows.split(1024):
            forecasts_, readouts_ = model(batch)
            forecasts.append(forecasts_)
            readouts.append(readouts_)
            contexts.append(context)
    finally:
        hook.remove()
    quantum = deepcopy(model.quantum).double()
    context = torch.cat(contexts).double()
    angles = quantum.encoded_angles(context)
    keys = {"encoded": ("angles", angles.numpy()), "pauli_z": ("rbf", torch.cat(readouts).numpy())}
    if dense:
        theta = quantum.rotations / 2
        state = quantum.state_vector(context, theta.cos(), theta.sin())
        input_context = torch.zeros_like(context)
        input_context[:, -1] = context[:, -1]
        keys["state"] = ("product_state", state.numpy())
        keys["input_only"] = ("angles", quantum.encoded_angles(input_context).numpy())
    return torch.cat(forecasts).numpy(), keys


def qultsf_keys(model, windows):
    model = deepcopy(model).double()
    basis = torch.cat((model.encoder.weight.T, model.encoder.bias[None], model.zero_state[None]))
    _, upper = np.linalg.qr(model._evolve(basis).numpy().T, mode="reduced")
    coefficients = np.column_stack((windows, np.ones(len(windows))))
    projected = coefficients @ upper[:, :-1].T
    norm = np.linalg.norm(projected, axis=1, keepdims=True)
    state = np.divide(projected, norm, out=np.broadcast_to(upper[:, -1], projected.shape).copy(),
                      where=norm > 0)
    encoded = model.encoder(torch.from_numpy(windows).double())
    norm = torch.linalg.vector_norm(encoded, dim=1, keepdim=True)
    x = torch.where(norm == 0, model.zero_state, encoded / norm.masked_fill(norm == 0, 1))
    return {
        "state": ("pure_state", state),
        "encoded": ("pure_state", amplitude_coordinates(model, windows)),
        "encoded_z": ("rbf", (x.square() @ model.z_sign).numpy()),
        "raw_cosine_squared": ("cosine_squared", windows),
    }


@torch.inference_mode()
def make_case(values, models, horizons, seed, readouts):
    train, _, _ = chronological_splits(len(values))
    normalized, center, scale = standardize_history(values, train)
    windows = np.ascontiguousarray(make_windows(normalized, LOOKBACK), dtype=np.float32)
    tensor = torch.from_numpy(windows)
    qlstm_forecast, qlstm = qlstm_trace(models["QLSTM"], tensor, dense=True)
    for name in ("no_entanglers", "no_circuit"):
        _, control = qlstm_trace(models[name], tensor)
        qlstm[f"{name}_history"] = control["encoded"]
        qlstm[f"{name}_z"] = control["pauli_z"]
    qultsf_forecast, qultsf_z = zip(*(models["QuLTSF"](x) for x in tensor.split(1024)))
    qultsf = qultsf_keys(models["QuLTSF"], windows.astype(float))
    qultsf["pauli_z"] = ("rbf", torch.cat(qultsf_z).numpy())
    common = {"window_rbf": ("rbf", windows),
              "gru_rbf": ("rbf", torch.cat([models["GRU"](x)[1] for x in tensor.split(1024)]).numpy())}

    def align(keys):
        return {name: (kind, np.pad(features, [(LOOKBACK - 1, 0), *[(0, 0)] * (features.ndim - 1)]))
                for name, (kind, features) in keys.items()}

    configs = dict.fromkeys(config for config, _ in readouts.values())
    states = {config: reservoir_keys(normalized, config, seed) for config in configs}
    residuals = {}
    predictions = {"QLSTM": qlstm_forecast, "QuLTSF": torch.cat(qultsf_forecast).numpy()}
    for column, horizon in enumerate(horizons):
        config, alpha = readouts[horizon]
        _, error, _, _ = point_forecasts(values, train, horizon, seed, "qrc",
                                          quantum_config=config, ridge_alpha=alpha,
                                          quantum_features=states[config].observables)
        residuals[horizon] = {"QRC": error[:, None]}
        start = LOOKBACK - 1 + horizon
        for name, forecast in predictions.items():
            point = forecast[:-horizon, column].astype(float) * scale + center
            residuals[horizon][name] = np.pad(values[start:] - point, (start, 0),
                                              constant_values=np.nan)[:, None]
    return Case(values, residuals, {name: align(keys) for name, keys in
                                    (("common", common), ("QLSTM", qlstm), ("QuLTSF", qultsf))},
                states)


def real_cases(development, holdout, horizons, seeds, readouts, epochs):
    models = {seed: train_forecasters(development, horizons, seed, epochs) for seed in seeds}

    def cases(cohort):
        for index, (subject, values) in enumerate(cohort.items(), start=1):
            for seed in seeds:
                yield subject, seed, make_case(values, models[seed], horizons, seed, readouts)
            if index % 8 == 0:
                print(f"Processed {index}/{len(cohort)} records", flush=True)

    return cases(development), cases(holdout)


def synthetic_cases(dataset, length, horizons, seeds, readouts, epochs):
    cases = []
    for seed in seeds:
        values = generate_series(dataset, length, seed)["value"].to_numpy()
        models = train_forecasters({str(seed): values}, horizons, seed, epochs)
        cases.append((str(seed), seed, make_case(values, models, horizons, seed, readouts)))
    return cases, cases


def learned_kernel(kind, features, query, history):
    scores = np.empty(len(query))
    for start in range(0, len(query), 32768):
        part = slice(start, start + 32768)
        q, h = query[part], history[part]
        if kind == "angles":
            factors = np.cos(features[q] - features[h])**2
            scores[part] = factors.prod(axis=(1, 2))
        elif kind in ("rbf", "cosine_squared"):
            scores[part] = vector_scores(features, q, h)[kind]
        else:
            scores[part] = state_scores(features, q, h, kind)
    return scores


def retrieval_batches(case, horizons, readouts, memory_size, validation):
    batches = {(h, m): b for h, m, b in neighborhoods(case.values, horizons, memory_size, validation)}
    query, history, indices = pair_indices(batches, len(case.values))
    kernels = {name: {key: learned_kernel(kind, values, query, history)
                      for key, (kind, values) in features.items()}
               for name, features in case.keys.items()}
    parity = {}
    for name in ("QLSTM", "QuLTSF"):
        state, encoded = (kernels[name][key] for key in ("state", "encoded"))
        parity[name] = np.abs(state - encoded)
        if parity[name][history >= LOOKBACK - 1].max() > 1e-10:
            raise ValueError(f"{name}: post-circuit fidelity differs from the encoded kernel.")
        # Use the same exact kernel numerically after checking parity, so
        # floating-point roundoff cannot break mathematically tied neighbors.
        kernels[name]["state"] = encoded
    for config, states in case.reservoirs.items():
        group = {key: batch for key, batch in batches.items() if readouts[key[0]][0] == config}
        origins, histories, local_indices = pair_indices(group, len(case.values))
        incoming = qubit_fidelity(states.injection, origins, histories)
        qrc = {
            "state": incoming * state_scores(states.memory, origins, histories, "density"),
            "input_only": incoming,
            "coherent_diagonal": incoming * diagonal_fidelity(states.diagonal, origins, histories),
            "dephased_history": incoming * diagonal_fidelity(states.dephased, origins, histories),
        }
        for (h, m), batch in group.items():
            pairs = indices[h, m]
            common = {key: values[pairs] for key, values in kernels["common"].items()}
            yield h, m, "QRC", batch, {**common, **{k: v[local_indices[h, m]] for k, v in qrc.items()}}, None
            for name in ("QLSTM", "QuLTSF"):
                yield h, m, name, batch, {**common, **{k: v[pairs] for k, v in kernels[name].items()}}, parity[name][pairs]


def tune(cases, horizons, readouts, memory_size):
    totals, count = {}, 0
    gains = np.asarray(GAIN)[:, None, None]
    for _, _, case in cases:
        for h, m, model, batch, kernels, _ in retrieval_batches(case, horizons, readouts, memory_size, True):
            errors = case.residuals[h][model]
            base = errors[batch.targets, 0]
            for method, kernel in kernels.items():
                delta = ranked_corrections(batch, errors, kernel, TEMPERATURES)[..., 0]
                cross = np.einsum("t,tkp->kp", base, delta) / len(base)
                variance = np.einsum("tkp,tkp->kp", delta, delta) / len(base)
                key = h, m, model, method
                totals[key] = totals.get(key, 0) + np.mean(base**2) - 2 * gains * cross + gains**2 * variance
        count += 1
    choices, rows = {}, []
    for key, total in totals.items():
        gain, neighbors, temperature = np.unravel_index(total.argmin(), total.shape)
        choices[key] = GAIN[gain], neighbors, temperature
        h, m, model, method = key
        rows.append({"horizon": h, "memory": m, "model": model, "representation": method,
                     "gamma": GAIN[gain], "neighbors": NEIGHBORS[neighbors],
                     "temperature": TEMPERATURES[temperature],
                     "validation_mse": total[gain, neighbors, temperature] / count})
    return choices, pd.DataFrame(rows)


def reference(method):
    return "pauli_z" if method.endswith("_z") else "state"


def test_cases(cases, horizons, readouts, memory_size, choices):
    rows, diagnostics = [], []
    for subject, seed, case in cases:
        _, _, start = chronological_splits(len(case.values))
        observed = case.values[start:]
        scale = observed[np.isfinite(observed)].std()
        if scale <= 0 or not np.isfinite(scale):
            raise ValueError(f"Invalid observed test scale for {subject}.")
        for h, m, model, batch, kernels, parity in retrieval_batches(case, horizons, readouts, memory_size, False):
            info = {"subject": subject, "seed": seed, "model": model, "horizon": h,
                    "memory": m, "n_test": len(batch.targets)}
            errors = case.residuals[h][model]
            base = errors[batch.targets, 0]
            rmse = np.sqrt(np.mean(base**2))
            rows.append({**info, "representation": "none", "similarity": "none", "settings": "baseline",
                         "rmse": rmse, "nrmse": rmse / scale})
            orders = {key: neighbor_order(batch, kernel) for key, kernel in kernels.items()}
            references = {}
            for key in ("state", "pauli_z", "coherent_diagonal"):
                if key in orders:
                    top = orders[key][:, :NEIGHBOR_K]
                    references[key] = np.zeros(batch.labels.shape, dtype=bool)
                    np.put_along_axis(references[key], top, np.take_along_axis(batch.valid, top, axis=1), axis=1)
            for method, kernel in kernels.items():
                order = orders[method]
                delta = ranked_corrections(batch, errors, kernel, TEMPERATURES, order=order)[..., 0]
                ref = reference(method) if method != "pauli_z" else method
                diagnostic_ref = "coherent_diagonal" if method == "dephased_history" else ref
                top = order[:, :NEIGHBOR_K]
                valid = np.take_along_axis(batch.valid, top, axis=1)
                hits = np.take_along_axis(references[diagnostic_ref], top, axis=1) & valid
                overlap = np.divide(hits.sum(axis=1), valid.sum(axis=1),
                                    out=np.full(len(top), np.nan), where=valid.any(axis=1))
                labels = np.take_along_axis(batch.labels, top, axis=1)
                donor = errors[labels, 0] - base[:, None]
                max_diff = (parity[batch.valid].max() if method == "encoded" else
                            np.abs(kernel[batch.valid] - kernels[diagnostic_ref][batch.valid]).max())
                diagnostics.append({**info, "representation": method, "reference": diagnostic_ref,
                                    "overlap_at_32": np.nanmean(overlap), "max_score_difference": max_diff,
                                    "donor_nrmse": np.sqrt(np.mean(donor[valid]**2)) / scale})
                metric = ("rbf" if method.endswith(("_z", "_rbf")) else
                          "cosine_squared" if method == "raw_cosine_squared" else "fidelity")
                for setting, chosen in (("matched", ref), ("tuned", method)):
                    gain, k, t = choices[h, m, model, chosen]
                    rmse = np.sqrt(np.mean((base - gain * delta[:, k, t])**2))
                    rows.append({**info, "representation": method, "similarity": metric,
                                 "settings": setting, "rmse": rmse, "nrmse": rmse / scale})
    return pd.DataFrame(rows), pd.DataFrame(diagnostics)


def run(dataset, bundles, output, epochs):
    benchmark = prepare_benchmark(dataset, bundles, epochs, real_provider=real_cases,
                                  synthetic_provider=synthetic_cases)
    args = benchmark.horizons, benchmark.readouts, benchmark.memory_size
    print(f"Selecting retrieval settings on {dataset}", flush=True)
    choices, selected = tune(benchmark.validation, *args)
    print(f"Scoring held-out forecasts on {dataset}", flush=True)
    metrics, diagnostics = test_cases(benchmark.holdout, *args, choices)
    benchmark.metadata.update(neighbor_k=NEIGHBOR_K, models=list(MODELS),
                              exact_score_atol=1e-10)
    write_results(output, benchmark, selected, metrics, extra_groups=("settings",))
    diagnostics["horizon"] *= benchmark.period
    diagnostics["horizon_unit"] = benchmark.unit
    diagnostics.assign(dataset=dataset).to_csv(output / "neighbors.csv", index=False)


def paired_intervals(metrics):
    rng = np.random.default_rng(2026)
    datasets = (*SPECS, *SYNTHETIC)
    scopes = {dataset: (dataset,) for dataset in datasets}
    scopes.update(all=datasets, real=tuple(SPECS), synthetic=tuple(SYNTHETIC))
    index = ["dataset", "subject", "seed", "horizon"]
    rows = []
    paired = metrics[metrics.settings.isin(("matched", "tuned"))]
    for (model, memory, setting), group in paired.groupby(["model", "memory", "settings"]):
        matrix = group.pivot(index=index, columns="representation", values="nrmse")
        contrasts = CONTRASTS[model]
        change = pd.DataFrame({(method, ref): matrix[method] - matrix[ref] for method, ref in contrasts})
        averaged = change.groupby(["dataset", "subject"]).mean()
        observed, draws = {}, {}
        for dataset, subset in averaged.groupby(level="dataset"):
            data = subset.to_numpy()
            samples = rng.integers(len(data), size=(4000, len(data)))
            observed[dataset], draws[dataset] = data.mean(axis=0), data[samples].mean(axis=1)
        for scope, members in scopes.items():
            mean = np.mean([observed[d] for d in members], axis=0)
            sample = np.mean([draws[d] for d in members], axis=0)
            low, high = np.quantile(sample, [0.025, 0.975], axis=0)
            for (method, ref), effect, lower, upper in zip(contrasts, mean, low, high):
                rows.append({"scope": scope, "model": model, "memory": memory, "settings": setting,
                             "representation": method, "reference": ref, "delta_nrmse": effect,
                             "ci95_lower": lower, "ci95_upper": upper})
    return pd.DataFrame(rows)


def plot_contrasts(intervals, output):
    import matplotlib.pyplot as plt

    main = {
        "QRC": {"input_only": "Só a entrada atual", "coherent_diagonal": "Diagonal da memória coerente",
                "dephased_history": "Histórico desfasado × diagonal coerente"},
        "QLSTM": {"encoded": "Ângulos codificados × estado final", "input_only": "Ângulos só da entrada",
                  "no_entanglers_history": "Histórico sem CNOTs", "no_circuit_history": "Histórico sem circuito"},
        "QuLTSF": {"encoded": "Amplitudes codificadas × estado final",
                   "raw_cosine_squared": "Cosseno² das janelas brutas",
                   "encoded_z": "Pauli-Z antes × depois do circuito"},
    }
    data = intervals.query("scope == 'all' and memory == 'online' and settings == 'matched'")
    fig, axes = plt.subplots(len(main), 1, figsize=(9, 7), sharex=True, layout="constrained")
    for ax, (model, labels) in zip(axes, main.items()):
        rows = data[data.model.eq(model)].set_index("representation").loc[list(labels)]
        positions = np.arange(len(rows))
        error = np.maximum(0, np.array([rows.delta_nrmse - rows.ci95_lower,
                                        rows.ci95_upper - rows.delta_nrmse]))
        ax.errorbar(rows.delta_nrmse, positions, xerr=error, fmt="o", capsize=3, color="#24527a")
        ax.axvline(0, color="#6b7280", linestyle="--", linewidth=1)
        ax.set_yticks(positions, labels.values())
        ax.invert_yaxis()
        ax.set_title(model, loc="left", fontweight="bold")
        ax.grid(axis="x", alpha=0.2)
    axes[-1].set_xlabel("ΔNRMSE em teste (controle − referência), IC 95%")
    for extension in ("png", "pdf"):
        fig.savefig(output / f"architecture_contrasts.{extension}", dpi=180)
    plt.close(fig)


def report(root):
    datasets = (*SPECS, *SYNTHETIC)
    metrics = pd.concat([pd.read_csv(root / d / "metrics.csv", dtype={"subject": str}).assign(dataset=d)
                         for d in datasets], ignore_index=True)
    diagnostics = pd.concat([pd.read_csv(root / d / "neighbors.csv", dtype={"subject": str})
                             for d in datasets], ignore_index=True)
    if metrics.duplicated(["dataset", "model", "subject", "seed", "horizon", "memory",
                           "settings", "representation"]).any() or not np.isfinite(metrics.nrmse).all():
        raise ValueError("Invalid or duplicated held-out scores.")
    groups = ["dataset", "model", "memory", "horizon", "horizon_unit", "settings", "representation"]
    comparison = metrics.groupby([*groups, "subject"]).nrmse.mean().groupby(groups).mean().reset_index()
    comparison.to_csv(root / "comparison.csv", index=False)
    neighbor_groups = ["dataset", "model", "memory", "horizon", "horizon_unit", "representation", "reference"]
    by_subject = diagnostics.groupby([*neighbor_groups, "subject"]).agg(
        overlap_at_32=("overlap_at_32", "mean"), donor_nrmse=("donor_nrmse", "mean"),
        max_score_difference=("max_score_difference", "max"))
    by_subject.groupby(neighbor_groups).agg(
        overlap_at_32=("overlap_at_32", "mean"), donor_nrmse=("donor_nrmse", "mean"),
        max_score_difference=("max_score_difference", "max")).reset_index().to_csv(
        root / "neighbor_summary.csv", index=False)
    intervals = paired_intervals(metrics)
    intervals.to_csv(root / "paired_intervals.csv", index=False)
    plot_contrasts(intervals, root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--dataset", choices=(*SPECS, *SYNTHETIC))
    actions.add_argument("--report", type=Path)
    parser.add_argument("--bundles", type=Path, default=Path("/tmp/qrescp-qlstm"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    if args.report:
        report(args.report)
    elif args.output is None:
        parser.error("A dataset run requires --output.")
    else:
        with threadpool_limits(limits=1):
            torch.set_num_threads(1)
            run(args.dataset, args.bundles, args.output, args.epochs)


if __name__ == "__main__":
    main()
