"""Compare residual-retrieval similarities with frozen point forecasts."""

import argparse
import json
from collections.abc import Iterable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from torch import nn

from config import QuantumConfig
from datasets import SYNTHETIC, chronological_splits, generate_series
from forecasting import point_forecasts, standardize_history
from glucose_tuning import readout_options
from qlstm import QLSTM, ClassicalLSTM, make_windows, train_qlstm
from qlstm_experiments import LOOKBACK, SPECS, training_windows
from quantum_reservoir import QuantumReservoir
from qultsf import QuLTSF
from ratl_comparison import GAIN, MEMORY_MODES, NEIGHBORS, TEMPERATURES
from similarity import density_square_roots


class GRU(nn.Module):
    """Shared multi-horizon version of the benchmark's 32-unit GRU."""

    def __init__(self, horizons):
        super().__init__()
        self.recurrent = nn.GRU(1, 32, batch_first=True)
        self.head = nn.Linear(32, horizons)

    def forward(self, windows):
        _, hidden = self.recurrent(windows.unsqueeze(-1))
        key = hidden[-1]
        return self.head(key), key


LEARNED = {"LSTM": ClassicalLSTM, "GRU": GRU, "QLSTM": QLSTM,
           "QuLTSF": partial(QuLTSF, lookback=LOOKBACK)}
MODELS = (*LEARNED, "Ridge", "QRC")
VECTOR_METRICS = ("cosine", "rbf", "cosine_squared")


@dataclass
class Neighborhood:
    targets: np.ndarray
    origins: np.ndarray
    labels: np.ndarray
    valid: np.ndarray


@dataclass
class Case:
    values: np.ndarray
    residuals: dict
    keys: dict
    qrc_keys: dict


@dataclass
class Benchmark:
    validation: Iterable
    holdout: Iterable
    horizons: tuple
    readouts: dict
    memory_size: int
    period: float
    unit: str
    metadata: dict


def train_models(development, horizons, seed, epochs):
    train_x, train_y = training_windows(development, horizons)
    batch_size = min(384, max(32, len(train_x) // 12))
    return {name: train_qlstm(train_x, train_y, seed, epochs, batch_size, model_type=model)[0]
            for name, model in LEARNED.items()}


def amplitude_coordinates(model, windows):
    """Represent normalized amplitudes isometrically in the encoder's span."""
    weight = model.encoder.weight.detach().numpy().astype(float)
    bias = model.encoder.bias.detach().numpy().astype(float)
    basis = np.column_stack((weight, bias, model.zero_state.numpy()))
    _, triangular = np.linalg.qr(basis, mode="reduced")
    coordinates = windows @ triangular[:, :-2].T + triangular[:, -2]
    norm = np.linalg.norm(coordinates, axis=1, keepdims=True)
    return np.divide(coordinates, norm, out=np.broadcast_to(triangular[:, -1], coordinates.shape).copy(),
                     where=norm > 0)


@torch.inference_mode()
def forecast_case(values, models, horizons, seed, readouts):
    train_end, _, _ = chronological_splits(len(values))
    normalized, center, scale = standardize_history(values, train_end)
    windows = np.ascontiguousarray(make_windows(normalized, LOOKBACK), dtype=np.float32)
    tensor = torch.from_numpy(windows)
    predictions, keys = {}, {}
    for name, model in models.items():
        if name == "QLSTM":
            batches = [model(batch, return_state=True) for batch in tensor.split(1024)]
            keys["QLSTM state"] = ("product_state", torch.cat([result[2] for result in batches]).numpy())
        else:
            batches = [model(batch) for batch in tensor.split(1024)]
        predictions[name] = torch.cat([result[0] for result in batches]).numpy()
        representation = "Z" if name in ("QLSTM", "QuLTSF") else "hidden"
        keys[f"{name} {representation}"] = ("vector", torch.cat([result[1] for result in batches]).numpy())
    # A common unitary preserves every QuLTSF braket. These coordinates
    # give its exact premeasurement fidelity without storing 1024 amplitudes.
    keys["QuLTSF state"] = ("pure_state", amplitude_coordinates(models["QuLTSF"], windows))
    keys = {name: (kind, np.pad(features, [(LOOKBACK - 1, 0), *([(0, 0)] * (features.ndim - 1))]))
            for name, (kind, features) in keys.items()}

    configurations = dict.fromkeys(config for config, _ in readouts.values())
    qrc_keys = {config: QuantumReservoir(config, seed).transform(normalized, store_density=True)
                for config in configurations}
    residuals = {}
    for column, horizon in enumerate(horizons):
        points = np.full((len(values), len(MODELS)), np.nan)
        first = LOOKBACK - 1 + horizon
        for index, name in enumerate(LEARNED):
            points[first:, index] = predictions[name][:-horizon, column].astype(float) * scale + center
        points[:, -2], *_ = point_forecasts(values, train_end, horizon, seed, "ridge")
        config, alpha = readouts[horizon]
        points[:, -1], *_ = point_forecasts(values, train_end, horizon, seed, "qrc",
                                              quantum_config=config, ridge_alpha=alpha,
                                              quantum_features=qrc_keys[config][0])
        residuals[horizon] = values[:, None] - points
    return Case(values, residuals, keys, qrc_keys)


def neighborhoods(values, horizons, memory_size, validation, *, target_bounds=None, memories=MEMORY_MODES):
    train, memory_end, test = chronological_splits(len(values))
    start, stop = (int(0.65 * len(values)), test) if validation else (test, len(values))
    if target_bounds is not None:
        start, stop = target_bounds
    targets = start + np.flatnonzero(np.isfinite(values[start:stop]))
    for horizon in horizons:
        first = max(train + horizon - 1, LOOKBACK - 1 + horizon)
        labels = first + np.flatnonzero(np.isfinite(values[first:]))
        origins = targets - horizon
        for memory in memories:
            available = labels[labels < memory_end] if memory == "fixed" else labels
            ends = np.searchsorted(available, origins, side="right")
            offsets = np.arange(-min(memory_size, len(available)), 0)
            indices = ends[:, None] + offsets
            yield horizon, memory, Neighborhood(targets, origins, available[indices.clip(min=0)], indices >= 0)


def pair_indices(groups, length):
    codes = {}
    for (horizon, memory), batch in groups.items():
        pair = batch.origins[:, None] * length + batch.labels - horizon
        codes[horizon, memory] = np.where(batch.valid, pair, 0)
    unique, inverse = np.unique(np.concatenate([pairs.ravel() for pairs in codes.values()]), return_inverse=True)
    indices = {}
    offset = 0
    for key, pairs in codes.items():
        indices[key] = inverse[offset:offset + pairs.size].reshape(pairs.shape)
        offset += pairs.size
    return unique // length, unique % length, indices


def vector_scores(features, query, history):
    features = features.astype(float, copy=False)
    dot = np.einsum("ij,ij->i", features[query], features[history])
    squared_norm = np.einsum("ij,ij->i", features, features)
    norm = np.sqrt(squared_norm[query] * squared_norm[history])
    cosine = np.divide(dot, norm, out=np.zeros_like(dot), where=norm > 0).clip(-1, 1)
    squared_distance = np.maximum(squared_norm[query] + squared_norm[history] - 2 * dot, 0)
    return {"cosine": cosine, "rbf": np.exp(-0.5 * squared_distance), "cosine_squared": cosine**2}


def state_scores(features, query, history, kind):
    if kind == "pure_state":
        overlap = np.einsum("ij,ij->i", features[query].conj(), features[history])
        return np.clip(np.abs(overlap)**2, 0, 1)
    if kind == "product_state":
        overlap = np.einsum("ijk,ijk->ij", features[query].conj(), features[history])
        return np.clip(np.prod(np.abs(overlap)**2, axis=1), 0, 1)
    roots = density_square_roots(features)
    scores = np.empty(len(query))
    for start in range(0, len(scores), 8192):
        part = slice(start, start + 8192)
        root = roots[query[part]]
        product = root @ features[history[part]] @ root
        eigenvalues = np.linalg.eigvalsh(product)
        scores[part] = np.clip(np.sqrt(np.maximum(eigenvalues, 0)).sum(axis=1)**2, 0, 1)
    return scores


def neighbor_order(batch, scores, limit=NEIGHBORS[-1]):
    masked = np.where(batch.valid, scores, -np.inf)
    return np.argsort(masked, axis=1, kind="stable")[:, -limit:][:, ::-1]


def ranked_corrections(batch, residuals, scores, temperatures, *, weight_scores=None, order=None):
    result = np.zeros((len(batch.targets), len(NEIGHBORS), len(temperatures), residuals.shape[-1]))
    if not batch.labels.size:
        return result
    if order is None:
        order = neighbor_order(batch, scores)
    weights = np.where(batch.valid, scores if weight_scores is None else weight_scores, -np.inf)
    chosen = np.take_along_axis(weights, order, axis=1)
    labels = np.take_along_axis(batch.labels, order, axis=1)
    available = np.isfinite(chosen)
    errors = np.where(available[..., None], residuals[labels], 0)
    sizes = np.minimum(np.asarray(NEIGHBORS), available.sum(axis=1, keepdims=True))
    ranks = (np.arange(len(labels))[:, None], np.maximum(sizes - 1, 0))
    best = np.where(available.any(axis=1, keepdims=True), chosen.max(axis=1, keepdims=True), 0)
    for index, temperature in enumerate(temperatures):
        weights = np.exp((chosen - best) / temperature)
        totals = np.cumsum(weights, axis=1)[ranks][..., None]
        weighted = np.cumsum(weights[..., None] * errors, axis=1)[ranks]
        np.divide(weighted, totals, out=result[:, :, index], where=totals > 0)
    return result


def factored_qrc_scores(values, config, densities, query, history):
    from qrc_coherence_experiments import qubit_fidelity

    prefix, _, _ = chronological_splits(len(values))
    normalized, _, _ = standardize_history(values, prefix)
    reservoir = QuantumReservoir(config, 0)
    injection = np.stack([reservoir.encode(value) for value in normalized])
    dimension = reservoir.dimension // 2
    previous = densities[:-1].reshape(-1, 2, dimension, 2, dimension)
    memory = np.zeros((len(values), dimension, dimension), dtype=densities.dtype)
    memory[0, 0, 0] = 1
    memory[1:] = np.trace(previous, axis1=1, axis2=3)
    # The shared evolution cancels in fidelity. The replacement state is
    # a tensor product of the freshly encoded input and the old memory.
    return qubit_fidelity(injection, query, history) * state_scores(memory, query, history, "density")


def similarity_batches(case, horizons, readouts, memory_size, validation, *, compact_qrc=False,
                       memories=MEMORY_MODES, representations=None):
    batches = {(h, m): batch for h, m, batch in neighborhoods(
        case.values, horizons, memory_size, validation, memories=memories)}
    if representations is None or "recent" in representations:
        for (h, m), batch in batches.items():
            yield (h, m, "recent", "recency"), batch, np.zeros(batch.labels.shape), (1.,)
    for config in case.qrc_keys:
        # A glucose horizon can share a reservoir with a different ridge penalty.
        group = {key: batch for key, batch in batches.items() if readouts[key[0]][0] == config}
        if not group:
            continue
        query, history, indices = pair_indices(group, len(case.values))
        z, rho = case.qrc_keys[config]
        keys = {**case.keys, "QRC Z": ("vector", z), "QRC state": ("density", rho)}
        for name, (kind, features) in keys.items():
            if representations is not None and name not in representations:
                continue
            if kind == "vector":
                scores = vector_scores(features, query, history)
            elif name == "QRC state" and compact_qrc:
                scores = {"fidelity": factored_qrc_scores(case.values, config, features, query, history)}
            else:
                scores = {"fidelity": state_scores(features, query, history, kind)}
            for metric, kernel in scores.items():
                for (h, m), batch in group.items():
                    yield (h, m, name, metric), batch, kernel[indices[h, m]], TEMPERATURES


def corrections(case, horizons, readouts, memory_size, validation):
    for key, batch, scores, temperatures in similarity_batches(case, horizons, readouts, memory_size, validation):
        yield key, batch.targets, ranked_corrections(batch, case.residuals[key[0]], scores, temperatures)


def qrc_readouts(dataset, horizons):
    if dataset == "glucose":
        manifest = json.loads(Path("results/glucose-ratl/run.json").read_text())
        return {h: readout_options(manifest["readout_ids_by_horizon"][str(h)]) for h in horizons}
    return dict.fromkeys(horizons, (QuantumConfig(), 1.0))


def real_cases(development, holdout, horizons, seeds, readouts, epochs):
    models = {}
    for seed in seeds:
        models[seed] = train_models(development, horizons, seed, epochs)
        print(f"Trained learned forecasters for seed {seed}", flush=True)

    def cases(cohort):
        for index, (subject, values) in enumerate(cohort.items()):
            for seed in seeds:
                yield subject, seed, forecast_case(values, models[seed], horizons, seed, readouts)
            if (index + 1) % 8 == 0:
                print(f"Processed {index + 1}/{len(cohort)} records", flush=True)

    return cases(development), cases(holdout)


def synthetic_cases(dataset, length, horizons, seeds, readouts, epochs):
    cases = []
    for seed in seeds:
        values = generate_series(dataset, length, seed)["value"].to_numpy()
        models = train_models({str(seed): values}, horizons, seed, epochs)
        cases.append((str(seed), seed, forecast_case(values, models, horizons, seed, readouts)))
        print(f"Prepared series and learned forecasters for seed {seed}", flush=True)
    return cases, cases


def select(cases, horizons, readouts, memory_size, *, correction_provider=corrections, models=MODELS):
    totals = {}
    count = 0
    gains = np.asarray(GAIN)[:, None, None, None]
    for _, _, case in cases:
        for key, targets, deltas in correction_provider(case, horizons, readouts, memory_size, True):
            errors = case.residuals[key[0]][targets]
            baseline = np.mean(errors**2, axis=0)
            cross_term = np.einsum("tm,tkpm->kpm", errors, deltas) / len(targets)
            delta_square = np.einsum("tkpm,tkpm->kpm", deltas, deltas) / len(targets)
            mse = baseline - 2 * gains * cross_term + gains**2 * delta_square
            if key in totals:
                totals[key] += mse
            else:
                totals[key] = mse
        count += 1

    choices = {}
    rows = []
    for (h, m, representation, metric), summed in totals.items():
        for model_index, model in enumerate(models):
            scores = summed[..., model_index] / count
            gain, neighbors, temperature = np.unravel_index(scores.argmin(), scores.shape)
            choices[h, m, representation, metric, model_index] = (GAIN[gain], neighbors, temperature)
            rows.append({"horizon": h, "memory": m, "representation": representation, "similarity": metric,
                         "model": model, "gamma": GAIN[gain], "neighbors": NEIGHBORS[neighbors],
                         "temperature": TEMPERATURES[temperature] if metric != "recency" else np.nan,
                         "validation_mse": scores[gain, neighbors, temperature]})
    return choices, pd.DataFrame(rows)


def score(cases, horizons, readouts, memory_size, choices, *, correction_provider=corrections):
    rows = []
    for subject, seed, case in cases:
        _, _, start = chronological_splits(len(case.values))
        observed = case.values[start:][np.isfinite(case.values[start:])]
        scale = observed.std()
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"Invalid observed test scale for {subject}.")
        for (h, m, representation, metric), targets, corrections_ in correction_provider(
                case, horizons, readouts, memory_size, False):
            base = case.residuals[h][targets]
            for model_index, model in enumerate(MODELS):
                info = {"subject": subject, "seed": seed, "model": model, "horizon": h,
                        "memory": m, "n_test": len(targets)}
                if metric == "recency":
                    rmse = np.sqrt(np.mean(base[:, model_index]**2))
                    rows.append({**info, "representation": "none", "similarity": "none",
                                 "rmse": rmse, "nrmse": rmse / scale})
                gamma, neighbors, temperature = choices[h, m, representation, metric, model_index]
                residuals = base[:, model_index] - gamma * corrections_[:, neighbors, temperature, model_index]
                rmse = np.sqrt(np.mean(residuals**2))
                rows.append({**info, "representation": representation, "similarity": metric,
                             "rmse": rmse, "nrmse": rmse / scale})
    return pd.DataFrame(rows)


def prepare_benchmark(dataset, bundles, epochs, *, real_provider=real_cases, synthetic_provider=synthetic_cases):
    synthetic = dataset in SYNTHETIC
    if synthetic:
        manifest = json.loads((Path("results") / dataset / "run.json").read_text())
        horizons, seeds, length = manifest["horizons"], manifest["seeds"], manifest["length"]
        period, unit, memory_size = 1, "steps", 300
        readouts = qrc_readouts(dataset, horizons)
        validation, holdout = synthetic_provider(dataset, length, horizons, seeds, readouts, epochs)
        cohort = {"length": length}
    else:
        horizons, period, horizon_column, memory_size, _ = SPECS[dataset]
        unit = horizon_column.split("_")[-1]
        manifest = json.loads((Path("results/qultsf-ratl") / dataset / "run.json").read_text())
        seeds = manifest["seeds"]
        with np.load(bundles / f"{dataset}.npz", allow_pickle=False) as data:
            development = {name: data[name] for name in data["development"]}
            test = {name: data[name] for name in data["test"]}
        if set(development) & set(test) or list(development) != manifest["development"] or list(test) != manifest["test"]:
            raise ValueError(f"{dataset}: cohort differs from the previous comparison.")
        readouts = qrc_readouts(dataset, horizons)
        validation, holdout = real_provider(development, test, horizons, seeds, readouts, epochs)
        cohort = {"development": list(development), "test": list(test)}

    metadata = {"dataset": dataset, "seeds": seeds, "epochs": epochs, "horizons": [h * period for h in horizons],
                "horizon_unit": unit, "lookback": LOOKBACK, "memory_size": memory_size, **cohort}
    return Benchmark(validation, holdout, tuple(horizons), readouts, memory_size, period, unit, metadata)


def write_results(output, benchmark, selection, metrics, *, extra_groups=()):
    for frame in (selection, metrics):
        frame["horizon"] *= benchmark.period
        frame["horizon_unit"] = benchmark.unit
    columns = ["model", "memory", "horizon", "horizon_unit", "representation", "similarity", *extra_groups]
    by_subject = metrics.groupby([*columns, "subject"])[["rmse", "nrmse"]].mean()
    summary = by_subject.groupby(columns).mean().reset_index()
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output / "metrics.csv", index=False)
    selection.to_csv(output / "selected.csv", index=False)
    summary.assign(dataset=benchmark.metadata["dataset"]).to_csv(output / "summary.csv", index=False)
    (output / "run.json").write_text(json.dumps(benchmark.metadata, indent=2) + "\n")


def run(dataset, bundles, output, epochs):
    benchmark = prepare_benchmark(dataset, bundles, epochs)
    print(f"Selecting similarity settings on {dataset}", flush=True)
    choices, selection = select(benchmark.validation, benchmark.horizons, benchmark.readouts, benchmark.memory_size)
    print(f"Scoring held-out forecasts on {dataset}", flush=True)
    metrics = score(benchmark.holdout, benchmark.horizons, benchmark.readouts, benchmark.memory_size, choices)
    write_results(output, benchmark, selection, metrics)


def report(root):
    datasets = (*SPECS, *SYNTHETIC)
    comparison = pd.concat([pd.read_csv(root / dataset / "summary.csv") for dataset in datasets],
                           ignore_index=True)
    keys = ["dataset", "model", "memory", "horizon", "horizon_unit"]
    modes = ["representation", "similarity"]
    methods = case_methods()
    observed = set(comparison[modes].itertuples(index=False, name=None))
    if (observed != methods or comparison.duplicated([*keys, *modes]).any()
            or not comparison.groupby(keys).size().eq(len(methods)).all()):
        raise ValueError("Incomplete or duplicated similarity results.")
    base = comparison[comparison.representation.eq("none")][[*keys, "nrmse"]]
    recent = comparison[comparison.representation.eq("recent")][[*keys, "nrmse"]]
    comparison = comparison.merge(base.rename(columns={"nrmse": "base_nrmse"}), on=keys, validate="many_to_one")
    comparison = comparison.merge(recent.rename(columns={"nrmse": "recent_nrmse"}), on=keys, validate="many_to_one")
    comparison["gain_vs_base_pct"] = 100 * (1 - comparison.nrmse / comparison.base_nrmse)
    comparison["gain_vs_recent_pct"] = 100 * (1 - comparison.nrmse / comparison.recent_nrmse)

    validation = pd.concat([pd.read_csv(root / dataset / "selected.csv").assign(dataset=dataset)
                            for dataset in datasets], ignore_index=True)
    families = {"hidden": "Classical hidden", "Z": "Pauli Z", "state": "Quantum state"}
    validation["family"] = validation.representation.str.split().str[-1].map(families)
    candidates = validation.dropna(subset=["family"])
    ordered = candidates.sort_values(["validation_mse", "gamma", *modes])
    winners = ordered.drop_duplicates([*keys, "family"])
    heldout = comparison.merge(winners[[*keys, *modes, "family"]], on=[*keys, *modes], validate="one_to_one")
    if len(heldout) != len(comparison[keys].drop_duplicates()) * len(families):
        raise ValueError("Incomplete validation-selected family results.")
    heldout["selected_representation"] = heldout["representation"]
    heldout["selected_similarity"] = heldout["similarity"]
    heldout["representation"] = heldout.pop("family")
    heldout["similarity"] = "validation selected"
    comparison = pd.concat([comparison, heldout], ignore_index=True)
    comparison.to_csv(root / "comparison.csv", index=False)

    groups = ["model", "memory", *modes]
    measures = ["nrmse", "base_nrmse", "recent_nrmse"]
    per_dataset = comparison.groupby(["dataset", *groups])[measures].mean().reset_index()
    rows = []
    for scope, subset in (("all", per_dataset), ("real", per_dataset[per_dataset.dataset.isin(SPECS)]),
                          ("synthetic", per_dataset[per_dataset.dataset.isin(SYNTHETIC)])):
        averages = subset.groupby(groups)[measures].mean().reset_index()
        averages["scope"] = scope
        averages["gain_vs_base_pct"] = 100 * (1 - averages.nrmse / averages.base_nrmse)
        averages["gain_vs_recent_pct"] = 100 * (1 - averages.nrmse / averages.recent_nrmse)
        rows.append(averages)
    pd.concat(rows, ignore_index=True).to_csv(root / "aggregate.csv", index=False)
    plot_family_gains(heldout, root / "family_nrmse.png")


def plot_family_gains(results, output):
    import matplotlib.pyplot as plt

    online = results[results.memory.eq("online")]
    means = online.groupby(["representation", "model", "dataset"])[["nrmse", "recent_nrmse"]].mean()
    gains = 100 * (1 - means.nrmse / means.recent_nrmse)
    limit = max(float(gains.abs().max()), 1)
    datasets = (*SPECS, *SYNTHETIC)
    dataset_labels = ("Glicose", "PTB-XL", "BIDMC", "CHB-MIT", "AR", "AR hetero.",
                      "Mackey–Glass", "Lorenz", "Regime-scale")
    families = {"Classical hidden": "Estado oculto clássico", "Pauli Z": "Valores esperados de Pauli Z",
                "Quantum state": "Fidelidade dos estados"}

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), layout="constrained")
    for ax, (family, title) in zip(axes, families.items()):
        matrix = gains.loc[family].unstack("dataset").reindex(index=MODELS, columns=datasets).to_numpy()
        image = ax.imshow(matrix, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_xticks(range(len(datasets)), dataset_labels, fontsize=9)
        ax.set_yticks(range(len(MODELS)), MODELS, fontsize=9)
        ax.tick_params(length=0)
        for (i, j), value in np.ndenumerate(matrix):
            color = "white" if abs(value) > 0.55 * limit else "#1c2532"
            label = "0,0" if abs(value) < 0.05 else f"{value:+.1f}".replace(".", ",")
            ax.text(j, i, label, color=color, ha="center", va="center", fontsize=8)
        ax.axvline(3.5, color="white", linewidth=2)
    fig.suptitle("Redução de NRMSE frente à média dos resíduos recentes · memória online", fontsize=15)
    fig.colorbar(image, ax=axes, label="Redução de NRMSE (%)", shrink=0.85)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def case_methods():
    vector_keys = ("LSTM hidden", "GRU hidden", "QRC Z", "QLSTM Z", "QuLTSF Z")
    state_keys = ("QRC state", "QLSTM state", "QuLTSF state")
    vectors = {(key, metric) for key in vector_keys for metric in VECTOR_METRICS}
    states = {(key, "fidelity") for key in state_keys}
    return vectors | states | {("none", "none"), ("recent", "recency")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dataset", choices=(*SPECS, *SYNTHETIC))
    action.add_argument("--report", type=Path)
    parser.add_argument("--bundles", type=Path, default=Path("/tmp/qlstm-cohorts"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    if args.report:
        report(args.report)
        return
    if args.output is None:
        parser.error("A dataset run requires --output.")
    if args.epochs < 1:
        parser.error("Epochs must be positive.")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args.dataset, args.bundles, args.output, args.epochs)


if __name__ == "__main__":
    main()
