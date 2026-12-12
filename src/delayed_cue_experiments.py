"""Test retrieval with a known, delayed regime cue and an independent placebo."""

import argparse
import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from architecture_experiments import (
    MODELS,
    ReservoirKeys,
    learned_kernel,
    qlstm_trace,
)
from config import QuantumConfig
from qlstm import train_qlstm
from qlstm_experiments import LOOKBACK
from qrc_coherence_experiments import NEIGHBOR_K, diagonal_fidelity, qubit_fidelity
from quantum_reservoir import QuantumReservoir
from ratl_comparison import GAIN, NEIGHBORS, TEMPERATURES
from similarity_experiments import (
    LEARNED,
    Neighborhood,
    amplitude_coordinates,
    neighbor_order,
    ranked_corrections,
    state_scores,
)

DELAYS = (1, 4, 8)
MODEL_SEEDS = (11, 22, 33)
TRAIN_SEED = 20260701
VALIDATION_START_SEED = 20260801
TEST_START_SEED = 20260901
TRAIN_EPISODES = 3072
VALIDATION_SERIES = 8
TEST_SERIES = 24
MEMORY_SIZE = 128
TEST_QUERIES = 128
AUTOREGRESSION = 0.65
CUE_AMPLITUDE = 2.0
CUE_NOISE = 0.20
TARGET_NOISE = 0.5
REGIME_SHIFT = 1.25
DYNAMIC_REFERENCE = {"QRC": "coherent_diagonal", "QLSTM": "state", "QuLTSF": "encoded"}
PRIMARY_CONTRASTS = {
    "QRC": ("dephased_history", "coherent_diagonal"),
    "QLSTM": ("no_entanglers_history", "state"),
}
BASELINE_KEYS = ("gru_rbf", "window_rbf", "cue_rbf", "recency")


@dataclass
class Episodes:
    background: np.ndarray
    target: np.ndarray
    regime: np.ndarray
    random_sign: np.ndarray
    cue_noise: np.ndarray

    def windows(self, delay, *, informative):
        windows = self.background.copy()
        cue_sign = self.regime if informative else self.random_sign
        windows[:, -1 - delay] = CUE_AMPLITUDE * cue_sign + self.cue_noise
        return windows


@dataclass
class Forecasters:
    reservoir: QuantumReservoir
    ridge: Ridge
    models: dict
    no_entanglers: torch.nn.Module
    center: float
    scale: float


def episodes(count, series_seed, *, shifted):
    rng = np.random.default_rng(series_seed)
    innovations = rng.normal(size=(count, LOOKBACK))
    background = innovations.copy()
    for j in range(1, LOOKBACK):
        background[:, j] = (AUTOREGRESSION * background[:, j - 1]
                            + np.sqrt(1 - AUTOREGRESSION**2) * innovations[:, j])
    regime = rng.choice((-1, 1), count)
    random_sign = rng.choice((-1, 1), count)
    cue_noise = rng.normal(scale=CUE_NOISE, size=count)
    target = AUTOREGRESSION * background[:, -1] + rng.normal(scale=TARGET_NOISE, size=count)
    if shifted:
        target += REGIME_SHIFT * regime
    return Episodes(background, target, regime, random_sign, cue_noise)


def qrc_windows(reservoir, windows, *, controls=False):
    """Run independent windows from the same reset state using batched matrices."""
    n = len(windows)
    d = reservoir.dimension
    m = d // 2
    state = np.zeros((n, d, d), dtype=complex)
    state[:, 0, 0] = 1
    dephased = state.copy() if controls else None
    feature_count = len(reservoir.columns)
    features = np.empty((n, reservoir.feature_count))
    identity = np.eye(d)

    def trace_out_input(density):
        return np.trace(density.reshape(n, 2, m, 2, m), axis1=1, axis2=3)

    def replace(injection, memory):
        return np.einsum("nac,nbd->nabcd", injection, memory).reshape(n, d, d)

    for j, values in enumerate(windows.T):
        last = j == windows.shape[1] - 1
        injection = np.stack([reservoir.encode(x) for x in values])
        memory = trace_out_input(state)
        state = replace(injection, memory)
        if controls:
            dephased_reduced = trace_out_input(dephased)
            if not last:
                dephased = replace(injection, dephased_reduced)
        for node in range(reservoir.config.virtual_nodes):
            state = reservoir.unitary @ state @ reservoir.adjoint
            if controls and not last:
                evolved = reservoir.unitary @ dephased @ reservoir.adjoint
                dephased = np.diagonal(evolved, axis1=-2, axis2=-1).real[:, :, None] * identity
            if last:
                features[:, node * feature_count:(node + 1) * feature_count] = (
                    reservoir.coefficients * state[:, reservoir.columns, reservoir.rows]
                ).sum(axis=-1).real

    keys = None
    if controls:
        keys = ReservoirKeys(injection, memory, np.diagonal(memory, axis1=1, axis2=2).real,
                             np.diagonal(dephased_reduced, axis1=1, axis2=2).real)
    return features, keys


def fit_forecasters(train, delay, seed, epochs):
    windows = train.windows(delay, informative=True)
    center, scale = windows.mean(), windows.std()
    windows = ((windows - center) / scale).astype(np.float32)
    target = (train.target - center) / scale
    models = {
        name: train_qlstm(windows, target[:, None], seed, epochs, 256,
                          model_type=LEARNED[name])[0]
        for name in ("GRU", "QLSTM", "QuLTSF")
    }
    no_entanglers = deepcopy(models["QLSTM"])
    permutation = no_entanglers.quantum.permutation
    permutation.copy_(torch.arange(len(permutation)))
    reservoir = QuantumReservoir(QuantumConfig(), seed)
    features, _ = qrc_windows(reservoir, windows)
    ridge = Ridge(alpha=1.0).fit(features, target)
    return Forecasters(reservoir, ridge, models, no_entanglers, center, scale)


def event_memory():
    targets = np.arange(MEMORY_SIZE, MEMORY_SIZE + TEST_QUERIES)
    labels = targets[:, None] + np.arange(-MEMORY_SIZE, 0)
    return Neighborhood(targets, targets, labels, np.ones(labels.shape, dtype=bool))


@torch.inference_mode()
def retrieval(episode, forecasters, delay, informative, batch):
    windows = episode.windows(delay, informative=informative)
    windows = ((windows - forecasters.center) / forecasters.scale).astype(np.float32)
    tensor = torch.from_numpy(windows)
    qrc_features, qrc = qrc_windows(forecasters.reservoir, windows, controls=True)
    model = forecasters.models
    qlstm, qlstm_keys = qlstm_trace(model["QLSTM"], tensor)
    _, no_entanglers = qlstm_trace(forecasters.no_entanglers, tensor)
    qultsf, _ = model["QuLTSF"](tensor)
    gru = model["GRU"](tensor)[1].numpy()

    query = np.repeat(batch.origins, batch.labels.shape[1])
    history = batch.labels.ravel()
    incoming = qubit_fidelity(qrc.injection, query, history)
    keys = {
        "QRC": {
            "state": incoming * state_scores(qrc.memory, query, history, "density"),
            "coherent_diagonal": incoming * diagonal_fidelity(qrc.diagonal, query, history),
            "dephased_history": incoming * diagonal_fidelity(qrc.dephased, query, history),
            "input_only": incoming,
        },
        "QLSTM": {
            "state": learned_kernel(*qlstm_keys["encoded"], query, history),
            "no_entanglers_history": learned_kernel(*no_entanglers["encoded"], query, history),
        },
        "QuLTSF": {
            "encoded": learned_kernel("pure_state", amplitude_coordinates(model["QuLTSF"], windows),
                                      query, history),
        },
    }
    shared = {
        "gru_rbf": learned_kernel("rbf", gru, query, history),
        "window_rbf": learned_kernel("rbf", windows, query, history),
        "cue_rbf": learned_kernel("rbf", windows[:, [-1 - delay]], query, history),
        "recency": np.zeros(len(query)),
    }
    point = {"QRC": forecasters.ridge.predict(qrc_features),
             "QLSTM": qlstm[:, 0], "QuLTSF": qultsf[:, 0].numpy()}
    for name in MODELS:
        residuals = episode.target - (point[name].astype(float) * forecasters.scale + forecasters.center)
        scores = {name: values.reshape(batch.labels.shape) for name, values in (keys[name] | shared).items()}
        yield name, residuals[:, None], scores


def tune(forecasters, delay, batch, series_count):
    totals = {}
    gains = np.asarray(GAIN)[:, None, None]
    for index in range(series_count):
        episode = episodes(MEMORY_SIZE + TEST_QUERIES, VALIDATION_START_SEED + index, shifted=True)
        for model in forecasters.values():
            for architecture, residual, keys in retrieval(episode, model, delay, True, batch):
                target = residual[batch.targets, 0]
                for method, kernel in keys.items():
                    corrections = ranked_corrections(batch, residual, kernel, TEMPERATURES)[..., 0]
                    cross = np.einsum("t,tkp->kp", target, corrections) / len(target)
                    squared = np.einsum("tkp,tkp->kp", corrections, corrections) / len(target)
                    key = architecture, method
                    totals[key] = totals.get(key, 0) + np.mean(target**2) - 2 * gains * cross + gains**2 * squared

    choices, rows = {}, []
    for (model, method), scores in totals.items():
        gain, k, t = np.unravel_index(scores.argmin(), scores.shape)
        choices[model, method] = GAIN[gain], k, t
        rows.append({"model": model, "method": method, "gain": GAIN[gain], "neighbors": NEIGHBORS[k],
                     "temperature": TEMPERATURES[t], "validation_mse": scores[gain, k, t] /
                     (series_count * len(forecasters))})
    return choices, pd.DataFrame(rows)


def test(forecasters, delay, batch, choices, count):
    rows = []
    for index in range(count):
        series_seed = TEST_START_SEED + index
        episode = episodes(MEMORY_SIZE + TEST_QUERIES, series_seed, shifted=True)
        scale = episode.target[batch.targets].std()
        same_regime = episode.regime[batch.targets, None] == episode.regime[batch.labels]
        for seed, model in forecasters.items():
            for informative in (True, False):
                condition = "informative" if informative else "placebo"
                for architecture, residual, keys in retrieval(episode, model, delay, informative, batch):
                    base = residual[batch.targets, 0]
                    row = {"delay": delay, "series": series_seed, "seed": seed, "condition": condition,
                           "model": architecture}
                    rows.append({**row, "method": "none", "settings": "baseline",
                                 "nrmse": np.sqrt(np.mean(base**2)) / scale,
                                 "regime_match_at_32": np.nan, "donor_nrmse": np.nan})
                    for method, kernel in keys.items():
                        order = neighbor_order(batch, kernel)
                        top = order[:, :NEIGHBOR_K]
                        match = np.take_along_axis(same_regime, top, axis=1).mean()
                        donor_errors = residual[np.take_along_axis(batch.labels, top, axis=1), 0] - base[:, None]
                        diagnostics = {"regime_match_at_32": match,
                                       "donor_nrmse": np.sqrt(np.mean(donor_errors**2)) / scale}
                        corrections = ranked_corrections(batch, residual, kernel, TEMPERATURES,
                                                         order=order)[..., 0]
                        for settings, reference in (("matched", DYNAMIC_REFERENCE[architecture]), ("tuned", method)):
                            gain, k, t = choices[architecture, reference]
                            final = base - gain * corrections[:, k, t]
                            rows.append({**row, **diagnostics, "method": method, "settings": settings,
                                         "nrmse": np.sqrt(np.mean(final**2)) / scale})
    return pd.DataFrame(rows)


def run(delay, output, args):
    batch = event_memory()
    train = episodes(TRAIN_EPISODES, TRAIN_SEED, shifted=False)
    print(f"Training point forecasters for delay {delay}", flush=True)
    fitted = {seed: fit_forecasters(train, delay, seed, args.epochs) for seed in MODEL_SEEDS}
    print(f"Selecting settings on {args.validation_series} independent series", flush=True)
    chosen, validation = tune(fitted, delay, batch, args.validation_series)
    print(f"Scoring {args.test_series} independent paired test series", flush=True)
    metrics = test(fitted, delay, batch, chosen, args.test_series)
    output.mkdir(parents=True, exist_ok=True)
    validation.assign(delay=delay).to_csv(output / "selected.csv", index=False)
    metrics.to_csv(output / "metrics.csv", index=False)
    manifest = {
        "delay": delay, "model_seeds": MODEL_SEEDS, "train_seed": TRAIN_SEED,
        "validation_start_seed": VALIDATION_START_SEED, "test_start_seed": TEST_START_SEED,
        "train_episodes": TRAIN_EPISODES, "validation_series": args.validation_series,
        "test_series": args.test_series, "epochs": args.epochs, "memory_size": MEMORY_SIZE,
        "test_queries_per_series": TEST_QUERIES, "lookback": LOOKBACK,
        "autoregression": AUTOREGRESSION, "cue_amplitude": CUE_AMPLITUDE, "cue_noise": CUE_NOISE,
        "target_noise": TARGET_NOISE, "regime_shift": REGIME_SHIFT, "neighbor_k": NEIGHBOR_K,
        "tuning_condition": "informative", "matched_reference": DYNAMIC_REFERENCE,
        "primary_contrasts": PRIMARY_CONTRASTS,
    }
    (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")


def paired_intervals(metrics):
    rows = []
    detailed = metrics[metrics.settings.isin(("matched", "tuned"))]
    for (model, settings), group in detailed.groupby(["model", "settings"]):
        by_series = group.groupby(["series", "delay", "condition", "method"]).nrmse.mean().unstack("method")
        baseline = "encoded" if model == "QuLTSF" else "state"
        contrasts = [(name, baseline) for name in BASELINE_KEYS]
        if model in PRIMARY_CONTRASTS:
            contrasts.insert(0, PRIMARY_CONTRASTS[model])
        for method, reference in contrasts:
            differences = (by_series[method] - by_series[reference]).unstack(["delay", "condition"])
            rng = np.random.default_rng(20260630)
            n = len(differences)
            sample = rng.integers(n, size=(4000, n))

            comparisons, interactions = {}, {}
            for delay in DELAYS:
                informative = differences[delay, "informative"]
                placebo = differences[delay, "placebo"]
                interactions[delay] = informative - placebo
                comparisons[str(delay), "informative"] = informative
                comparisons[str(delay), "placebo"] = placebo
                comparisons[str(delay), "informative_minus_placebo"] = interactions[delay]
            comparisons["8-1", "informative_minus_placebo"] = interactions[8] - interactions[1]
            for (delay, contrast), values in comparisons.items():
                data = values.to_numpy()
                low, high = np.quantile(data[sample].mean(axis=1), [0.025, 0.975])
                rows.append({"model": model, "settings": settings, "method": method, "reference": reference,
                             "delay": delay, "condition": contrast, "delta_nrmse": data.mean(),
                             "ci95_lower": low, "ci95_upper": high})
    return pd.DataFrame(rows)


def plot_summary(summary, output):
    import matplotlib.pyplot as plt

    labels = {
        "state": "Fidelidade", "coherent_diagonal": "Diagonal coerente",
        "dephased_history": "Histórico desfasado", "no_entanglers_history": "Histórico sem CNOTs",
        "encoded": "Fidelidade das amplitudes", "gru_rbf": "GRU + RBF",
        "window_rbf": "Janela + RBF", "cue_rbf": "Posição da pista + RBF", "none": "Sem correção",
    }
    methods = {"QRC": ("coherent_diagonal", "dephased_history"), "QLSTM": ("state", "no_entanglers_history"),
               "QuLTSF": ("encoded",)}
    styles = (("#1d4e78", "o", "-"), ("#bd5625", "s", "--"))
    shared = (
        ("gru_rbf", "#805297", "D", "-."), ("window_rbf", "#397861", "^", "--"),
        ("cue_rbf", "#67727a", "x", ":"), ("none", "#888888", "", ":"),
    )
    fig, axes = plt.subplots(2, 3, sharex=True, sharey="row", figsize=(13, 6.8), layout="constrained")
    informative = summary[summary.condition.eq("informative")]
    for column, model in enumerate(MODELS):
        rows = informative[informative.model.eq(model)]
        axes[0, column].set_title(model, loc="left", fontweight="bold")
        primary = [(name, *style, "matched") for name, style in zip(methods[model], styles)]
        baselines = [(*method, "baseline" if method[0] == "none" else "tuned") for method in shared]
        for name, color, marker, linestyle, settings in primary + baselines:
            points = rows[rows.method.eq(name) & rows.settings.eq(settings)].sort_values("delay")
            for row, measure in enumerate(("nrmse", "regime_match_at_32")):
                if row == 1 and name == "none":
                    continue
                values = points[measure] * (100 if row == 1 else 1)
                axes[row, column].plot(points.delay, values, marker=marker, color=color,
                                       linestyle=linestyle, label=labels[name])
        for ax in axes[:, column]:
            ax.grid(axis="y", alpha=0.22)
            ax.set_xticks(DELAYS)
        axes[1, column].axhline(50, color="#aaaaaa", linewidth=1)
        axes[0, column].legend(fontsize=8, loc="best", frameon=False)
        axes[1, column].set_xlabel("Passos entre a pista e a previsão")
    axes[0, 0].set_ylabel("NRMSE no teste")
    axes[1, 0].set_ylabel("Vizinhos do mesmo regime no top 32 (%)")
    for extension in ("png", "pdf"):
        fig.savefig(output / f"delayed_cue.{extension}", dpi=180)
    plt.close(fig)


def report(root):
    metrics = pd.concat([pd.read_csv(root / f"lag-{delay}" / "metrics.csv") for delay in DELAYS],
                        ignore_index=True)
    keys = ["delay", "condition", "model", "method", "settings"]
    if metrics.duplicated([*keys, "series", "seed"]).any() or not np.isfinite(metrics.nrmse).all():
        raise ValueError("Invalid or duplicated test results.")
    summary = metrics.groupby([*keys, "series"])[["nrmse", "regime_match_at_32", "donor_nrmse"]].mean()
    summary = summary.groupby(keys).mean().reset_index()
    summary.to_csv(root / "summary.csv", index=False)
    paired_intervals(metrics).to_csv(root / "paired_intervals.csv", index=False)
    plot_summary(summary, root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--delay", type=int, choices=DELAYS)
    actions.add_argument("--report", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--validation-series", type=int, default=VALIDATION_SERIES)
    parser.add_argument("--test-series", type=int, default=TEST_SERIES)
    args = parser.parse_args()
    if args.report:
        report(args.report)
    elif args.output is None:
        parser.error("A delay run requires --output.")
    elif min(args.epochs, args.validation_series, args.test_series) < 1:
        parser.error("Epoch and series counts must be positive.")
    else:
        with threadpool_limits(limits=1):
            torch.set_num_threads(1)
            run(args.delay, args.output, args)


if __name__ == "__main__":
    main()
