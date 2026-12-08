"""Test a DeepSeek-V4-inspired top-k indexer for causal residual retrieval."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from torch import nn

from datasets import SYNTHETIC, chronological_splits
from forecasting import standardize_history
from qlstm import make_windows
from qlstm_experiments import LOOKBACK, SPECS
from ratl_comparison import TEMPERATURES
from similarity_experiments import (
    neighborhoods,
    pair_indices,
    prepare_benchmark,
    ranked_corrections,
    score,
    select,
    vector_scores,
    write_results,
)

HEADS = 4
HEAD_SIZE = 8
TRAIN_QUERIES_PER_RECORD = 32
TRAIN_CANDIDATES = 64
INDEXER_EPOCHS = 12
GRU_KEY = "GRU hidden"
LEARNED_KEY = "Learned top-k"
MATCHED_KEY = "Learned top-k, matched settings"
WINDOW_KEY = "Observation window"
INDEXER_SIMILARITY = "indexer + rbf"


class ResidualIndexer(nn.Module):
    """A low-rank query projection and weighted ReLU dot-product heads."""

    def __init__(self, features):
        super().__init__()
        self.query = nn.Sequential(nn.Linear(features, HEAD_SIZE, bias=False),
                                   nn.Linear(HEAD_SIZE, HEADS * HEAD_SIZE, bias=False))
        self.key = nn.Linear(features, HEAD_SIZE, bias=False)
        self.head_weights = nn.Linear(features, HEADS, bias=False)

    def forward(self, queries, candidates):
        q = self.query(queries).reshape(-1, HEADS, HEAD_SIZE)
        k = self.key(candidates)
        weights = self.head_weights(queries)
        affinity = torch.einsum("bhd,bkd->bhk", q, k).relu()
        return (weights[..., None] * affinity).sum(dim=1)

    @torch.inference_mode()
    def score_pairs(self, embedding, origins, histories):
        x = torch.as_tensor(embedding, dtype=torch.float32)
        q = self.query(x).reshape(-1, HEADS, HEAD_SIZE).numpy()
        k = self.key(x).numpy()
        weights = self.head_weights(x).numpy()
        result = np.empty(len(origins), dtype=np.float32)
        for start in range(0, len(origins), 32768):
            part = slice(start, start + 32768)
            query, key = origins[part], histories[part]
            affinity = np.einsum("phd,pd->ph", q[query], k[key])
            result[part] = (weights[query] * np.maximum(affinity, 0)).sum(axis=1)
        return result


def examples(cases, horizon, memory_size):
    queries, candidates, distances, masks = [], [], [], []
    for _, _, case in cases:
        train_end, memory_end, _ = chronological_splits(len(case.values))
        stop = int(0.65 * len(case.values))
        residuals = case.residuals[horizon]
        scale = np.nanstd(residuals[train_end + horizon - 1:memory_end], axis=0)
        train_std = np.nanstd(case.values[:train_end])
        scale = np.maximum(np.where(np.isfinite(scale), scale, train_std), 0.05 * train_std + 1e-8)
        embedding = case.keys[GRU_KEY][1]
        for _, memory, batch in neighborhoods(case.values, (horizon,), memory_size, True,
                                               target_bounds=(memory_end, stop)):
            if memory != "online":
                continue
            rows = np.flatnonzero(batch.valid.any(axis=1))
            rows = rows[np.linspace(0, len(rows) - 1, min(TRAIN_QUERIES_PER_RECORD, len(rows)), dtype=int)]
            for row in rows:
                labels = batch.labels[row, batch.valid[row]]
                indices = np.linspace(0, len(labels) - 1, min(len(labels), TRAIN_CANDIDATES), dtype=int)
                labels = labels[indices]
                pad = TRAIN_CANDIDATES - len(labels)
                candidate = embedding[labels - horizon]
                error = (residuals[batch.targets[row]] - residuals[labels]) / scale
                queries.append(embedding[batch.origins[row]])
                candidates.append(np.pad(candidate, ((0, pad), (0, 0))))
                distances.append(np.pad(error**2, ((0, pad), (0, 0))))
                masks.append(np.arange(TRAIN_CANDIDATES) < len(labels))
    if not queries:
        raise ValueError(f"No causal indexer examples for horizon {horizon}.")
    return (torch.tensor(np.asarray(queries), dtype=torch.float32),
            torch.tensor(np.asarray(candidates), dtype=torch.float32),
            torch.tensor(np.asarray(distances), dtype=torch.float32),
            torch.tensor(np.asarray(masks)))


def fit_indexer(cases, horizon, memory_size, seed, epochs):
    queries, candidates, distances, valid = examples(cases, horizon, memory_size)
    # The teacher averages six distributions of residual utility. Its targets
    # use the query's observed residual only while fitting the indexer.
    teacher = (-distances).masked_fill(~valid[..., None], -torch.inf).softmax(dim=1).mean(dim=-1)
    torch.manual_seed(seed)
    model = ResidualIndexer(queries.shape[-1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    history = []
    for _ in range(epochs):
        total = 0.
        for rows in torch.randperm(len(queries)).split(128):
            logits = model(queries[rows], candidates[rows]).masked_fill(~valid[rows], -1e9)
            loss = -(teacher[rows] * logits.log_softmax(dim=-1)).sum(dim=-1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(rows)
        history.append(total / len(queries))
    return model.eval(), {"queries": len(queries), "first_loss": history[0], "last_loss": history[-1]}


def indexer_corrections(case, horizons, _readouts, memory_size, validation, *, indexers):
    embedding = case.keys[GRU_KEY][1]
    train_end, _, _ = chronological_splits(len(case.values))
    normalized, _, _ = standardize_history(case.values, train_end)
    windows = np.pad(make_windows(normalized, LOOKBACK), ((LOOKBACK - 1, 0), (0, 0)))
    batches = {(h, mode): batch for h, mode, batch in neighborhoods(case.values, horizons, memory_size, validation)}
    for horizon in horizons:
        group = {key: batch for key, batch in batches.items() if key[0] == horizon}
        origins, histories, inverse = pair_indices(group, len(case.values))
        gru = vector_scores(embedding, origins, histories)["rbf"]
        raw = vector_scores(windows, origins, histories)["rbf"]
        learned = indexers[horizon].score_pairs(embedding, origins, histories)
        residuals = case.residuals[horizon]
        for (h, memory), batch in group.items():
            indices = inverse[h, memory]
            zero = np.zeros(batch.labels.shape)
            yield (h, memory, "recent", "recency"), batch.targets, ranked_corrections(batch, residuals, zero, (1.,))
            yield (h, memory, WINDOW_KEY, "rbf"), batch.targets, ranked_corrections(
                batch, residuals, raw[indices], TEMPERATURES)
            yield (h, memory, GRU_KEY, "rbf"), batch.targets, ranked_corrections(
                batch, residuals, gru[indices], TEMPERATURES)
            # The indexer selects neighbors. The existing GRU RBF score still
            # supplies the softmax weights for the selected residuals.
            corrected = ranked_corrections(batch, residuals, learned[indices], TEMPERATURES,
                                            weight_scores=gru[indices])
            yield (h, memory, LEARNED_KEY, INDEXER_SIMILARITY), batch.targets, corrected
            if not validation:
                yield (h, memory, MATCHED_KEY, INDEXER_SIMILARITY), batch.targets, corrected


def run(dataset, bundles, output, epochs, indexer_epochs):
    benchmark = prepare_benchmark(dataset, bundles, epochs)
    development = list(benchmark.validation)
    indexers, training = {}, []
    for horizon in benchmark.horizons:
        indexers[horizon], stats = fit_indexer(development, horizon, benchmark.memory_size,
                                               benchmark.metadata["seeds"][0], indexer_epochs)
        training.append({"horizon": horizon * benchmark.period, **stats})
        print(f"Fitted indexer at horizon {horizon}: {stats['queries']} queries", flush=True)
    provider = partial(indexer_corrections, indexers=indexers)
    settings = (benchmark.horizons, benchmark.readouts, benchmark.memory_size)
    choices, selection = select(development, *settings, correction_provider=provider)
    del development
    matched = {(h, memory, MATCHED_KEY, INDEXER_SIMILARITY, model): choice
               for (h, memory, representation, _, model), choice in choices.items() if representation == GRU_KEY}
    choices.update(matched)
    print(f"Scoring held-out forecasts on {dataset}", flush=True)
    metrics = score(benchmark.holdout, *settings, choices, correction_provider=provider)
    benchmark.metadata["indexer"] = {"heads": HEADS, "head_size": HEAD_SIZE, "epochs": indexer_epochs,
        "query_cap_per_record_and_seed": TRAIN_QUERIES_PER_RECORD, "candidate_cap": TRAIN_CANDIDATES,
        "training_target_fraction": [0.5, 0.65], "parameters": sum(p.numel() for p in next(iter(indexers.values())).parameters()),
        "training": training}
    write_results(output, benchmark, selection, metrics)


def report(root):
    runs = [pd.read_csv(root / dataset / "summary.csv") for dataset in (*SPECS, *SYNTHETIC)]
    results = pd.concat(runs, ignore_index=True)
    columns = {"none": "base", "recent": "recent", WINDOW_KEY: "window_rbf", GRU_KEY: "gru_rbf",
               MATCHED_KEY: "indexer_matched", LEARNED_KEY: "indexer_tuned"}
    index = ["dataset", "model", "memory", "horizon", "horizon_unit"]
    comparison = results.pivot(index=index, columns="representation", values="nrmse").rename(columns=columns)
    comparison = comparison[list(columns.values())].reset_index()
    if not np.isfinite(comparison[list(columns.values())]).all().all():
        raise ValueError("Incomplete indexer experiment results.")
    comparison.to_csv(root / "comparison.csv", index=False)
    groups = ["model", "memory"]
    means = comparison.groupby(["dataset", *groups])[list(columns.values())].mean().reset_index()
    panels = [("all", means), ("real", means[means.dataset.isin(SPECS)]),
              ("synthetic", means[means.dataset.isin(SYNTHETIC)])]
    summary = pd.concat([frame.groupby(groups)[list(columns.values())].mean().reset_index().assign(scope=name)
                         for name, frame in panels], ignore_index=True)
    summary.to_csv(root / "aggregate.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dataset", choices=(*SPECS, *SYNTHETIC))
    mode.add_argument("--report", type=Path)
    parser.add_argument("--bundles", type=Path, default=Path("/tmp/qlstm-cohorts"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--indexer-epochs", type=int, default=INDEXER_EPOCHS)
    args = parser.parse_args()
    if args.report:
        report(args.report)
        return
    if args.output is None or min(args.epochs, args.indexer_epochs) < 1:
        parser.error("A dataset run requires --output and positive epoch counts.")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args.dataset, args.bundles, args.output, args.epochs, args.indexer_epochs)


if __name__ == "__main__":
    main()
