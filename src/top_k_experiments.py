"""Measure held-out NRMSE as a function of the number of retrieved residuals."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import similarity_experiments as similarity
from datasets import chronological_splits
from expanded_benchmarks import Context, load_selection, train_or_load
from qlstm_experiments import SPECS
from ratl_comparison import NEIGHBORS, TEMPERATURES

MODELS = ("QRC", "QLSTM", "QuLTSF")
REPRESENTATIONS = {f"{model} {key}": model for model in MODELS for key in ("Z", "state")}
METRICS = ("fidelity", "rbf", "cosine")
KEYS = ["subject", "seed", "model", "horizon", "memory", "representation", "similarity"]
GROUPS = ["model", "memory", "representation", "similarity", "neighbors"]
CONTEXT = None


def init_worker(context):
    global CONTEXT
    CONTEXT = context


def score_subjects(subjects):
    ctx = CONTEXT
    rows = []
    for subject in subjects:
        values = ctx.test[subject]
        start = chronological_splits(len(values))[-1]
        observed = values[start:][np.isfinite(values[start:])]
        scale = observed.std()
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"Invalid test scale for {ctx.dataset}/{subject}.")
        for seed in ctx.seeds:
            case = similarity.forecast_case(values, ctx.models[seed], ctx.horizons, seed, ctx.readouts)
            batches = similarity.similarity_batches(case, ctx.horizons, ctx.readouts, ctx.memory_size, False,
                                                    compact_qrc=ctx.compact_qrc, memories=("online",),
                                                    representations=REPRESENTATIONS)
            for (horizon, memory, representation, metric), batch, scores, _ in batches:
                if metric not in METRICS:
                    continue
                model = REPRESENTATIONS[representation]
                model_index = similarity.MODELS.index(model)
                gamma, selected_k, tau = ctx.choices[horizon, memory, representation, metric, model_index]
                temperature = TEMPERATURES[tau]
                residuals = case.residuals[horizon][:, model_index:model_index + 1]
                base = residuals[batch.targets, 0]
                delta = similarity.ranked_corrections(batch, residuals, scores, (temperature,))[:, :, 0, 0]
                nrmse = np.sqrt(np.mean((base[:, None] - gamma * delta)**2, axis=0)) / scale
                baseline = np.sqrt(np.mean(base**2)) / scale
                rows.extend((subject, seed, model, horizon * ctx.period, memory, representation, metric, k,
                             ctx.unit, gamma, temperature, NEIGHBORS[selected_k], len(base), baseline, error)
                            for k, error in zip(NEIGHBORS, nrmse))
    columns = [*KEYS, "neighbors", "horizon_unit", "gamma", "temperature", "validation_selected_k",
               "n_test", "baseline_nrmse", "nrmse"]
    return pd.DataFrame(rows, columns=columns)


def check_archived_scores(metrics, reference):
    tuned = metrics.loc[metrics.neighbors.eq(metrics.validation_selected_k), [*KEYS, "nrmse"]]
    expected = []
    for chunk in pd.read_csv(reference, usecols=[*KEYS, "nrmse"], dtype={"subject": str}, chunksize=200_000):
        model = chunk.representation.map(REPRESENTATIONS)
        expected.append(chunk.loc[chunk.memory.eq("online") & chunk.similarity.isin(METRICS) & chunk.model.eq(model)])
    paired = tuned.merge(pd.concat(expected, ignore_index=True), on=KEYS, suffixes=("", "_archived"),
                        how="outer", validate="one_to_one")
    mismatch = (paired.nrmse - paired.nrmse_archived).abs()
    if not np.isfinite(mismatch).all():
        raise ValueError(f"Incomplete or non-finite comparison against {reference}.")
    return float(mismatch.max())


def run_dataset(dataset, args):
    horizons, period, horizon_column, memory_size, _ = SPECS[dataset]
    reference = args.expanded / "similarity-ablation" / dataset
    meta = json.loads((reference / "run.json").read_text())
    bundle_path = args.bundles / f"{dataset}.npz"
    with np.load(bundle_path, allow_pickle=False) as bundle:
        development = {name: bundle[name] for name in meta["development"]}
        test = {name: bundle[name] for name in meta["test"]}
    if set(development) & set(test):
        raise ValueError(f"Overlapping development and test cohorts for {dataset}.")
    choices, _ = load_selection("similarity-ablation", dataset, period, root=args.expanded)
    context = Context(dataset, tuple(horizons), period, horizon_column.split("_")[-1], memory_size,
                      tuple(meta["seeds"]), similarity.qrc_readouts(dataset, horizons), test, {}, choices,
                      compact_qrc="state_fidelity_computation" in meta)
    cache_key = hashlib.sha256(bundle_path.read_bytes()).hexdigest()[:16]
    cache = args.work / f"{dataset}-{cache_key}"
    cache.mkdir(parents=True, exist_ok=True)
    context.models = train_or_load(development, context, cache, args.workers, meta["epochs"])

    print(f"{dataset}: evaluating {len(test)} participants", flush=True)
    subjects = list(test)
    block_size = min(12, max(1, len(subjects) // args.workers))
    groups = [subjects[i:i + block_size] for i in range(0, len(subjects), block_size)]
    blocks = []
    completed = 0
    with ProcessPoolExecutor(max_workers=min(args.workers, len(groups)), mp_context=get_context("fork"),
                             initializer=init_worker, initargs=(context,)) as pool:
        futures = {pool.submit(score_subjects, group): len(group) for group in groups}
        for future in as_completed(futures):
            blocks.append(future.result())
            completed += futures[future]
            if completed % 120 == 0 or completed == len(subjects):
                print(f"{dataset}: {completed}/{len(subjects)} participants scored", flush=True)

    metrics = pd.concat(blocks, ignore_index=True).sort_values([*KEYS, "neighbors"])
    expected_rows = len(test) * len(context.seeds) * len(horizons) * len(MODELS) * len(METRICS) * len(NEIGHBORS)
    if len(metrics) != expected_rows or metrics.duplicated([*KEYS, "neighbors"]).any():
        raise ValueError(f"Incomplete K grid for {dataset}.")
    delta = check_archived_scores(metrics, reference / "metrics.csv")
    output = args.output / dataset
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output / "metrics.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 3})
    run = {"dataset": dataset, "test_participants": len(test), "seeds": meta["seeds"], "horizons": meta["horizons"],
           "horizon_unit": meta["horizon_unit"], "memory": "online", "neighbors": NEIGHBORS,
           "selection": "Vary K alone; freeze gamma and temperature selected on development for each method.",
           "archive": str(reference), "max_abs_nrmse_delta_at_validation_selected_k": delta}
    (output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(f"{dataset}: saved {len(metrics)} scores; max archived NRMSE delta {delta:g}", flush=True)


def summarize(output, dataset_names=SPECS):
    datasets = []
    for dataset in dataset_names:
        root = output / dataset
        if not (root / "run.json").exists():
            continue
        metrics = pd.read_csv(root / "metrics.csv.gz", dtype={"subject": str})
        subject = metrics.groupby(["subject", *GROUPS])[["nrmse", "baseline_nrmse"]].mean()
        by_dataset = subject.groupby(GROUPS).agg(nrmse=("nrmse", "mean"), baseline_nrmse=("baseline_nrmse", "mean"),
                                                 participants=("nrmse", "size"))
        datasets.append(by_dataset.assign(dataset=dataset).reset_index())
    frame = pd.concat(datasets, ignore_index=True)
    if len(datasets) == len(dataset_names):
        pooled = frame.groupby(GROUPS).agg(nrmse=("nrmse", "mean"), baseline_nrmse=("baseline_nrmse", "mean"),
                                          participants=("participants", "sum"))
        frame = pd.concat([frame, pooled.assign(dataset="all_four").reset_index()], ignore_index=True)
    frame[["dataset", *GROUPS, "participants", "nrmse", "baseline_nrmse"]].to_csv(output / "summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", choices=tuple(SPECS), default=tuple(SPECS))
    parser.add_argument("--expanded", type=Path, default=Path("results/expanded"))
    parser.add_argument("--bundles", type=Path, default=Path("/tmp/qrescp-expanded"))
    parser.add_argument("--work", type=Path, default=Path("/tmp/qrescp-expanded-work"))
    parser.add_argument("--output", type=Path, default=Path("results/expanded/top-k"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for dataset in args.dataset:
            run_dataset(dataset, args)
        summarize(args.output)


if __name__ == "__main__":
    main()
