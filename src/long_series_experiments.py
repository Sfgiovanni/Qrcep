"""Refit and evaluate the forecast-correction experiments on larger daily cohorts."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from functools import partial
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import architecture_experiments as architecture
import expanded_benchmarks as expanded
import indexer_experiments as indexer
import qrc_coherence_experiments as coherence
import similarity_experiments as similarity
import top_k_experiments as top_k
from long_series_data import SOURCES
from ratl_comparison import NEIGHBORS

STUDIES = (*expanded.STUDIES, "top-k")


def load_context(dataset, bundles, work):
    path = bundles / f"{dataset}.npz"
    meta = json.loads(path.with_suffix(".json").read_text())
    with np.load(path, allow_pickle=False) as bundle:
        development = {name: bundle[name] for name in meta["development"]}
        test = {name: bundle[name] for name in meta["test"]}
    if set(development) & set(test) or not development or not test:
        raise ValueError(f"Invalid development and test cohorts for {dataset}.")
    horizons = tuple(meta["horizons"])
    context = expanded.Context(dataset, horizons, 1, meta["horizon_unit"], meta["memory_size"], tuple(meta["seeds"]),
                               similarity.qrc_readouts(dataset, horizons), test, {}, {}, compact_qrc=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    cache = work / f"{dataset}-{digest}"
    cache.mkdir(parents=True, exist_ok=True)
    return context, meta, development, cache


def fit_noise_models(development, context, meta, cache, jobs):
    path = cache / "noise-models.pkl"
    if path.exists():
        return pd.read_pickle(path)
    checkpoints = {seed: cache / f"noise-seed-{seed}.pkl" for seed in context.seeds}
    fitted = {seed: pd.read_pickle(checkpoint) for seed, checkpoint in checkpoints.items() if checkpoint.exists()}
    with ProcessPoolExecutor(max_workers=min(jobs, len(context.seeds)), mp_context=get_context("fork")) as pool:
        futures = [pool.submit(expanded.prepare_ibm, seed, development, context.horizons, context.readouts,
                               meta["epochs"], context.models[seed]) for seed in context.seeds if seed not in fitted]
        for future in as_completed(futures):
            seed, model = future.result()
            store(model, checkpoints[seed])
            fitted[seed] = model
    store(fitted, path)
    return fitted


def tune_study(study, context, development):
    args = context.horizons, context.readouts, context.memory_size
    if study == "architecture-ablation":
        cases = expanded.case_rows(development, replace(context, test=development), lambda _, seed, values:
                                   architecture.make_case(values, context.ablation_models[seed], args[0], seed, args[1]))
        return (*architecture.tune(cases, *args), None)
    if study == "qrc-coherence":
        cases = expanded.case_rows(development, replace(context, test=development), lambda _, seed, values:
                                   coherence.make_case(values, args[0], seed, args[1]))
        return (*similarity.select(cases, *args, correction_provider=coherence.corrections, models=("QRC",)), None)
    if study == "ibm-noise":
        from ibm_noise_experiments import make_case, tune

        cases = expanded.case_rows(development, replace(context, test=development), lambda name, seed, values:
                                   make_case(values, name, seed, context.ibm_fitted[seed], args[0], args[1], 1024))
        return (*tune(cases, *args), None)
    cases = expanded.case_rows(development, replace(context, test=development), lambda _, seed, values:
                               similarity.forecast_case(values, context.models[seed], args[0], seed, args[1]))
    if study == "deepseek-indexer":
        training = list(cases)
        models, diagnostics = {}, []
        for horizon in context.horizons:
            models[horizon], stats = indexer.fit_indexer(training, horizon, context.memory_size, context.seeds[0],
                                                       indexer.INDEXER_EPOCHS)
            diagnostics.append({"horizon": horizon, **stats})
        provider = partial(indexer.indexer_corrections, indexers=models)
        choices, selection = similarity.select(training, *args, correction_provider=provider)
        matched = {(h, memory, indexer.MATCHED_KEY, indexer.INDEXER_SIMILARITY, model): choice
                   for (h, memory, key, _, model), choice in choices.items() if key == indexer.GRU_KEY}
        return choices | matched, selection, (models, diagnostics)
    provider = partial(similarity_corrections, compact_qrc=context.compact_qrc)
    return (*similarity.select(cases, *args, correction_provider=provider), None)


def similarity_corrections(case, horizons, readouts, memory_size, validation, *, compact_qrc):
    for key, batch, scores, temperatures in similarity.similarity_batches(
            case, horizons, readouts, memory_size, validation, compact_qrc=compact_qrc):
        yield key, batch.targets, similarity.ranked_corrections(batch, case.residuals[key[0]], scores, temperatures)


def store(value, path):
    pending = path.with_suffix(".pending")
    pd.to_pickle(value, pending)
    pending.replace(path)


def init_worker(context):
    expanded.init_worker(context)
    if "similarity-ablation" in context.choices:
        top_k.init_worker(replace(context, choices=context.choices["similarity-ablation"]))


def score_task(study, subjects, path):
    if study == "top-k":
        store((top_k.score_subjects(subjects), None), path)
        return len(subjects)
    return expanded.score_task(study, subjects, path)


def scope_tasks(studies, subjects, cache):
    block_size = expanded.CHUNK_SIZE
    blocks = [subjects[i:i + block_size] for i in range(0, len(subjects), block_size)]
    paths = {study: [cache / f"{study}-{i:04d}.pkl" for i in range(len(blocks))] for study in studies}
    return blocks, paths


def finalize(study, paths, root, meta, selection, diagnostics):
    output = root / study / meta["dataset"]
    output.mkdir(parents=True, exist_ok=True)
    chunks = [pd.read_pickle(path) for path in paths]
    metrics = pd.concat([frame for frame, _ in chunks], ignore_index=True)
    extra = ["settings"] if "settings" in metrics else []
    keys = [*top_k.KEYS, *extra]
    if study == "top-k":
        keys.append("neighbors")
    expected = len(meta["test"])
    if metrics.duplicated(keys).any() or set(metrics.subject) != set(meta["test"]) or not np.isfinite(metrics.nrmse).all():
        raise ValueError(f"Invalid test coverage for {study}/{meta['dataset']}.")
    group = [key for key in keys if key not in ("subject", "seed")]
    if not metrics.groupby(group).size().eq(expected * len(meta["seeds"])).all():
        raise ValueError(f"Incomplete paired comparisons for {study}/{meta['dataset']}.")
    if study == "top-k":
        metrics.to_csv(output / "metrics.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 3})
        meta = {**meta, "neighbors": NEIGHBORS, "memory": "online",
                "selection": "Vary K with validation-selected gamma and temperature fixed."}
    else:
        metrics.to_csv(output / "metrics.csv", index=False)
        mean = (metrics.groupby([*group, "subject"])[["rmse", "nrmse"]].mean().groupby(group).mean()
                .reset_index().assign(dataset=meta["dataset"]))
        mean.to_csv(output / "summary.csv", index=False)
        selection.assign(horizon_unit=meta["horizon_unit"]).to_csv(output / "selected.csv", index=False)
        if chunks[0][1] is not None:
            pd.concat([frame for _, frame in chunks], ignore_index=True).to_csv(output / "neighbors.csv", index=False)
    if study == "ibm-noise":
        (output / "circuits.json").write_text(json.dumps(diagnostics["circuits"], indent=2) + "\n")
        meta = {**meta, **{key: value for key, value in diagnostics.items() if key != "circuits"}}
    elif study == "deepseek-indexer":
        meta = {**meta, "indexer": diagnostics}
    (output / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{meta['dataset']}/{study}: verified {expected} holdout series and {len(metrics):,} scores", flush=True)


def run_dataset(dataset, args):
    context, meta, development, cache = load_context(dataset, args.bundles, args.work)
    studies = [study for study in args.study if not (args.output / study / dataset / "run.json").exists()]
    if not studies:
        return
    blocks, paths = scope_tasks(studies, list(context.test), cache)
    pending = [study for study, files in paths.items() if not all(path.exists() for path in files)]
    to_tune = list(dict.fromkeys("similarity-ablation" if study == "top-k" else study for study in studies))
    print(f"{dataset}: {len(development)} development, {len(context.test)} holdout, {len(studies)} studies", flush=True)
    missing_choices = [study for study in to_tune if not (cache / f"{study}-validation.pkl").exists()]
    needed = set(pending) | set(missing_choices)
    if needed - {"qrc-coherence"}:
        context.models = expanded.train_or_load(development, context, cache, args.workers, meta["epochs"])
    if "architecture-ablation" in needed:
        context.ablation_models = {seed: expanded.architecture_models(models) for seed, models in context.models.items()}
    if "ibm-noise" in needed:
        context.ibm_fitted = fit_noise_models(development, context, meta, cache, args.workers)
        print(f"{dataset}: FakeSherbrooke calibrated for {len(context.seeds)} seeds", flush=True)
    with ProcessPoolExecutor(max_workers=min(args.workers, max(1, len(missing_choices))),
                             mp_context=get_context("fork")) as pool:
        futures = {pool.submit(tune_study, study, context, development): study for study in missing_choices}
        for future in as_completed(futures):
            study = futures[future]
            store(future.result(), cache / f"{study}-validation.pkl")
            print(f"{dataset}/{study}: selected settings on development", flush=True)
    validation = {study: pd.read_pickle(cache / f"{study}-validation.pkl") for study in to_tune}
    context.choices = {study: payload[0] for study, payload in validation.items()}
    if "deepseek-indexer" in validation:
        context.indexers = validation["deepseek-indexer"][2][0]
    counts = {study: sum(len(block) for block, path in zip(blocks, files) if path.exists())
              for study, files in paths.items()}

    def write_study(study):
        selection, diagnostics = None, None
        if study != "top-k":
            _, selection, diagnostics = validation[study]
        if study == "deepseek-indexer":
            diagnostics = {"epochs": indexer.INDEXER_EPOCHS, "training": diagnostics[1]}
        if study == "ibm-noise":
            from ibm_noise_experiments import load_device

            device = load_device()
            fitted = context.ibm_fitted or pd.read_pickle(cache / "noise-models.pkl")
            diagnostics = {"backend": device.name, "calibration": device.calibration, "shots_per_observable": 1024,
                           "qiskit_versions": {p: version(p) for p in ("qiskit", "qiskit-aer", "qiskit-ibm-runtime")},
                           "circuits": {str(seed): model[-1] for seed, model in fitted.items()}}
        finalize(study, paths[study], args.output, meta, selection, diagnostics)

    for study in studies:
        if counts[study] == len(context.test):
            write_study(study)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork"),
                             initializer=init_worker, initargs=(context,)) as pool:
        futures = {pool.submit(score_task, study, block, path): study for study, files in paths.items()
                   for block, path in zip(blocks, files) if not path.exists()}
        for future in as_completed(futures):
            study = futures[future]
            counts[study] += future.result()
            if counts[study] == len(context.test):
                write_study(study)
            elif counts[study] % 120 == 0:
                print(f"{dataset}/{study}: {counts[study]}/{len(context.test)} series scored", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=tuple(SOURCES))
    parser.add_argument("--study", nargs="+", choices=STUDIES, default=STUDIES)
    parser.add_argument("--bundles", type=Path, default=Path("/tmp/qrescp-long-series/cohorts"))
    parser.add_argument("--work", type=Path, default=Path("/tmp/qrescp-long-series/work"))
    parser.add_argument("--output", type=Path, default=Path("results/long-series"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker.")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run_dataset(args.dataset, args)


if __name__ == "__main__":
    main()
