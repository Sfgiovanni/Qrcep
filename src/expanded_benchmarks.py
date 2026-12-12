"""Score additional held-out participants with the archived evaluation settings."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import architecture_experiments as architecture
import similarity_experiments as similarity
from qlstm_experiments import SPECS
from ratl_comparison import NEIGHBORS, TEMPERATURES

STUDIES = ("architecture-ablation", "similarity-ablation", "ibm-noise", "qrc-coherence", "deepseek-indexer")
CHUNK_SIZE = 12


@dataclass
class Context:
    dataset: str
    horizons: tuple
    period: float
    unit: str
    memory_size: int
    seeds: tuple
    readouts: dict
    test: dict
    models: dict
    choices: dict
    ablation_models: dict | None = None
    indexers: dict | None = None
    ibm_fitted: dict | None = None
    compact_qrc: bool = False


CONTEXT = None


def init_worker(context):
    global CONTEXT
    CONTEXT = context


def load_selection(study, dataset, period, *, root=Path("results")):
    selection = pd.read_csv(root / study / dataset / "selected.csv")
    choices = {}
    for x in selection.itertuples(index=False):
        h = round(x.horizon / period)
        if study in ("architecture-ablation", "ibm-noise"):
            key = h, x.memory, x.model, x.representation
        else:
            index = 0 if study == "qrc-coherence" else similarity.MODELS.index(x.model)
            key = h, x.memory, x.representation, x.similarity, index
        temperature = 0 if pd.isna(x.temperature) else TEMPERATURES.index(x.temperature)
        choices[key] = x.gamma, NEIGHBORS.index(x.neighbors), temperature
    if study == "deepseek-indexer":
        from indexer_experiments import GRU_KEY, INDEXER_SIMILARITY, MATCHED_KEY

        choices.update({(h, m, MATCHED_KEY, INDEXER_SIMILARITY, index): value
                        for (h, m, key, _, index), value in list(choices.items()) if key == GRU_KEY})
    return choices, selection


def architecture_models(models):
    controls = {}
    for name in ("no_entanglers", "no_circuit"):
        adjusted = deepcopy(models["QLSTM"])
        permutation = adjusted.quantum.permutation
        permutation.copy_(torch.arange(len(permutation)))
        if name == "no_circuit":
            with torch.no_grad():
                adjusted.quantum.rotations.zero_()
        controls[name] = adjusted
    return models | controls


def case_rows(subjects, context, builder):
    for subject in subjects:
        values = context.test[subject]
        for seed in context.seeds:
            yield subject, seed, builder(subject, seed, values)


def score_selected_similarity(cases, horizons, readouts, memory_size, choices, *, compact_qrc=False):
    """Use the archived settings directly when scoring the enlarged test set."""
    from datasets import chronological_splits

    rows = []
    for subject, seed, case in cases:
        start = chronological_splits(len(case.values))[-1]
        observed = case.values[start:][np.isfinite(case.values[start:])]
        scale = observed.std()
        for key, batch, scores, temperatures in similarity.similarity_batches(
                case, horizons, readouts, memory_size, False, compact_qrc=compact_qrc):
            h, memory, representation, metric = key
            residuals = case.residuals[h]
            base = residuals[batch.targets]
            order = similarity.neighbor_order(batch, scores)
            chosen = np.take_along_axis(np.where(batch.valid, scores, -np.inf), order, axis=1)
            valid = np.isfinite(chosen)
            labels = np.take_along_axis(batch.labels, order, axis=1)
            errors = np.where(valid[..., None], residuals[labels], 0.)
            settings = np.array([choices[(*key, i)] for i in range(len(similarity.MODELS))])
            gain, neighbors, temperature = settings.T
            counts = np.minimum(np.array(NEIGHBORS)[neighbors.astype(int)], valid.sum(axis=1, keepdims=True))
            keep = np.arange(len(order[0]))[None, :, None] < counts[:, None, :]
            highest = np.where(valid.any(axis=1, keepdims=True), chosen.max(axis=1, keepdims=True), 0.)
            tau = np.asarray(temperatures, dtype=chosen.dtype)[temperature.astype(int)]
            weights = np.exp((chosen - highest)[..., None] / tau)
            weights = np.where(keep, weights, 0.)
            totals = np.cumsum(weights, axis=1)[:, -1]
            weighted = np.cumsum(errors * weights, axis=1)[:, -1]
            delta = np.divide(weighted, totals, out=np.zeros_like(base), where=totals > 0)
            corrected = np.sqrt(np.mean((base - delta * gain)**2, axis=0))
            original = np.sqrt(np.mean(base**2, axis=0))
            for i, model in enumerate(similarity.MODELS):
                info = {"subject": subject, "seed": seed, "model": model, "horizon": h,
                        "memory": memory, "n_test": len(batch.targets)}
                if metric == "recency":
                    rows.append({**info, "representation": "none", "similarity": "none",
                                 "rmse": original[i], "nrmse": original[i] / scale})
                rows.append({**info, "representation": representation, "similarity": metric,
                             "rmse": corrected[i], "nrmse": corrected[i] / scale})
    return pd.DataFrame(rows)


def score_slice(study, subjects):
    x = CONTEXT
    arguments = x.horizons, x.readouts, x.memory_size, x.choices[study]
    if study == "architecture-ablation":
        cases = case_rows(subjects, x, lambda _, s, v: architecture.make_case(
            v, x.ablation_models[s], x.horizons, s, x.readouts))
        return architecture.test_cases(cases, *arguments)
    if study == "ibm-noise":
        import ibm_noise_experiments as ibm

        cases = case_rows(subjects, x, lambda name, s, v: ibm.make_case(
            v, name, s, x.ibm_fitted[s], x.horizons, x.readouts, 1024))
        return ibm.test_cases(cases, *arguments)
    if study == "qrc-coherence":
        import qrc_coherence_experiments as coherence

        cases = case_rows(subjects, x, lambda _, s, v: coherence.make_case(v, x.horizons, s, x.readouts))
        return coherence.score(cases, *arguments)

    cases = case_rows(subjects, x, lambda _, s, v: similarity.forecast_case(v, x.models[s], x.horizons, s, x.readouts))
    if study == "deepseek-indexer":
        from indexer_experiments import indexer_corrections

        provider = partial(indexer_corrections, indexers=x.indexers)
        return similarity.score(cases, *arguments, correction_provider=provider), None
    return score_selected_similarity(cases, *arguments, compact_qrc=x.compact_qrc), None


def score_task(study, subjects, path):
    metrics, neighbors = score_slice(study, subjects)
    for frame in (metrics, neighbors):
        if frame is not None:
            frame["horizon"] *= CONTEXT.period
            frame["horizon_unit"] = CONTEXT.unit
    if neighbors is not None and study in ("architecture-ablation", "qrc-coherence"):
        neighbors["dataset"] = CONTEXT.dataset
    result = (metrics, neighbors)
    pending = path.with_suffix(".pending")
    pd.to_pickle(result, pending)
    pending.replace(path)
    return len(subjects)


def train_seed(seed, development, horizons, epochs):
    torch.set_num_threads(1)
    return seed, similarity.train_models(development, horizons, seed, epochs)


def prepare_ibm(seed, development, horizons, readouts, epochs, models):
    import ibm_noise_experiments as ibm

    torch.set_num_threads(1)
    return seed, ibm.train_for_seed(development, horizons, seed, readouts, epochs, 1024,
                                   ibm.load_device(), frozen_models=models)


def train_or_load(development, context, output, jobs, epochs):
    # Checkpoints contain weights only and are specific to the frozen development
    # traces. Test signals and test scores never enter this cache.
    model_file = output / "trained_models.pt"
    if model_file.exists():
        state = torch.load(model_file, weights_only=True)
        models = {s: {name: factory(len(context.horizons)) for name, factory in similarity.LEARNED.items()}
                  for s in context.seeds}
        for seed, by_model in models.items():
            for name, model in by_model.items():
                model.load_state_dict(state[seed][name])
                model.eval()
        return models
    with ProcessPoolExecutor(max_workers=min(jobs, len(context.seeds)), mp_context=get_context("fork")) as pool:
        futures = [pool.submit(train_seed, s, development, context.horizons, epochs) for s in context.seeds]
        models = dict(f.result() for f in futures)
    state = {seed: {name: model.state_dict() for name, model in fitted.items()} for seed, fitted in models.items()}
    pending = model_file.with_suffix(".pending")
    torch.save(state, pending)
    pending.replace(model_file)
    return models


def finalize(study, dataset, shards, output, cohort, selection, ibm_info, *, rescored_original=False):
    archive = Path("results") / study / dataset
    output.mkdir(parents=True, exist_ok=True)
    chunks = [pd.read_pickle(shard) for shard in shards]
    frames = [part[0] for part in chunks]
    if not rescored_original:
        frames.insert(0, pd.read_csv(archive / "metrics.csv", dtype={"subject": str}))
    metrics = pd.concat(frames, ignore_index=True)
    key = ["subject", "seed", "model", "horizon", "horizon_unit", "memory", "representation", "similarity"]
    if "settings" in metrics:
        key.append("settings")
    expected = set(cohort["original_test"]) | set(cohort["new_test"])
    if metrics.duplicated(key).any() or set(metrics.subject) != expected or not np.isfinite(metrics.nrmse).all():
        raise ValueError(f"Invalid case coverage for {study}/{dataset}.")
    groups = [column for column in key if column not in ("subject", "seed")]
    # Each record in a suite sees the same contrast grid after averaging seeds.
    if not metrics.groupby(groups).subject.nunique().eq(len(expected)).all():
        raise ValueError(f"Incomplete paired contrasts for {study}/{dataset}.")
    summary = metrics.groupby([*groups, "subject"])[["rmse", "nrmse"]].mean().groupby(groups).mean()
    metrics.to_csv(output / "metrics.csv", index=False)
    summary.reset_index().assign(dataset=dataset).to_csv(output / "summary.csv", index=False)
    selection.to_csv(output / "selected.csv", index=False)
    if chunks[0][1] is not None:
        original_neighbors = pd.read_csv(archive / "neighbors.csv", dtype={"subject": str})
        pd.concat([original_neighbors, *(part[1] for part in chunks)], ignore_index=True).to_csv(
            output / "neighbors.csv", index=False)
    if ibm_info is not None:
        (output / "circuits.json").write_text(json.dumps(ibm_info, indent=2) + "\n")
    metadata = json.loads((archive / "run.json").read_text())
    metadata.update(test=[*cohort["original_test"], *cohort["new_test"]],
                    original_test=cohort["original_test"], new_test=cohort["new_test"],
                    archived_model_settings=True, selection_data="original development")
    if rescored_original:
        metadata["state_fidelity_computation"] = "exact QRC input-memory product factorization"
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"{study}/{dataset}: verified {len(expected)} participants and {len(metrics)} scores", flush=True)


def run(args):
    dataset = args.dataset
    horizons, period, horizon_column, size, _ = SPECS[dataset]
    unit = horizon_column.split("_")[-1]
    baseline = json.loads((Path("results/architecture-ablation") / dataset / "run.json").read_text())
    cohort = json.loads((args.bundles / f"{dataset}.json").read_text())
    if baseline["development"] != cohort["development"] or baseline["test"] != cohort["original_test"]:
        raise ValueError("The extension must retain the original development and test participants.")
    if set(cohort["development"]) & (set(cohort["original_test"]) | set(cohort["new_test"])):
        raise ValueError("Test participants overlap with development.")
    with np.load(args.bundles / f"{dataset}.npz", allow_pickle=False) as bundle:
        development = {name: bundle[name] for name in cohort["development"]}
        test = {name: bundle[name] for name in cohort["new_test"]}
        if args.compact_qrc:
            test.update({name: bundle[name] for name in cohort["original_test"]})
    seed = tuple(baseline["seeds"])
    settings = {study: load_selection(study, dataset, period) for study in args.studies}
    choices = {study: choices for study, (choices, _) in settings.items()}
    x = Context(dataset, horizons, period, unit, size, seed, similarity.qrc_readouts(dataset, horizons),
                test, {}, choices, compact_qrc=args.compact_qrc)
    key = hashlib.sha256((args.bundles / f"{dataset}.npz").read_bytes()).hexdigest()[:16]
    cache = args.work / f"{dataset}-{key}"
    cache.mkdir(parents=True, exist_ok=True)
    subjects = list(test)
    block = args.block_size
    slices = [subjects[start:start + block] for start in range(0, len(subjects), block)]
    suffix = "-compact" if args.compact_qrc else ""
    if block != CHUNK_SIZE:
        suffix += f"-block{block}"
    paths = {study: [cache / f"{study}{suffix}-{i:04d}.pkl" for i in range(len(slices))]
             for study in args.studies}
    pending_studies = {study for study, files in paths.items() if not all(path.exists() for path in files)}
    if pending_studies - {"qrc-coherence"}:
        x.models = train_or_load(development, x, cache, args.workers, baseline["epochs"])
    if "architecture-ablation" in pending_studies:
        x.ablation_models = {s: architecture_models(model) for s, model in x.models.items()}
    if "deepseek-indexer" in pending_studies:
        from indexer_experiments import ResidualIndexer, fit_indexer

        indexer_file = cache / "indexers.pt"
        if indexer_file.exists():
            state = torch.load(indexer_file, weights_only=True)
            features = x.models[x.seeds[0]]["GRU"].recurrent.hidden_size
            x.indexers = {h: ResidualIndexer(features) for h in x.horizons}
            for h, indexer in x.indexers.items():
                indexer.load_state_dict(state[h])
                indexer.eval()
        else:
            train = [(name, s, similarity.forecast_case(v, x.models[s], x.horizons, s, x.readouts))
                     for name, v in development.items() for s in x.seeds]
            manifest = json.loads((Path("results/deepseek-indexer") / dataset / "run.json").read_text())
            epochs = manifest["indexer"]["epochs"]
            x.indexers = {h: fit_indexer(train, h, x.memory_size, x.seeds[0], epochs)[0] for h in x.horizons}
            pending = indexer_file.with_suffix(".pending")
            torch.save({h: model.state_dict() for h, model in x.indexers.items()}, pending)
            pending.replace(indexer_file)
        print(f"{dataset}: trained the original indexer configurations", flush=True)
    if "ibm-noise" in pending_studies:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(x.seeds)), mp_context=get_context("fork")) as pool:
            futures = [pool.submit(prepare_ibm, s, development, horizons, x.readouts, baseline["epochs"], x.models[s])
                       for s in x.seeds]
            x.ibm_fitted = dict(f.result() for f in futures)
        print(f"{dataset}: prepared FakeSherbrooke channels for all seeds", flush=True)
    print(f"{dataset}: frozen settings loaded, scoring {len(test)} records in this run", flush=True)

    done = {study: count for study, files in paths.items()
            for count in [sum(len(group) for path, group in zip(files, slices) if path.exists())]}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork"),
                             initializer=init_worker, initargs=(x,)) as pool:
        futures = {pool.submit(score_task, study, group, path): study for study, files in paths.items()
                   for group, path in zip(slices, files) if not path.exists()}
        for future in as_completed(futures):
            study = futures[future]
            done[study] += future.result()
            if done[study] % 120 == 0 or done[study] == len(test):
                print(f"{study}/{dataset}: {done[study]}/{len(test)} records scored", flush=True)

    for study, files in paths.items():
        ibm_info = None
        if study == "ibm-noise":
            if x.ibm_fitted is None:
                ibm_info = json.loads((Path("results") / study / dataset / "circuits.json").read_text())
            else:
                ibm_info = {str(s): fit[-1] for s, fit in x.ibm_fitted.items()}
        finalize(study, dataset, files, args.output / study / dataset, cohort, settings[study][1], ibm_info,
                 rescored_original=args.compact_qrc)
    (args.output / "cohorts").mkdir(parents=True, exist_ok=True)
    (args.output / "cohorts" / f"{dataset}.json").write_text(json.dumps(cohort, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=tuple(SPECS))
    parser.add_argument("--studies", nargs="+", choices=STUDIES, required=True)
    parser.add_argument("--bundles", type=Path, default=Path("/tmp/qrescp-expanded"))
    parser.add_argument("--work", type=Path, default=Path("/tmp/qrescp-expanded-work"))
    parser.add_argument("--output", type=Path, default=Path("results/expanded"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--block-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--compact-qrc", action="store_true",
                        help="Use exact factored QRC fidelity and re-score the original test participants.")
    args = parser.parse_args()
    if min(args.workers, args.block_size) < 1 or len(args.studies) != len(set(args.studies)):
        parser.error("Use positive worker and block sizes and distinct studies.")
    if args.compact_qrc and args.studies != ["similarity-ablation"]:
        parser.error("Use compact QRC fidelity in a standalone similarity-ablation run.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        run(args)


if __name__ == "__main__":
    main()
