"""Run paired inference and summarize the four larger daily datasets."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import statistical_tests as stats
import top_k_experiments as top_k
from long_series_data import SOURCES
from long_series_experiments import STUDIES


def validate_benchmarks(root, datasets):
    cohorts = []
    step_grid = np.asarray(top_k.NEIGHBORS)
    for dataset in datasets:
        manifests = {study: json.loads((root / study / dataset / "run.json").read_text()) for study in STUDIES}
        anchor = manifests["similarity-ablation"]
        for study, meta in manifests.items():
            for item in ("test", "development", "seeds", "horizons", "window"):
                if meta[item] != anchor[item]:
                    raise ValueError(f"Mismatched {item} in {study}/{dataset}.")
        table = pd.read_csv(root / "top-k" / dataset / "metrics.csv.gz", dtype={"subject": str})
        counts = table.groupby(top_k.KEYS).neighbors.agg(["count", "nunique", "min", "max"])
        if not (counts["count"].eq(len(step_grid)) & counts["nunique"].eq(len(step_grid))
                & counts["min"].eq(step_grid.min()) & counts["max"].eq(step_grid.max())).all():
            raise ValueError(f"Incomplete K sweep for {dataset}.")
        tune = table.loc[table.neighbors.eq(table.validation_selected_k), [*top_k.KEYS, "nrmse"]]
        reference = root / "similarity-ablation" / dataset / "metrics.csv"
        disagreement = top_k.check_archived_scores(table, reference)
        if len(tune) != len(anchor["test"]) * len(anchor["seeds"]) * len(anchor["horizons"]) * 9 or disagreement > 1e-7:
            raise ValueError(f"Selected K disagrees with the similarity sweep for {dataset}: {disagreement:.3g}.")
        for study in STUDIES:
            if study == "top-k":
                continue
            path = root / study / dataset / "selected.csv"
            selection = pd.read_csv(path)
            if "horizon_unit" not in selection:
                selection.assign(horizon_unit=anchor["horizon_unit"]).to_csv(path, index=False)
        cohorts.append({"dataset": dataset, "source_series": anchor["raw_series_after_aggregation"],
                        "source_observations": anchor["raw_points_after_aggregation"],
                        "eligible_series": anchor["eligible_series"], "development_series": len(anchor["development"]),
                        "test_series": len(anchor["test"]), "days_per_series": anchor["window"],
                        "test_target_dates_per_series": anchor["window"] - anchor["test_start"],
                        "max_selected_k_nrmse_difference": disagreement})
        print(f"Verified all six protocols for {dataset}", flush=True)
    pd.DataFrame(cohorts).to_csv(root / "cohorts.csv", index=False)


def run(root):
    datasets = tuple(SOURCES)
    validate_benchmarks(root, datasets)
    top_k.summarize(root / "top-k", datasets)
    tests = stats.PairedTests(real_datasets=datasets)
    for study, test in (("architecture-ablation", stats.architecture_tests),
                        ("similarity-ablation", lambda r, t, d: stats.similarity_tests(r, t, d, fidelity_controls=True)),
                        ("ibm-noise", stats.noise_tests),
                        ("qrc-coherence and indexer", stats.supplementary_tests)):
        test(root, tests, datasets)
        print(f"Computed paired tests for {study}", flush=True)
    report = tests.report()
    keys = ["study", "family", "model", "memory", "settings", "metric", "contrast", "method", "reference", "scope"]
    if report.duplicated(keys).any():
        raise ValueError("Duplicate paired tests.")
    report = report.sort_values(keys)
    report.to_csv(root / "paired_tests.csv", index=False)
    report[report.tier.eq("primary")].to_csv(root / "primary_tests.csv", index=False)
    report[report.family.eq("gain_vs_uncorrected")].to_csv(root / "gains.csv", index=False)
    run_info = {"datasets": datasets, "metric": "NRMSE", "primary_memory": "online",
                "dataset_weights": "equal", "unit": "held-out series, averaged over seeds and horizons",
                "interval": "95% bootstrap by series within dataset", "bootstrap_draws": stats.BOOTSTRAPS,
                "test": "two-sided paired sign flip", "monte_carlo_draws": stats.MONTE_CARLO,
                "adjustment": "Holm within each family, scope, memory, setting and metric", "seed": stats.RNG_SEED}
    (root / "inference.json").write_text(json.dumps(run_info, indent=2) + "\n")
    print(f"Wrote {len(report)} paired comparisons", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/long-series"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.results)


if __name__ == "__main__":
    main()
