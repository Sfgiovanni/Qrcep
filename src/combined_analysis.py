"""Paired NRMSE tests on the eight real datasets used for point forecasting."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import paired_scores
import statistical_tests as stats

COHORTS = {"expanded": stats.REAL,
           "long-series": ("m4-daily", "m5-daily", "wikipedia-daily", "aus-weather")}
DATASETS = tuple(d for group in COHORTS.values() for d in group)
IDEAL, IBM = "architecture-ablation", "ibm-noise"
GAIN, CONTROL = "gain_vs_uncorrected", "classical_controls"


def read_pairs(path, study):
    """Validate the complete participant/series × seed × horizon grid before pooling."""
    meta = json.loads((path / "run.json").read_text())
    expected = pd.MultiIndex.from_product([meta["test"], meta["seeds"], meta["horizons"]],
                                          names=["subject", "seed", "horizon"]).sort_values()
    columns = [*expected.names, "model", "memory", "settings", "representation", "nrmse"]
    rows = pd.read_csv(path / "metrics.csv", usecols=columns, dtype={"subject": str})
    rows = rows[rows.memory.eq("online") & rows.settings.isin(["baseline", "tuned"])]
    for model in stats.QUANTUM:
        method = ("encoded" if model == "QuLTSF" else "state") if study == IDEAL else "ibm_shots"
        references = ["none", "gru_rbf", "window_rbf"] if study == IDEAL else ["none"]
        selected = rows[rows.model.eq(model) & rows.representation.isin([method, *references])]
        pairs = stats.pair_table(selected, index=list(expected.names))
        if not pairs.index.equals(expected) or set(pairs) != {method, *references}:
            raise ValueError(f"Incomplete pairs in {path} for {model}")
        yield model, method, references, pairs


def percentage_intervals(table, method, reference):
    """Bootstrap both percentage summaries with the same paired draws as the effect CI."""
    means = []
    for i, dataset in enumerate(DATASETS):
        values = table.xs(dataset)[[method, reference]].groupby("subject").mean().to_numpy()
        draws = stats.bootstrap_draws(len(values), i)
        # Split to limit temporary arrays for the large daily datasets.
        means.append(np.column_stack([x[draws].mean(axis=1) for x in values.T]))
    pooled = np.mean(means, axis=0)
    pct = 100 * (1 - pooled[:, 0] / pooled[:, 1])
    by_dataset = np.array(means)
    macro = 100 * (1 - (by_dataset[:, :, 0] / by_dataset[:, :, 1]).mean(axis=0))
    return (*np.quantile(pct, [.025, .975]), *np.quantile(macro, [.025, .975]))


def check_archived_gains(root, individual):
    for cohort in COHORTS:
        archived = pd.read_csv(root / cohort / "gains.csv")
        if cohort == "expanded":
            archived = archived[archived.test_cohort.eq("expanded")]
        archived = archived[archived.memory.eq("online") & archived.datasets.eq(1)]
        actual = individual[individual.family.eq(GAIN) & individual.scope.isin(COHORTS[cohort])]
        keys = ["study", "model", "scope"]
        cols = ["mean_reference", "mean_method", "gain_pct", "units"]
        pd.testing.assert_frame_equal(actual.set_index(keys)[cols].sort_index(),
                                      archived.set_index(keys)[cols].sort_index(), atol=1e-10, rtol=0)


def paired_groups(root, study, scores):
    if scores is not None:
        for dataset, model, data in paired_scores.load(scores, DATASETS, stats.QUANTUM):
            method = ("encoded" if model == "QuLTSF" else "state") if study == IDEAL else "ibm_shots"
            refs = ["none", "gru_rbf", "window_rbf"] if study == IDEAL else ["none"]
            yield dataset, model, method, refs, data[[*refs, study]].rename(columns={study: method})
    else:
        for cohort, datasets in COHORTS.items():
            for dataset in datasets:
                for row in read_pairs(root / cohort / study / dataset, study):
                    yield dataset, *row


def run(root, scores=None, output=None):
    tests = stats.PairedTests(real_datasets=DATASETS)
    intervals = {}
    for study in (IDEAL, IBM):
        groups = {}
        for dataset, model, method, refs, pairs in paired_groups(root, study, scores):
            groups.setdefault((model, method, tuple(refs)), {})[dataset] = pairs
        for (model, method, refs), frames in groups.items():
            table = pd.concat(frames, names=["dataset"])
            for ref in refs:
                tests.add(table, method, ref, study=study, model=model, settings="tuned", memory="online",
                          family=GAIN if ref == "none" else CONTROL, primary_scope="real")
                intervals[study, model, ref] = percentage_intervals(table, method, ref)
            print(f"Paired {study}, {model}", flush=True)

    report = tests.report()
    individual = report[report.datasets.eq(1)].copy()
    check_archived_gains(root, individual)
    main = report[report.scope.eq("real")].copy()
    for i, row in main.iterrows():
        key = row.study, row.model, row.reference
        subset = individual[(individual.study == row.study) & (individual.model == row.model)
                            & (individual.reference == row.reference)].set_index("scope").loc[list(DATASETS)]
        main.loc[i, ["gain_pct_ci95_lower", "gain_pct_ci95_upper",
                     "macro_pct_ci95_lower", "macro_pct_ci95_upper"]] = intervals[key]
        main.loc[i, "macro_pct"] = subset.gain_pct.mean()
        main.loc[i, "datasets_improved"] = int((subset.effect > 0).sum())
        # Sensitivity to clustering: enumerate every paired sign assignment at dataset level.
        for metric in ("effect", "gain_pct"):
            values = subset[metric].to_numpy()
            main.loc[i, f"dataset_{metric}_p_raw"] = stats.sign_flip(values, values.sum())[0]
    main["datasets_improved"] = main.datasets_improved.astype(int)
    for metric in ("effect", "gain_pct"):
        prefix = f"dataset_{metric}_p_"
        main[prefix + "holm"] = main.groupby("family")[prefix + "raw"].transform(
            lambda p: stats.holm(p.to_numpy()))
    out = output or root / "combined"
    out.mkdir(parents=True, exist_ok=True)
    main.to_csv(out / "paired_tests.csv", index=False)
    main[main.family.eq(GAIN)].to_csv(out / "gains.csv", index=False)
    individual.to_csv(out / "by_dataset.csv", index=False)
    info = {
        "datasets": DATASETS, "metric": "NRMSE, online memory, validation-selected settings",
        "unit": "Participant or series, averaged across paired seeds and horizons. Equal dataset weights.",
        "effect": "Mean reference minus mean corrected NRMSE. Positive values favor correction.",
        "gain_pct": "100 * effect / mean reference NRMSE",
        "macro_pct": "Mean of eight within-dataset percentage reductions",
        "intervals": "Pointwise 95% paired bootstrap within datasets, conditional on these datasets",
        "bootstrap_draws": stats.BOOTSTRAPS, "seed": stats.RNG_SEED,
        "p_raw": "Two-sided paired sign-flip test of weighted NRMSE differences by participant or series",
        "monte_carlo_draws": stats.MONTE_CARLO, "exact_threshold": stats.MAX_EXACT_UNITS,
        "dataset_effect_p_raw": "Sensitivity: exact sign flips of eight dataset mean NRMSE differences",
        "dataset_gain_pct_p_raw": "Sensitivity: exact sign flips of eight within-dataset percentage reductions",
        "adjustment": "Holm by family and analysis. Six gains, six controls. Separate per-dataset families of 48.",
        "limitations": "Related daily series may be dependent. Dataset tests assume independent, sign-symmetric differences under the null.",
        "conditions": {IDEAL: "ideal fidelity", IBM: "simulated FakeSherbrooke Pauli Z with 1024 shots"},
    }
    (out / "inference.json").write_text(json.dumps(info, indent=2) + "\n")
    print(main[["study", "model", "reference", "gain_pct", "gain_pct_ci95_lower", "gain_pct_ci95_upper",
                "p_holm", "dataset_effect_p_holm", "macro_pct", "dataset_gain_pct_p_holm"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--scores", type=Path, help="Use compact unit_scores.csv.gz instead of full experiment logs")
    parser.add_argument("--output", type=Path, help="Write to this directory instead of RESULTS/combined")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.results, args.scores, args.output)
