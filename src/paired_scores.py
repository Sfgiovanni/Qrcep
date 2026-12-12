"""Build and validate compact NRMSE inputs for the joint statistical tests."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def export(root, output):
    from combined_analysis import COHORTS, IBM, IDEAL, read_pairs

    frames = []
    for cohort, datasets in COHORTS.items():
        for dataset in datasets:
            studies = []
            for study in (IDEAL, IBM):
                models = []
                for model, method, refs, pairs in read_pairs(root / cohort / study / dataset, study):
                    scores = pairs[[*refs, method]].groupby("subject").mean()
                    models.append(scores.rename(columns={method: study}).assign(model=model))
                studies.append(pd.concat(models).set_index("model", append=True))
            ideal, noisy = studies
            pd.testing.assert_series_equal(ideal.none, noisy.none, atol=1e-12, rtol=0)
            merged = ideal.join(noisy[[IBM]], validate="one_to_one").reset_index()
            # Only the within-dataset order is needed to replay the random draws.
            merged["subject"] = pd.factorize(merged.subject, sort=True)[0] + 1
            frames.append(merged.assign(dataset=dataset))
            print(f"Checked {dataset}", flush=True)
    output.parent.mkdir(exist_ok=True, parents=True)
    pd.concat(frames).to_csv(output, index=False, compression={"method": "gzip", "mtime": 0})


def load(path, datasets, models):
    scores = pd.read_csv(path, float_precision="round_trip")
    if set(scores.dataset) != set(datasets):
        raise ValueError("Unexpected datasets")
    for dataset in datasets:
        rows = scores[scores.dataset.eq(dataset)]
        groups = rows.groupby("model")
        if set(groups.groups) != set(models):
            raise ValueError(f"Missing models in {dataset}")
        for model in models:
            data = groups.get_group(model).drop(columns=["dataset", "model"]).set_index("subject")
            if not np.array_equal(data.index, np.arange(1, len(data) + 1)) or not np.isfinite(data.values).all():
                raise ValueError(f"Invalid paired scores for {dataset}/{model}")
            yield dataset, model, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/combined/unit_scores.csv.gz"))
    args = parser.parse_args()
    export(args.results, args.output)
