"""Check the current paper results with the Python standard library."""

import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "combined"
MODELS = {"QRC", "QLSTM", "QuLTSF"}
COUNTS = {"glucose": 13, "ptb-xl": 1904, "bidmc": 42, "chbmit": 12,
          "m4-daily": 2048, "m5-daily": 2048, "wikipedia-daily": 2048, "aus-weather": 2048}


def check(value, expected):
    if not math.isclose(float(value), float(expected), abs_tol=1e-10, rel_tol=1e-10):
        raise ValueError(f"Observed {value}, expected {expected}")


def read(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def verify():
    groups = defaultdict(dict)
    with gzip.open(RESULTS / "unit_scores.csv.gz", "rt", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            group = groups[row["dataset"], row["model"]]
            if row["subject"] in group:
                raise ValueError("Duplicate subject")
            group[row["subject"]] = row
    check(len(groups), 24)
    means = {}
    for name, count in COUNTS.items():
        for model in MODELS:
            group = groups[name, model]
            check(len(group), count)
            for method in ("architecture-ablation", "ibm-noise", "none", "gru_rbf", "window_rbf"):
                means[name, model, method] = mean(float(row[method]) for row in group.values())
    for file, count in (("by_dataset", 96), ("paired_tests", 12), ("gains", 6)):
        rows = read(RESULTS / f"{file}.csv")
        check(len(rows), count)
        check(len({(r["scope"], r["model"], r["study"], r["reference"]) for r in rows}), count)
        for row in rows:
            datasets = list(COUNTS) if row["scope"] == "real" else [row["scope"]]
            baseline, method = ([means[d, row["model"], k] for d in datasets]
                                for k in (row["reference"], row["study"]))
            check(row["units"], sum(COUNTS[d] for d in datasets))
            check(row["mean_reference"], mean(baseline))
            check(row["mean_method"], mean(method))
            check(row["gain_pct"], 100 * (1 - mean(method) / mean(baseline)))
            if "macro_pct" in row:
                check(row["macro_pct"], mean(100 * (1 - m / b) for m, b in zip(method, baseline)))
    top = defaultdict(list)
    for folder in ("expanded", "long-series"):
        for r in read(ROOT / "results" / folder / "top-k" / "summary.csv"):
            if r["dataset"] != "all_four":
                top[r["model"], r["similarity"], r["neighbors"]].append(float(r["nrmse"]))
    check(len(top), 45)
    for r in read(ROOT / "figures" / "top_k_all_eight.csv"):
        scores = top.pop((r["model"], r["similarity"], r["neighbors"]))
        check(len(scores), 8)
        check(r["nrmse"], mean(scores))
    check(len(top), 0)
    print("OK: 10,163 units, 6 gains, 12 joint tests, 96 dataset contrasts and 45 top-K means.")


if __name__ == "__main__":
    verify()
