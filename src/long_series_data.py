"""Prepare reproducible held-out cohorts from four public daily time-series archives."""

import argparse
import csv
import hashlib
import io
import json
import subprocess
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from datasets import chronological_splits

SOURCES = {
    "m4-daily": {
        "reference": "https://zenodo.org/records/4656548",
        "files": {
            "Daily-train.csv": ("https://raw.githubusercontent.com/Mcompetitions/M4-methods/master/Dataset/Train/Daily-train.csv",
                                "4e75b56b708ce06e96d3e3644aecc46b"),
            "Daily-test.csv": ("https://raw.githubusercontent.com/Mcompetitions/M4-methods/master/Dataset/Test/Daily-test.csv",
                               "6cd0658568942c7fc16fde8cb4f0d69c"),
        },
    },
    "m5-daily": {
        "reference": "https://github.com/Nixtla/datasetsforecast/blob/main/datasetsforecast/m5.py",
        "files": {"m5-daily.zip": ("https://raw.githubusercontent.com/Nixtla/m5-forecasts/main/datasets/m5.zip",
                                   "333d81b51e52a6f7a20540a2f0f092bf")},
    },
    "wikipedia-daily": {
        "reference": "https://zenodo.org/records/4656080",
        "files": {"wikipedia-daily.zip": (
            ("https://huggingface.co/datasets/Monash-University/monash_tsf/resolve/main/data/"
             "kaggle_web_traffic_dataset_with_missing_values.zip?download=true"), "144bd663c10656115b2bab14c017c6a4")},
    },
    "aus-weather": {
        "reference": "https://forecastingdata.org/",
        "files": {"aus-weather.zip": (
            ("https://huggingface.co/datasets/Monash-University/monash_tsf/resolve/main/data/"
             "weather_dataset.zip?download=true"), "57155594af0883ccd5e63a5948976796")},
    },
}
HORIZONS = (1, 7, 14)
SEEDS = (11, 22, 33)
SELECTION_SEED = 20261211


def ensure_data(dataset, cache):
    cache.mkdir(parents=True, exist_ok=True)
    for name, (url, md5) in SOURCES[dataset]["files"].items():
        path = cache / name
        if path.exists():
            with path.open("rb") as artifact:
                if hashlib.file_digest(artifact, "md5").hexdigest() == md5:
                    continue
        pending = path.with_suffix(".pending")
        subprocess.run(["curl", "-fLsS", "--retry", "2", "--max-time", "240", url, "-o", str(pending)], check=True)
        with pending.open("rb") as artifact:
            if hashlib.file_digest(artifact, "md5").hexdigest() != md5:
                raise ValueError(f"Source checksum differs for {name}.")
        pending.replace(path)


def m4_series(cache):
    with (cache / "Daily-test.csv").open(newline="") as handle:
        future = {row[0]: row[1:] for row in list(csv.reader(handle))[1:]}
    with (cache / "Daily-train.csv").open(newline="") as handle:
        reader = csv.reader(handle)
        next(reader)
        for name, *raw in reader:
            train = ",".join(raw).rstrip(",")
            values = np.fromstring(",".join((train, *future[name])), sep=",")
            yield name, "daily", values


def m5_series(cache):
    # Sum across stores, so no product appears in both cohorts under different stores.
    with ZipFile(cache / "m5-daily.zip") as archive, archive.open("sales_train_evaluation.csv") as handle:
        header = pd.read_csv(handle, nrows=0).columns
    days = [name for name in header if name.startswith("d_")]
    with ZipFile(cache / "m5-daily.zip") as archive, archive.open("sales_train_evaluation.csv") as handle:
        sales = pd.read_csv(handle, usecols=["item_id", "dept_id", *days], dtype={day: np.int16 for day in days})
    by_item = sales.groupby(["item_id", "dept_id"], sort=True)[days].sum()
    for (name, department), values in zip(by_item.index, by_item.to_numpy()):
        yield name, department, values


def tsf_series(dataset, cache):
    with ZipFile(cache / f"{dataset}.zip") as archive:
        file, = [name for name in archive.namelist() if name.endswith(".tsf")]
        with io.TextIOWrapper(archive.open(file), encoding="cp1252") as handle:
            for line in handle:
                if line.strip() == "@data":
                    break
            for line in handle:
                name, label, raw = line.strip().split(":", 2)
                yield name, label if dataset == "aus-weather" else "pageviews", np.fromstring(
                    raw.replace("?", "nan"), sep=",")


def prepare(dataset, cache, output, length, development_count, test_count):
    ensure_data(dataset, cache)
    if dataset == "m4-daily":
        source = m4_series(cache)
    elif dataset == "m5-daily":
        source = m5_series(cache)
    else:
        source = tsf_series(dataset, cache)
    start, archive_end, test_start = chronological_splits(length)
    available, unique, exclusions, strata = {}, set(), Counter(), Counter()
    raw_points = raw_count = 0
    for name, label, values in source:
        raw_count += 1
        raw_points += len(values)
        if len(values) < length:
            exclusions["shorter_than_window"] += 1
            continue
        segment = np.asarray(values[-length:], dtype=np.float64)
        if not np.isfinite(segment).all():
            exclusions["missing_within_window"] += 1
            continue
        center, scale = segment[:start].mean(), segment[:start].std()
        if scale < 1e-10 or segment[test_start:].std() < 1e-10:
            exclusions["constant_prefix_or_test"] += 1
            continue
        standardized = (segment - center) / scale
        fingerprint = hashlib.sha256(standardized.tobytes()).digest()
        if fingerprint in unique:
            exclusions["duplicate_window"] += 1
            continue
        unique.add(fingerprint)
        available[name] = (label, standardized)
        strata[label] += 1
    if len(available) < development_count + test_count:
        raise ValueError(f"{dataset} has {len(available)} eligible series for {length} days; "
                         f"need {development_count + test_count}. Exclusions: {exclusions}")
    # The ordering depends only on the public ID and a fixed selection seed.
    order = sorted(available, key=lambda name: hashlib.sha256(f"{SELECTION_SEED}/{dataset}/{name}".encode()).digest())
    development, test = order[:development_count], order[development_count:development_count + test_count]
    output.mkdir(parents=True, exist_ok=True)
    keep = development + test
    np.savez_compressed(output / f"{dataset}.npz", development=development, test=test,
                        **{name: available[name][1] for name in keep})
    meta = {
        "dataset": dataset, "source": SOURCES[dataset], "development": development, "test": test,
        "horizons": HORIZONS, "horizon_unit": "days", "memory_size": 200, "seeds": SEEDS, "epochs": 12,
        "raw_series_after_aggregation": raw_count, "raw_points_after_aggregation": raw_points,
        "eligible_series": len(available), "exclusions": dict(exclusions), "eligible_by_type": dict(strata),
        "test_by_type": dict(Counter(available[name][0] for name in test)),
        "window": length, "prefix_end": start, "archive_end": archive_end,
        "validation_start": int(0.65 * length), "test_start": test_start,
        "selection_seed": SELECTION_SEED, "normalization": "mean and population SD of each series' initial 40%",
    }
    (output / f"{dataset}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{dataset}: {len(available)}/{raw_count} eligible, {len(development)} development, "
          f"{len(test)} test at {length} days per series", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", choices=tuple(SOURCES), default=tuple(SOURCES))
    parser.add_argument("--cache", type=Path, default=Path("/tmp/qrescp-long-series/raw"))
    parser.add_argument("--output", type=Path, default=Path("/tmp/qrescp-long-series/cohorts"))
    parser.add_argument("--length", type=int, default=768)
    parser.add_argument("--development", type=int, default=48)
    parser.add_argument("--test", type=int, default=2048)
    args = parser.parse_args()
    if args.length < 400 or min(args.development, args.test) < 1:
        parser.error("Use at least 400 points per series and nonempty cohorts.")
    for dataset in args.dataset:
        prepare(dataset, args.cache, args.output, args.length, args.development, args.test)


if __name__ == "__main__":
    main()
