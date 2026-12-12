"""Extend held-out physiological cohorts while keeping development unchanged."""

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numpy as np
import pandas as pd

from datasets import chronological_splits
from qlstm_experiments import LOOKBACK, SPECS

PHYSIONET_FILES = "https://physionet.org/files"
CHB_DUPLICATE = "chb21"


def fetch(url, path):
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as response:
                data = response.read()
            path.write_bytes(data)
            return path
        except (HTTPError, URLError, TimeoutError) as error:
            if attempt == 2 or isinstance(error, HTTPError) and error.code == 404:
                raise
            sleep(0.5 * 2**attempt)
    raise RuntimeError(url)


def eligibility(values, horizons):
    first, memory_end, test = chronological_splits(len(values))
    observed = np.isfinite(values)
    if first <= LOOKBACK + max(horizons):
        return "insufficient training prefix"
    if observed[LOOKBACK - 1 + max(horizons):first].sum() < 2:
        return "insufficient training targets"
    if not observed[first + max(horizons) - 1:memory_end].any():
        return "empty calibration archive"
    if observed[test:].sum() < 2 or not np.std(values[test:][observed[test:]]) > 0:
        return "insufficient test variation"
    return None


def discover_csv(dataset, cache, original, workers):
    if dataset == "glucose":
        from glucose_comparison import load_cgm

        release = "big-ideas-glycemic-wearable/1.1.3"
        entries = {f"Dexcom_{i:03d}": f"{i:03d}/Dexcom_{i:03d}.csv" for i in range(1, 17)}

        def read(path):
            return load_cgm(path).to_numpy()
    else:
        from bidmc_ratl import read_respiratory_rate as read

        release = "bidmc/1.0.0"
        entries = {f"bidmc_{i:02d}_Numerics": f"bidmc_csv/bidmc_{i:02d}_Numerics.csv"
                   for i in range(1, 54)}

    def retrieve(entry):
        subject, path = entry
        url = f"{PHYSIONET_FILES}/{release}/{path}"
        try:
            return subject, read(fetch(url, cache / path)), path
        except HTTPError as error:
            if error.code != 404:
                raise
            return subject, None, path

    with ThreadPoolExecutor(max_workers=workers) as executor:
        yield from executor.map(retrieve, ((s, p) for s, p in entries.items() if s not in original))


def discover_ptb(root, development, holdout, workers):
    from ecg_comparison import read_waveform

    meta = pd.read_csv(root / "ptbxl_database.csv", usecols=["ecg_id", "patient_id", "strat_fold", "filename_lr"],
                       dtype={"ecg_id": str})
    people = meta.set_index("ecg_id").patient_id
    used = set(people.loc[list(development) + list(holdout)])
    rows = meta[meta.strat_fold.eq(10) & ~meta.patient_id.isin(used)].sort_values("ecg_id")
    rows = rows.sample(frac=1, random_state=2026).drop_duplicates("patient_id")

    def retrieve(row):
        path = root / row.filename_lr
        if not path.with_suffix(".hea").is_file() or not path.with_suffix(".dat").is_file():
            return row.ecg_id, None, row.filename_lr
        values, frequency = read_waveform(path, "II")
        if frequency != 100 or len(values) != 1000:
            raise ValueError(f"Unexpected waveform shape or rate for {row.ecg_id}.")
        return row.ecg_id, values, row.filename_lr

    with ThreadPoolExecutor(max_workers=workers) as executor:
        yield from executor.map(retrieve, rows.itertuples(index=False))


def discover_chb(tools_path, original, workers):
    # Reuse the EDF range reader and the same four-hour interictal guard
    # used to create the original QRC EEG segment archive.
    sys.path.insert(0, str(tools_path))
    from qrc_eeg.chbmit_data import (
        CANONICAL_CHANNEL,
        N_SAMPLES_PER_SEGMENT,
        condition_windows,
        fetch_header,
        fetch_summary,
        read_window,
    )

    def retrieve(subject):
        summary = fetch_summary(subject)
        interictal = sorted(condition_windows(summary)["interictal"])
        headers = {}
        for record, first in interictal:
            remote = f"{subject}/{record}"
            if remote not in headers:
                headers[remote] = fetch_header(remote)
            header = headers[remote]
            if CANONICAL_CHANNEL not in header.labels:
                continue
            values = read_window(remote, CANONICAL_CHANNEL, first, N_SAMPLES_PER_SEGMENT, header=header)
            if len(values) >= 3072 and np.isfinite(values[:3072]).all():
                return subject, values[:3072], {"record": remote, "start_sample": first}
        return subject, None, "no eligible interictal FP1-F7 segment"

    unseen = [f"chb{i:02d}" for i in range(1, 25) if f"chb{i:02d}" not in original | {CHB_DUPLICATE}]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        yield from executor.map(retrieve, unseen)


def run(dataset, args):
    with np.load(args.original / f"{dataset}.npz", allow_pickle=False) as bundle:
        development = {name: bundle[name] for name in bundle["development"]}
        reference = {name: bundle[name] for name in bundle["test"]}
    original = set(development) | set(reference)
    if dataset == "ptb-xl":
        records = discover_ptb(args.ptb, development, reference, args.workers)
    elif dataset == "chbmit":
        records = discover_chb(args.chbmit_tools, original, args.workers)
    else:
        records = discover_csv(dataset, args.cache / dataset, original, args.workers)

    added, excluded, provenance = {}, {}, {}
    for subject, values, source in records:
        reason = eligibility(values, SPECS[dataset][0]) if values is not None else "source unavailable or ineligible"
        if reason:
            excluded[subject] = {"reason": reason, "source": source}
            continue
        added[subject] = values
        provenance[subject] = {"source": source, "length": len(values),
                               "sha256": hashlib.sha256(values.tobytes()).hexdigest()}

    assert set(added).isdisjoint(original)
    if not added:
        raise ValueError(f"{dataset}: found no eligible new records.")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / f"{dataset}.npz", development=np.array(list(development)),
                        test=np.array([*reference, *added]), new_test=np.array(list(added)),
                        **development, **reference, **added)
    manifest = {"dataset": dataset, "development": list(development), "original_test": list(reference),
                "new_test": list(added), "excluded": excluded, "new_record_provenance": provenance}
    (output / f"{dataset}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{dataset}: {len(reference)} original + {len(added)} new = {len(reference)+len(added)} test records",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=tuple(SPECS))
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--ptb", type=Path)
    parser.add_argument("--chbmit-tools", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    run(args.dataset, args)
