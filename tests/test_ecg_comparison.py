from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

from ecg_comparison import evaluate_record, read_waveform, select_records


def write_ecg(root, relative, lead, frequency):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    signal = 0.3 * np.sin(np.arange(1000) / frequency * 2 * np.pi)
    wfdb.wrsamp(path.name, frequency, ["mV"], [lead], p_signal=signal[:, None],
                fmt=["16"], write_dir=str(path.parent))
    return path


def test_ptb_selection_keeps_one_fold10_record_per_patient(tmp_path):
    rows = [(1, 1, 10), (2, 1, 10), (3, 2, 10), (4, 3, 9)]
    names = [f"records100/00000/{index:05}_lr" for index, _, _ in rows]
    pd.DataFrame([
        {"ecg_id": index, "patient_id": patient, "strat_fold": fold, "filename_lr": name}
        for (index, patient, fold), name in zip(rows, names)
    ]).to_csv(tmp_path / "ptbxl_database.csv", index=False)
    for name in names:
        write_ecg(tmp_path, name, "II", 100)
    selected, lead = select_records("ptb-xl", tmp_path, 2, 7)
    assert lead == "II"
    assert "3" in {record for record, _ in selected}
    assert "4" not in {record for record, _ in selected}
    signal, frequency = read_waveform(selected[0][1], lead, seconds=2)
    assert (len(signal), frequency) == (200, 100)
    rows = evaluate_record("fixture", signal, frequency, 11, "ptb-xl", 1)
    assert len(rows) == 24
    assert {row["horizon_samples"] for row in rows} == {5, 10}
    for samples in (5, 10):
        assert len({row["mae"] for row in rows if row["horizon_samples"] == samples}) == 1


def test_mit_selector_requires_mlii_and_skips_duplicate_subject(tmp_path):
    for index in (100, 201, 202):
        write_ecg(tmp_path, str(index), "MLII", 360)
    write_ecg(tmp_path, "102", "V5", 360)
    records, lead = select_records("mit-bih", tmp_path, 2, 17)
    assert {record for record, _ in records} == {"100", "201"}
    assert lead == "MLII"
    signal, rate = read_waveform(Path(records[0][1]), lead, 2)
    assert (len(signal), rate) == (720, 360)
