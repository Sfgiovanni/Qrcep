import hashlib
import json

import numpy as np

from chbmit_ratl import SEGMENT_LENGTH, read_cohort


def test_chbmit_cohort_keeps_independent_subjects_and_verified_samples(tmp_path):
    root = tmp_path / "sets" / "interictal"
    root.mkdir(parents=True)
    (tmp_path / "segment_index.json").write_text('{"sampling_rate_hz": 256, "channel": "FP1-F7"}')
    values = np.arange(SEGMENT_LENGTH + 4, dtype=float)
    manifest = []
    for subject in ("chb01", "chb02", "chb03", "chb04", "chb05", "chb06", "chb21"):
        segment_id = f"{subject}_interictal_01"
        np.save(root / f"{segment_id}.npy", values)
        manifest.append({
            "subject": subject, "condition": "interictal", "segment_id": segment_id,
            "sha256": hashlib.sha256(values.tobytes()).hexdigest(),
        })
    (tmp_path / "segment_manifest.json").write_text(json.dumps(manifest))
    development, holdout, metadata = read_cohort(tmp_path, 2026)
    assert len(development) == len(holdout) == 3
    assert set(development).isdisjoint(holdout)
    assert "chb21" not in metadata
    for trace in (development | holdout).values():
        np.testing.assert_array_equal(trace, values[:SEGMENT_LENGTH])
