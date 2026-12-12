from pathlib import Path
from subprocess import run
from sys import executable

import numpy as np

import statistical_tests as stats

ROOT = Path(__file__).resolve().parents[1]


def test_published_summaries():
    run([executable, str(ROOT / "scripts/verify.py")], check=True)


def test_batched_signs_match_original_stream(monkeypatch):
    monkeypatch.setattr(stats, "MONTE_CARLO", 1031)
    values = np.random.default_rng(42).normal(size=529)
    rng = np.random.default_rng(np.random.SeedSequence([stats.RNG_SEED, 17, len(values)]))
    signs = 2 * rng.integers(0, 2, size=(stats.MONTE_CARLO, len(values)), dtype=np.int8) - 1
    expected = (1 + np.count_nonzero(np.abs(signs @ values) >= abs(values.sum()) - 1e-12))
    assert stats.sign_flip(values, values.sum())[0] == expected / (stats.MONTE_CARLO + 1)
