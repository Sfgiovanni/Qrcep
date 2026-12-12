"""Check all reported statistical fields against the eight-dataset reference."""

import argparse
from pathlib import Path

import pandas as pd

REFERENCE = Path(__file__).resolve().parents[1] / "results" / "combined"


def compare(directory):
    for name in ("gains.csv", "by_dataset.csv", "paired_tests.csv"):
        reference = pd.read_csv(REFERENCE / name)
        replay = pd.read_csv(directory / name)
        pd.testing.assert_frame_equal(reference, replay, atol=1e-12, rtol=0)
        print(f"OK: {len(reference)} rows in {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    compare(parser.parse_args().directory)
