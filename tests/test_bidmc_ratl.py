import numpy as np
import pytest

from bidmc_ratl import read_respiratory_rate


def test_bidmc_reader_preserves_unobserved_seconds(tmp_path):
    path = tmp_path / "bidmc_01_Numerics.csv"
    path.write_text("Time [s], HR, PULSE, RESP, SpO2\n-0,94,93,25,97\n2,94,93,26,97\n")
    np.testing.assert_equal(read_respiratory_rate(path), [25, np.nan, 26])
    path.write_text("Time [s],RESP\n0,25\n0,26\n")
    with pytest.raises(ValueError, match="one-second time grid"):
        read_respiratory_rate(path)
