# NRMSE variability before and after expanding the test cohorts

The original and expanded evaluations used the same development cohorts and validation-selected correction settings. The comparison covers QRC, QLSTM, and QuLTSF with online residual memory, in the ideal fidelity and IBM FakeSherbrooke Pauli-Z conditions.

| Dataset | Original test | Expanded test |
|---|---:|---:|
| Glucose | 4 | 13 |
| PTB-XL | 64 | 1,904 |
| BIDMC | 8 | 42 |
| CHB-MIT | 9 | 12 |
| **Total** | **85** | **1,971** |

## Between-participant standard deviation

[participant_nrmse_sd.csv](participant_nrmse_sd.csv) reports sample standard deviations within each dataset, model, and condition. Each participant contributes one NRMSE per method, averaged across the three seeds and all evaluated horizons. The paired gain is the uncorrected NRMSE minus the corrected NRMSE for the same participant. The standard deviation of corrected NRMSE decreased in 13 of 24 comparisons. The standard deviation of the paired gain decreased in 17 of 24 comparisons.

## Precision of the mean gain

[paired_nrmse_gain_ci95.csv](paired_nrmse_gain_ci95.csv) reports the mean paired gain and its 95% participant-bootstrap confidence interval in absolute NRMSE units. The `all_four` rows give each dataset equal weight. A positive `ci95_width_reduction_pct` means the interval narrowed. Across the three models and two conditions, the `all_four` intervals narrowed by 48.4% to 61.7%. Within individual datasets, 23 of 24 intervals narrowed.

| Model | Interval narrowing, ideal fidelity | Interval narrowing, IBM Pauli-Z |
|---|---:|---:|
| QRC | 60.8% | 61.7% |
| QLSTM | 48.4% | 54.7% |
| QuLTSF | 60.5% | 52.5% |

The interval bounds come from the [original paired tests](../../statistical-tests/all_tests.csv) and the [expanded paired tests](../paired_tests.csv). The [expanded primary tests](../primary_tests.csv) also include the results restricted to newly added participants.
