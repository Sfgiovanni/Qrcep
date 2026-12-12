# Experimental protocols and historical results

Start with the [current paper](../README.md) for the eight-dataset study. The
first sections describe earlier conformal work. Commands assume the repository
root and a separate working copy for regenerating results.

## Original conformal project

QResCP uses a fixed, driven spin system to embed the history of signed forecast
errors. It retrieves already observed errors with similar histories to estimate
prediction intervals. This project evaluates whether the spin representation
improves interval width at comparable empirical coverage.

## Reproduce the experiments

Use Python 3.10 or later. From the project directory:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python src/experiments.py --output results/paper-ar
python src/experiments.py --length 3000 --horizons 1 3 6 --suite sensitivity --output results/sensitivity
python src/experiments.py --suite ablation --output results/ablation
for dataset in heteroscedastic-ar mackey-glass lorenz regime-scale; do
  python src/experiments.py --dataset "$dataset" --length 1800 --seeds 11 22 33 --output "results/$dataset"
done
```

[QResCP.ipynb](../notebooks/QResCP.ipynb) explains the equations, runs a small independent
example, and reads the benchmark tables and figures. The default forecaster is
a 32-unit GRU. Use `--forecaster ridge` for a fast CPU check. On a system with a
working CUDA PyTorch installation, `--device cuda` moves the GRU and density
evolution to GPU. Similarities, baselines, and reporting run on CPU. The
included results were computed on CPU.

Each run records package versions, seeds, data boundaries, and settings in
`run.json`. Results include per-seed metrics, means and sample standard
deviations, validation scores, paired tests, per-regime metrics, forecast-level
intervals, and similarity matrices. Figures are exported as PNG and PDF.
Forecast-level details are a gzip-compressed CSV. Runtime is elapsed wall
time for representation construction and conformal inference, with point
forecast, validation, reporting, and entanglement diagnostics excluded.
The observable timing in the main suite includes the cost of retaining density
matrices for the shared density-kernel experiments. The memory column reports
stored representation size, excluding model parameters, temporary matrices,
and process overhead. Figures show the first requested horizon; `metrics.csv` contains every requested horizon.

## Benchmark protocol

The paper's synthetic process is `y[t] = phi[t] * y[t-1] + epsilon[t]`, with
standard Gaussian innovations. For 10,000 points we place the three changes
at zero-based indices 6000, 7333, and 8666, and use coefficients
`[-0.9, 0.3, -0.5, 0.7]`. The paper uses a 40%/40%/20% macro split. Here the
middle block is subdivided into 10% validation and 30% final calibration.
For validation, earlier validation outcomes supply the initial history and
the last 160 eligible validation targets at most supply selection scores.
The validation-selected settings are the NexCP decay rate, the two
density-kernel temperatures, and SPCI minimum leaf size, using Winkler at 90%. The primary cosine
comparison fixes the same window, temperature, recency, and quantile
procedure before test for the ESN, QRC, and lag baseline.

Training fits the GRU and both scalers using the first 40% only. The GRU uses a
12-observation input window, Adam with learning rate 0.003, and 20 fixed epochs.
Each horizon has a direct forecaster and its own residual sequence. A forecast
verified at index `j` uses observations through `j-H`. A residual indexed by
`j` is released at `j`. Reservoirs can warm up on the training and validation
prefix, while final calibration labels start at the calibration boundary.
For target `t+H`, calibration pairs are indexed by verification time
`j <= t`, and the matching state is `q[j-H]`. Rolling methods admit matured
test labels at later origins. SCP uses a fixed calibration distribution.
The point forecasts and evaluation targets are shared across methods.
Missing values stay on the original time grid. Point-forecast inputs use
causal forward fill or the training mean when no observation has arrived.
A missing verification target is excluded from calibration and scoring and
advances the reservoir with a neutral input.

The ResCP comparator implements the leaky ESN, L2 cosine, weighted sampling
with replacement, and asymmetric grid search. The repository's sampler
multiplies softmax weights by age ranks `[0, ..., n-1]`. The paper also
describes division by age, available here as `inverse_age`.
There are 100 grid points between 0 and alpha following the paper. The
official PyTorch sampler uses small interior offsets for the grid endpoints
and exposes a feedback-based running alpha, while this implementation fixes
alpha. The independent 512-unit ESN uses fixed weights from our initializer.
These choices, the training protocol, and the fixed 300-label primary
window make the Appendix D.3 study a methodological replication. The
official synthetic seeds, fitted GRU, and matching ablation configurations
were unavailable. The official run script covers the four real benchmarks.
[ResCP v3, sections 3–4 and appendices A–G](https://arxiv.org/html/2510.05060v3)
· [Official code](https://github.com/RobertoNeglia/reservoir-conformal-prediction)
· [Official sampler](https://github.com/RobertoNeglia/reservoir-conformal-prediction/blob/main/reservoir_conformal_prediction/src/reservoir_conformal_residual_sampler.py)

The comparison includes standard split conformal and non-exchangeable split
conformal with absolute scores and a test point of weight 1 at positive
infinity. SPCI uses signed residual lags and a 24-tree quantile forest
estimated from leaf frequencies over the latest 100 eligible labels.
The final comparator uses random feature selection and tunes the leaf size
over 5, 10, 20, and 30. The refit schedule is every 25 origins by default.
Set `--refit-every 1` for refitting at every origin. This is an independent
SPCI implementation, with its forest and refit policy exposed in code.
The small ESN and residual window match the six features of the primary QRC.
HopCPT, CP-QRNN, and ResCQR are outside the current comparison.
[Barber et al., NexCP](https://arxiv.org/abs/2202.13415)
· [Xu and Xie, SPCI](https://proceedings.mlr.press/v202/xu23r.html)

## Quantum representation and weighted intervals

Use qubit 0 as the input and let `M` denote the rest. With normalized residual
`x[t]` and `p = (1 + tanh(x[t])) / 2`, the default injection is the projector
onto `sqrt(p)|0> + sqrt(1-p)|1>`. We also evaluate a bounded rotation, a
diagonal mixture, and phase encoding. A phase input has constant initial
Z population, which can weaken its information in the Z-only readout.

```text
H_spin = sum_{i<j} J[i,j] X_i X_j + sum_i h[i] Z_i
rho[t,0] = sigma(x[t]) ⊗ Tr_0(rho[t-1,V])
U = exp(-i * H_spin * Delta / V)
rho[t,v] = U rho[t,v-1] U†
q[t] = concatenate_{v=1,...,V; P in readout} Tr(rho[t,v] P)
```

Seeded couplings are uniform on the signed interaction range and the local
fields are uniform on [0.5, 1.5]. The replacement channel preserves the
memory marginal and discards its correlations with the input qubit. Unitary
conjugation then preserves trace, positivity, and Hermiticity. Virtual
nodes read the exact expectation at evenly spaced substeps of a fixed
total evolution time. Single-qubit X, Y and Z and same-axis two-qubit
Pauli products are supported. The density kernels use the final state of
the step. Hilbert–Schmidt uses `Tr(rho sigma)`. Fidelity is the squared
Uhlmann convention, `(Tr sqrt(sqrt(rho) sigma sqrt(rho)))^2`.
The `coupling=0` ablation yields separable states from the chosen product
initialization. It removes interactions and temporal memory from the
input readout at the same time. A performance difference under this
ablation cannot identify the individual effect of entanglement. Mean
negativity across qubit 0 and the rest is recorded at final virtual nodes.
A positive value detects entanglement across that cut, while zero can
also occur for states with positive partial transpose. The separate coherence
ablation holds the Hamiltonian fixed and dephases the injection and every
virtual-node state in the computational basis. The resulting population
dynamics can still carry temporal information. This control also changes
coherence, so it does not isolate an entanglement-only effect.

For an origin `t`, similarity to each eligible reference becomes a weight
proportional to `prior[j] * exp(sim(q[t], q[j-H]) / tau)`. We subtract the
maximum valid score before division by temperature and normalize in the
log domain. The conditional CDF gives probability mass to each signed
residual. The direct quantile is the first supported value whose cumulative
mass reaches the requested probability. At zero and one, the implementation
uses the minimum and maximum of the positive-mass support. The sample approximation draws
as many residuals as there are calibration labels, with replacement,
and uses linearly interpolated empirical quantiles.

For miscoverage alpha, use beta = alpha/2 for equal tails. The asymmetric
variant searches beta in [0, alpha] and minimizes
`Q(1-alpha+beta) - Q(beta)`. Both offsets are added to the same point
forecast. Levels are optimized independently, so intervals need not be
nested. The primary output includes nominal levels 80%, 85%, 90%, and
95%. The additional 85% enables comparison with the paper's synthetic table.

## Coverage assumptions

The ResCP theorem targets the future residual law conditional on the
reservoir state. Conditioning on the full residual history would require
sufficient state information. Its hypotheses concern time invariance and
strong mixing, fading memory, regularity of the conditional CDF, and
localized weights whose effective sample size diverges. For QResCP:

- Time invariance and mixing concern the forecast-error process.
  The synthetic regime changes violate time invariance by design.
  Deterministic causal processing alone gives no strong-mixing rate
  for an infinite-history state process.
- The channel is causal and nonexpansive in trace distance for a fixed
  input. A sufficient fading-memory condition would be a uniform
  strict trace-norm contraction of the reduced memory channel, possibly
  over blocks of inputs, together with a Lipschitz injection. Trace
  preservation and positivity do not imply strict contraction. For a
  contraction coefficient kappa < 1 and an input Lipschitz constant L,
  the memory-distance recursion is bounded by kappa times the previous
  distance plus L times the current input difference. Iteration yields
  an exponentially weighted sum of input differences. With
  zero coupling distinct memory initializations can remain distinct.
- A continuous forward embedding can identify distinct histories.
  Continuity of the conditional law in history does not imply
  continuity of the law in a compressed state. State-level regularity
  needs a separate assumption or proof. Appendix A's fluctuation
  argument also requires justification for weights that depend on
  the query and historical states. Zero conditional mean given one
  historical state alone is insufficient for that step.
- A bounded calibration window caps effective sample size. A fixed
  temperature with an expanding window does not generally localize
  weights in a shrinking neighborhood. Cosine collapses distinct
  magnitudes and raw Hilbert–Schmidt overlap can prefer a state with
  higher purity to the query itself. Kernel choice and the joint
  scaling of window size and temperature need their own arguments.
- Quantile regularity matters for translating a CDF limit into an
  exact coverage limit. A Monte Carlo implementation also needs its
  resample count to grow to make its approximation error vanish.

The notebook replays one input sequence from two initial states as a
numerical diagnostic. For the illustrated seed, trace distance fell to
0.506 by step 200 with interactions and stayed at 1 with zero coupling.
One trajectory provides no uniform contraction bound.

The reported coverage is empirical. The experiments establish no finite-sample
or asymptotic QResCP coverage guarantee.
[ResCP v3, Section 3.1.1 and Appendix A](https://arxiv.org/html/2510.05060v3)

## Real-data workflow

The real-data runner accepts chronologically indexed, single-series exports.
From the official datasets, use hourly Solar DHI for a location, hourly PM10
for a Beijing station, an Exchange Rate daily series, or 10-minute ACEA
consumption. Keep missing observations in the CSV as empty target values
and retain missing timesteps as rows. Solar should be resampled to hourly
using the upstream dataset preparation. For Exchange Rate, the upstream
runner uses the Torch Spatiotemporal benchmark loader.

```bash
python src/experiments.py --dataset beijing --csv /path/to/beijing_station.csv \
  --time-column datetime --column PM10 --output results/beijing
```

This round covers synthetic datasets. Public source code was accessible
through web browsing, but the workspace could not download the repository,
bundled data, and pretrained residuals. The real-data path evaluates one
series per run. Full multi-location replication and comparisons with
HopCPT require a subsequent benchmark.
[Upstream datasets and preprocessing](https://github.com/RobertoNeglia/reservoir-conformal-prediction#-data)

## Cost and statistical interpretation

For `d = 2**qubits`, dense propagation costs O(V d³) per observation, and a
density matrix needs O(d²) memory. The current batch experiment stores full
density histories for mixed-state kernels. Hilbert–Schmidt uses O(d²) per
pair; exact mixed-state fidelity requires a batched eigensolve and O(d³)
per pair. Readout uses precomputed Pauli sparsity and propagation uses one
precomputed substep unitary. The experiments use exact expectation values.
Finite shots and hardware noise remain future tests.

Coverage gap is empirical minus nominal, in percentage points. The Winkler
penalty is twice the exceedance divided by alpha. ESS is the reciprocal of
the sum of squared calibrated weights. Local coverage uses the last 100
scored targets. The paired two-sided sign-flip tests use independent
synthetic seeds as the experimental units and Holm correction within each
dataset, horizon, sensitivity scenario, and nominal level. Repeated fits on
one real series do not create independent series for this test. Their null
requires sign symmetry of paired differences. Five seeds yield a minimum
exact two-sided p-value of 0.0625, before adjustment. Treat the tests as
exploratory. Compare coverage and interval width jointly, and treat equal
nominal levels as different operating points when their empirical coverages
differ.

## Preliminary results

On the 10,000-point regime-changing AR process, the primary quantum
observable representation undercovered at nominal 90%. It also produced
slightly wider intervals than the classical ESN. The density kernels
approached the nominal rate more closely, with wider intervals and
higher Winkler loss than the 512-unit ESN.

| Method | Empirical coverage, mean ± SD | Mean width | Mean Winkler |
|---|---:|---:|---:|
| SCP | 73.57% ± 1.11 pp | 4.375 | 11.209 |
| NexCP | 84.85% ± 3.05 pp | 5.735 | 9.022 |
| SPCI | 83.15% ± 0.66 pp | 4.557 | 7.267 |
| ResCP | 88.48% ± 0.32 pp | 4.471 | 5.898 |
| ResCP matched ESN | 87.28% ± 0.75 pp | 4.513 | 6.163 |
| Residual window | 83.52% ± 0.51 pp | 4.404 | 6.722 |
| QResCP observables | 84.41% ± 0.39 pp | 4.540 | 6.855 |
| QResCP Hilbert–Schmidt | 88.84% ± 1.74 pp | 5.292 | 7.079 |
| QResCP fidelity | 88.37% ± 0.75 pp | 5.327 | 7.136 |

The Lorenz benchmark shows why the lag control matters. The observed
coverage and mean width were 91.30% and 1.391 for the residual window,
compared with 90.37% and 1.745 for Hilbert–Schmidt and 89.35% and 1.580
for fidelity. The short synthetic suite uses three seeds per process.
These operating points give no evidence of a general improvement.
[Primary benchmark summary](../results/paper-ar/summary.csv)
· [Coverage–width plot](../results/paper-ar/figures/width_coverage.pdf)
· [Lorenz summary](../results/lorenz/summary.csv)

The ResCP window ablation at nominal 90% reduced coverage from 88.48%
to 86.44% when the window was removed and the recency weighting was retained.
Removing recency weighting alone gave 88.57%. Removing both gave 83.62%.
The full model's 88.48% differs from the 89.75% in the paper's Table 7,
consistent with the methodological differences above. The coherent QRC
achieved 84.41% coverage with width 4.540. The dephased population control
achieved 84.97% with width 4.632. Both undercovered and had close Winkler
scores, 6.855 and 6.909. Across the main paired comparisons the smallest
raw p-value was 0.0625 and the smallest Holm-adjusted value was 1.0.
[AR ablation results](../results/ablation/summary.csv)
· [Main paired tests](../results/paper-ar/paired_tests.csv)
· [ResCP paper, Table 7](https://arxiv.org/html/2510.05060v3#A4.T7)

Across the 3,000-point sensitivity series and horizons 1, 3, and 6,
increasing the reservoir from two to six qubits did not improve mean
coverage at the fixed nominal 90% setting. The matched ESNs covered
more often at each tested dimension and horizon. In the three-qubit
one-step setting, equal-tailed intervals increased mean coverage from
83.60% to 86.77% while increasing mean width from 4.421 to 4.778.
The 100-label setting gave 77.90% coverage at width 3.973. These results
are sensitivity comparisons at predeclared configurations and should
not be used to choose a model on the test series.
[Sensitivity summary](../results/sensitivity/summary.csv)
· [Qubit sweep](../results/sensitivity/figures/coverage_by_qubits.pdf)

## Conventional QRC comparison

A conventional QRC receives observations of the series and uses a trained
linear readout to predict the future value. QResCP receives signed forecast
residuals and uses state similarity to construct interval offsets around any
point forecaster. To test both roles, the comparison uses a 2 × 3 design
with two point forecasters (GRU and QRC) and three interval methods (fixed
SCP, uniform rolling SCP, and QResCP). The conventional QRC has the same
three-qubit Hamiltonian configuration, two virtual nodes, and six Pauli Z
features as the primary QResCP representation. Its ridge readout uses fixed
regularization 1.0 and fits only on the training prefix. When combined,
the point and residual reservoirs evolve independent trajectories with the
same seeded Hamiltonian. The standard QRC is scored by MAE and RMSE, and
its interval variants share those same point forecasts.
[Fujii and Nakajima, 2017](https://doi.org/10.1103/PhysRevApplied.8.024030)

Fixed SCP keeps all eligible labels from the initial calibration block.
Rolling SCP and QResCP both use the latest 300 matured calibration
residuals. Rolling SCP uses a symmetric finite-sample rank of absolute
errors. QResCP uses signed errors, similarity and recency weights, and
the asymmetric search, so their difference measures the complete
interval procedure. The settings are fixed before test. Results concern
this spin-reservoir configuration with a ridge readout.

```bash
python src/experiments.py --suite qrc-comparison --horizons 1 3
python src/experiments.py --suite qrc-comparison --dataset lorenz --length 1800 --horizons 1 3
```

Across five seeds, the GRU had lower MAE and RMSE on both series at both
horizons. At horizon 1 the GRU and conventional QRC achieved RMSEs of
2.100 and 2.221 on regime-changing AR, and 0.625 and 2.238 on Lorenz.
With the conventional QRC held fixed and nominal coverage at 90%, QResCP
reduced mean width from 6.742 to 4.843 on AR compared with rolling SCP,
while empirical coverage fell from 88.11% to 83.91%. On Lorenz, width
fell from 7.390 to 4.148 and coverage from 88.83% to 87.61%. At nominal
95%, QRC + QResCP covered 90.31% at width 5.663 on AR and 92.78% at
width 5.105 on Lorenz. These widths were below the rolling SCP widths
at nominal 90% on both series. These are
descriptive operating points from a single conventional QRC configuration.
[AR comparison](../results/paper-ar-qrc-comparison/summary.csv)
· [Lorenz comparison](../results/lorenz-qrc-comparison/summary.csv)

## ECG waveform forecasting

The ECG comparison uses the same conventional QRC point forecasts for
fixed SCP, rolling SCP, and QResCP. It predicts waveform amplitude in mV
at 50 and 100 ms. Each recording is processed independently with a
chronological 40%/10%/30%/20% split. The point readout and scalers use
only its training prefix. The interval methods use the same settled
residuals up to each origin. Rolling SCP and QResCP use the latest two
seconds of eligible labels. Each record is averaged over three reservoir
seeds, then all records receive equal weight. The exploratory percentile
bootstrap resamples paired records after averaging seeds. This evaluates
within-record forecasting, with no global patient-level model and no
arrhythmia classification.

The PTB-XL run uses 64 ten-second recordings from 64 patients drawn
from fold 10 and uses lead II at 100 Hz. The MIT-BIH adapter selects
lead MLII at the native sampling rate, excludes record 202 because it
shares a subject with record 201, and defaults to 16 recordings with
30 seconds from each. Use the directory containing the WFDB `.hea`
and `.dat` files. Keep the official PTB-XL metadata and `records100`
layout together.
[PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/)
· [MIT-BIH Arrhythmia v1.0.0](https://physionet.org/content/mitdb/1.0.0/)

```bash
python src/ecg_comparison.py --dataset ptb-xl --root /path/to/ptb-xl
python src/ecg_comparison.py --dataset mit-bih --root /path/to/mitdb
```

The MIT-BIH Arrhythmia run requires the original waveforms. The local
copy of the Long-Term AF Database is a separate collection. The primary
workspace could not resolve PhysioNet for the MIT-BIH download.

For PTB-XL at nominal 90%, the QResCP intervals measured 0.224 mV at
77.72% coverage for 50 ms and 0.243 mV at 75.00% coverage for 100 ms.
Rolling SCP measured 0.349 mV at 85.29% and 0.383 mV at 84.73%,
respectively. QResCP reduced mean width but increased empirical
undercoverage. At nominal 95%, rolling SCP reached 91.66% and 91.07%
at the two horizons, and QResCP reached 83.77% and 81.79%.
[PTB-XL summary](../results/ptb-xl-qrc-comparison/summary.csv)
· [Paired results](../results/ptb-xl-qrc-comparison/paired_intervals.csv)
· [Coverage and width figure](../results/ptb-xl-qrc-comparison/width_coverage.pdf)

## Continuous glucose forecasting

The glucose benchmark uses three public Dexcom G6 traces from the
BIG IDEAs Lab Glycemic Variability and Wearable Device Data v1.1.3,
participants 001, 003, and 004. This is an available-file subset with
7,027 numeric glucose measurements. Only EGV rows are used. The last
numeric measurement in each closed-right five-minute bin becomes that
bin's observation. Empty bins remain missing. Each participant has a
chronological 40%/10%/30%/20% split. A fixed three-qubit QRC with a ridge
readout supplies the point forecasts for all interval procedures at 30
and 60 minutes. Rolling SCP and QResCP share a window of the most recent
288 observed residuals. Results are averaged first over three reservoir
seeds within each participant, then equally across participants. Each
horizon uses 1,435 distinct observed test targets before seed replication.
[Dataset](https://physionet.org/content/big-ideas-glycemic-wearable/1.1.3/)
· [001](https://physionet.org/files/big-ideas-glycemic-wearable/1.1.3/001/Dexcom_001.csv)
· [003](https://physionet.org/files/big-ideas-glycemic-wearable/1.1.3/003/Dexcom_003.csv)
· [004](https://physionet.org/files/big-ideas-glycemic-wearable/1.1.3/004/Dexcom_004.csv)

```bash
python src/glucose_comparison.py /path/to/Dexcom_001.csv /path/to/Dexcom_003.csv /path/to/Dexcom_004.csv
```

The result manifest hashes the EGV-only, three-column inputs used in this
run. The same loader accepts the full source exports. At nominal 90%,
QResCP covered 82.02% and 76.90% at 30 and 60 minutes, with mean widths
of 32.29 and 34.07 mg/dL. Rolling SCP covered 89.56% and 89.16% with
widths of 43.14 and 48.96 mg/dL. Fixed SCP exceeded 90% mean empirical
coverage at both horizons. QResCP had higher mean Winkler scores than
either baseline at nominal 90% in this exploratory three-participant run.
[Glucose summary](../results/glucose-qrc-comparison/summary.csv)
· [Coverage and width](../results/glucose-qrc-comparison/width_coverage.pdf)

### Glucose implementation audit

```bash
python src/glucose_comparison.py --audit /path/to/Dexcom_001.csv /path/to/Dexcom_003.csv /path/to/Dexcom_004.csv
```

The audit reproduced the original coverage, width, Winkler, point-error
metrics, and effective sample sizes. An independent dense matrix
exponential and explicit partial trace matched the simulator on real
CGM prefixes. Independent residual selection, cosine and softmax
calculations, and interpolated sample quantiles matched selected
intervals. The delayed-label unit test checks that an origin at index
3 receives the label at index 6 for a three-step horizon.

At nominal 90%, QResCP's mean effective sample size was 65.6 at 30
minutes and 75.3 at 60 minutes, from 288 eligible labels. Switching from
sampled to direct quantiles increased coverage by about 0.7 percentage
points at both horizons. Switching from direct shortest intervals to
direct equal tails then added 3.1 and 2.8 points, respectively. Under
the direct equal-tail procedure, retaining rank-based recency
weights while dropping cosine gave 88.98% and 86.90% coverage, compared
with 85.74% and 80.35% with both weights. These controlled changes
identify effects of the interval construction tested on this cohort.

For the validation-only variant, the second half of each validation
block is scored using the earlier half to initialize its calibration
history. Temperature is selected by mean 90% Winkler score across the
three participants and their seeds, separately by horizon, before the
final test. The grid selected 1.0 at both horizons, at the upper edge
of the tested range. The selected configuration reached 85.93% and
83.39% coverage at nominal 90%. At nominal 95% it reached 90.97% and
89.51%, with widths of 45.93 and 47.92 mg/dL. The audit uses the same
three traces and the same test blocks as the original benchmark.
[Audit summary](../results/glucose-qrc-audit/summary.csv)
· [Validation scores](../results/glucose-qrc-audit/validation.csv)
· [Coverage and width](../results/glucose-qrc-audit/width_coverage.pdf)

### Comparative hyperparameter search

The search uses BIG IDEAs participants 001, 003 and 004 for development
and participants 005, 006, 008 and 009 for held-out evaluation. The
holdout uses a distinct set of participants from the same dataset.
Each conventional QRC readout is fitted separately on the participant's
first 40% of observations. Pretest validation scores come from the
65%–80% block, with a calibration history available after the readout
can first issue a forecast. Final tests cover the last 20%, with
calibration labels eligible from the 50% boundary. The held-out
participant prefixes are used for their local fits and calibration.
Hyperparameter selection uses only development validation blocks.

The point-forecast stage chooses a shared QRC configuration by validation
MAE at each horizon. It compares 18 combinations of spin reservoir size,
virtual nodes, evolution time, and ridge penalty. The interval stage
compares fixed and rolling SCP with four calibration-history sizes per
method. It compares 48 QResCP configurations involving three residual
reservoirs, cosine or RBF, temperature, recency, quantile estimation and
tail allocation. All three methods may also vary the internal calibration
level across the same 13 values. Per method and horizon, select the
narrowest mean validation interval among configurations with at least
90% mean validation coverage. If none reaches 90%, select the highest
coverage. Winkler uses the common 90% target across methods. The main
table weights participants equally after averaging over the three seeds.
[BIG IDEAs data](https://physionet.org/content/big-ideas-glycemic-wearable/1.1.3/)

```bash
python src/glucose_tuning.py \
  --development /path/to/Dexcom_{001,003,004}.csv \
  --holdout /path/to/Dexcom_{005,006,008,009}.csv
```

The [result summary](../results/glucose-qrc-tuning/summary.csv),
[validation grid](../results/glucose-qrc-tuning/interval_validation.csv)
and [selected settings](../results/glucose-qrc-tuning/selected.csv)
document the search. The full configurations are in
[run.json](../results/glucose-qrc-tuning/run.json).

On the four held-out participants, tuned fixed SCP was the only method
to reach 90% mean empirical coverage at both horizons. At 30 minutes,
QResCP reached 89.64% at width 45.44 mg/dL, rolling SCP reached 90.54%
at 48.32 mg/dL, and fixed SCP reached 90.99% at 50.49 mg/dL. At 60
minutes the corresponding pairs were 88.91% and 57.94 mg/dL, 88.58%
and 57.04 mg/dL, and 90.75% and 64.01 mg/dL. QResCP achieved the lowest
mean 90%-target Winkler score at both horizons. The selected QResCPs use
all eligible history, direct quantiles, and no rank decay.

The [untuned run on the same held-out traces](../results/glucose-qrc-tuning/untuned_holdout.csv)
uses the original point and interval configurations. The untuned
QResCP covered 80.57% and 76.56% at nominal 90%. This comparison
changes the shared point forecaster as well as the interval settings,
so it measures the combined effect of the two tuning stages.

For the tuned shared point forecaster, held-out MAE was 9.83 mg/dL
at 30 minutes and 12.85 mg/dL at 60 minutes. Mean RMSE was 14.69
and 18.53 mg/dL. These metrics are identical across interval methods.
Each participant's metrics are first averaged over seeds, then the
participant averages are summarized with equal weights and a sample
standard deviation. The test CSVs report RMSE and coverage gap alongside
width, Winkler and effective sample size.

### RATL-style point forecast correction

This experiment implements the proposed similarity-weighted additive
correction. It corresponds to the Direct baseline from RATL when the
correction strength gamma is 1. A second variant selects gamma from
0, 0.25, 0.5, 0.75 and 1 on validation. The tested method uses scalar
residuals at each horizon and softmax weighting. The paper's full RATL
method learns a set-aware router over multivariate residual trajectories.
[RATL paper, Direct baseline and correction strength](https://arxiv.org/html/2609.03937v1)

The frozen QRC supplies its Pauli Z readouts as retrieval keys. A
historical residual measured at index j is attached to the state at
j minus the horizon. Retrieval only uses labels observed by the current
forecast origin. Fixed memory collects out-of-sample residuals in the
10% block immediately after readout fitting and keeps that archive
throughout validation and test. Online memory additionally admits
settled labels over time and retains the most recent 576 eligible
labels. The recent-mean control uses the same memory and retrieves by
time. The base QRC is identical across all corrections.

The 30- and 60-minute experiments reuse the QRCs selected in the prior
tuning study. The 5-minute experiment selects the QRC by the same
validation MAE grid. Correction settings minimize validation MSE on
participants 001, 003, and 004 over the 65%–80% portion of each trace.
Test metrics use the last 20% of records from the four previously
held-out participants 005, 006, 008, and 009. Their readouts are fitted
on their training prefixes. The correction search uses neighbor counts
8, 16, 32, 64, and 128, cosine/RBF scores, and softmax temperatures
0.05, 0.2, and 1.0.

```bash
python src/ratl_comparison.py \
  --development /path/to/Dexcom_{001,003,004}.csv \
  --holdout /path/to/Dexcom_{005,006,008,009}.csv
```

[Results](../results/glucose-ratl/summary.csv)
· [Selected corrections](../results/glucose-ratl/selected.csv)
· [Validation grid](../results/glucose-ratl/validation.csv)

The largest observed effect was at five minutes with online memory.
Mean RMSE fell from 7.63 mg/dL for the frozen QRC to 5.74 for the
recent-mean correction, 5.13 for full-strength quantum retrieval, and
5.28 for validation-tuned quantum retrieval. The tuned quantum method
improved upon the frozen QRC for all four test participants at this
horizon. With a fixed archive, its mean RMSE was 7.17 mg/dL. At 30 and
60 minutes, the online tuned correction gave smaller mean RMSE
reductions, from 14.69 to 14.46 and from 18.53 to 18.43 mg/dL.
Full-strength online retrieval at 60 minutes raised mean RMSE to
18.61 mg/dL. These results describe the four evaluated participants.

### RATL-style correction on PTB-XL

The PTB-XL comparison uses lead II for 10-second ECG traces at 100 Hz.
Correction settings are selected on 64 patients from fold 9 and frozen
for 64 disjoint patients from fold 10. Fold 10 uses the same recordings
as the previous ECG interval comparison. The conventional three-qubit
QRC and ridge readout use the same configuration as that comparison.
Each record has its own readout fitted on the first 40%. The correction
search scores the 65%–80% segment of the fold-9 recordings and evaluates
the last 20% of the fold-10 recordings. The raw correction, tuned
correction, and recent-error control reuse the original point forecasts
at 10, 50, and 100 ms. The online archive holds up to 200 observed
residuals. The fixed archive ends at the 50% boundary. Test metrics
average three seeds within each patient and then weight patients equally.
[PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/)

```bash
python src/ecg_ratl.py --root /path/to/ptb-xl
```

[ECG results](../results/ptb-xl-ratl/summary.csv)
· [Selected corrections](../results/ptb-xl-ratl/selected.csv)
· [Validation grid](../results/ptb-xl-ratl/validation.csv)

With online memory, full-strength quantum retrieval reduced mean
RMSE from 0.10359 to 0.07609 mV at 10 ms, from 0.15416 to 0.12842
mV at 50 ms, and from 0.16419 to 0.13265 mV at 100 ms. It also gave
lower mean RMSE than the recent-error correction at each horizon.
The fixed archive produced a small gain at 10 ms and higher RMSE
than the frozen QRC at 50 and 100 ms. The paired analysis uses a
percentile bootstrap over patients after within-patient seed averaging.
[Paired RMSE differences](../results/ptb-xl-ratl/paired_rmse.csv)

### RATL-style correction on BIDMC respiratory rate

The BIDMC comparison uses the monitor-derived respiratory rate in the
`RESP` column of the Numerics CSV at 1 Hz. It uses 16 available full
recordings, with a seeded split of eight for selection and eight for
testing. The shared QRC is the three-qubit, two-virtual-node configuration
used for PTB-XL. Each recording's readout is fitted on its first 40%.
Correction settings are selected on the 65%–80% blocks of the development
recordings and applied to the last 20% of the test recordings. The online
memory holds up to 200 completed residuals. A persistence control uses
the last available measurement at the forecast origin. The manifest
lists the source recording IDs, and all three seeds are averaged within
each recording before the dataset mean.
[BIDMC PPG and Respiration Dataset v1.0.0](https://physionet.org/content/bidmc/1.0.0/)

```bash
python src/bidmc_ratl.py /path/to/bidmc_csv/bidmc_{01,02,03,07,12,14,22,26,29,34,36,37,40,45,46,48}_Numerics.csv
```

Online direct quantum retrieval reduced mean RMSE against the shared
QRC from 1.279 to 0.597 breaths/min at one second, from 1.820 to
1.441 at ten seconds, and from 2.341 to 1.816 at thirty seconds.
Persistence had the lowest mean RMSE at one and ten seconds. The
recent mean of settled errors had the lowest mean RMSE at thirty
seconds. With fixed memory, direct quantum retrieval increased RMSE
relative to the QRC at every horizon.
[BIDMC results](../results/bidmc-ratl/summary.csv)
· [Selected corrections](../results/bidmc-ratl/selected.csv)

### RATL-style correction on CHB-MIT EEG

The EEG benchmark uses FP1–F7 scalp signals at 256 Hz in the local
CHB-MIT segment archive. The first 3,072 samples of the first indexed
interictal segment per case are used. The extracted arrays are digital
ADC counts, as recorded by the archive's EDF reader. Input hashes are
checked against the segment manifest. Case chb21 is omitted because
it shares a patient with chb01. A seeded split assigns nine patients
to select the correction and nine patients to test it. Results concern
forecasting interictal signal amplitude within a recording.

The QRC is the same fixed three-qubit configuration used on BIDMC and
PTB-XL. Its readout uses each signal's first 40%. Correction settings
are selected on the 65%–80% block of development signals and applied
to held-out patients' final 20% blocks. The forecast horizons are 1,
8, and 32 samples (3.91, 31.25, and 125 ms). Online memory retains up
to 512 observed error labels. Persistence repeats the latest signal
measurement. The comparison averages three seeds within each patient
before aggregating patients.
[CHB-MIT Scalp EEG Database v1.0.0](https://physionet.org/content/chbmit/1.0.0/)

```bash
python src/chbmit_ratl.py --root /path/to/chbmit-segment-archive
```

[EEG results](../results/chbmit-ratl/summary.csv)
· [Selected corrections](../results/chbmit-ratl/selected.csv)
· [Signal provenance and split](../results/chbmit-ratl/run.json)

With online memory, the tuned correction changed mean RMSE from
72.07 to 44.08 ADC counts at one sample, from 102.28 to 96.86 at
eight samples, and from 129.43 to 131.36 ADC counts at thirty-two
samples. Persistence had the lowest mean RMSE at one and eight
samples. At thirty-two samples, the fixed-memory tuned variant gave
126.56 ADC counts, compared with 129.43 for the original QRC.

### QLSTM with residual retrieval on four physiological datasets

This benchmark repeats causal residual retrieval with a trainable
QLSTM in place of the fixed spin QRC. The QLSTM uses the LSTM cell
update driven by four independent, differentiable three-qubit circuits.
Each circuit angle-encodes the current input and recurrent state,
applies a ring of CNOT gates and trainable RY rotations, and measures
exact Pauli-Z expectations in a CPU state-vector simulation. A linear
head predicts all three horizons as offsets from the latest input.
The retrieval keys concatenate the four circuits' final Pauli-Z
expectations. The network is frozen before estimating and applying
point corrections.
[Chen, Yoo and Fang, Quantum Long Short-Term Memory](https://arxiv.org/abs/2009.01783)

The cohorts, trace lengths, horizons, and memory limits match the
previous QRC retrieval benchmarks for glucose, PTB-XL, BIDMC, and
CHB-MIT. Each QLSTM is trained jointly on the first 40% of the
development traces, with 12-sample lookback, at most 192 training
windows per trace, Adam, and 12 epochs. Test participants are held
out of QLSTM training and correction selection. Their training
prefixes provide only the local normalization statistics. Correction
selection uses the 65%–80% portion of the development subjects and
minimizes MSE. Test scoring uses the final 20% of the held-out traces.
Fixed and online residual memory variants pair states only with
observed forecast errors. The comparisons include persistence, a
recent-error mean, full-strength quantum retrieval, and a variant
with correction strength selected on validation. Results average
three model seeds within subjects before averaging subjects.

The QRC benchmark fitted a ridge readout separately for every subject.
The QLSTM is a shared forecaster with a persistence shortcut. Absolute
errors across these two base forecasters therefore reflect their
different training protocols and model designs.

```bash
python src/qlstm_experiments.py prepare --output /tmp/qrescp-qlstm \
  --glucose /path/to/glucose-development --glucose-holdout /path/to/glucose-test \
  --ptb /path/to/ptb-xl --bidmc /path/to/bidmc_csv --eeg /path/to/chbmit
for dataset in glucose ptb-xl bidmc chbmit; do
  python src/qlstm_experiments.py run --dataset "$dataset" \
    --bundle "/tmp/qrescp-qlstm/$dataset.npz" --output "results/qlstm-ratl/$dataset"
done
python src/qlstm_experiments.py report --root results/qlstm-ratl
```

[Cross-dataset comparison](../results/qlstm-ratl/comparison.csv)

With online memory, the validation-tuned correction reduced QLSTM
RMSE in 10 of the 12 tested dataset–horizon settings. Gains were
19.34%, 5.86%, and 4.33% on glucose, and 32.95%, 14.63%, and 14.48%
on PTB-XL. BIDMC gains were 0.30%, 2.39%, and 10.90%. On CHB-MIT
the gain was 4.99% at 3.91 ms; RMSE increased by 0.42% at 31.25 ms
and 2.28% at 125 ms.

### Matched LSTM and QLSTM comparison

The classical control uses a three-unit PyTorch LSTM, the same
persistence shortcut, and a linear head that predicts the same three
horizons. Its retrieval key is its final hidden state (three values).
The QLSTM also has three hidden units and uses its four gates' final
Pauli-Z readouts (12 values) as its retrieval key. The models have 84
and 108 trainable parameters, respectively.

Both architectures use the same cohorts, windows, training schedule,
seeds, memory limits, and validation grid. The shared retrieval
procedure uses top-K cosine or RBF similarity, softmax weights,
and a validation-selected correction gain. The benchmark compares
each frozen forecaster, full-strength and tuned retrieval, a mean of
the most recent residuals, and persistence. Each memory entry contains
the representation at the forecast origin and the error once its
target has been observed. Results include online and fixed memory.

```bash
for dataset in glucose ptb-xl bidmc chbmit; do
  python src/qlstm_experiments.py run --model lstm --dataset "$dataset" \
    --bundle "/tmp/qrescp-qlstm/$dataset.npz" --output "results/lstm-ratl/$dataset"
done
python src/qlstm_experiments.py compare --lstm results/lstm-ratl \
  --qlstm results/qlstm-ratl --output results/lstm-qlstm-ratl/comparison.csv
```

[Matched RMSE and MAE results](../results/lstm-qlstm-ratl/comparison.csv)

With online memory, validation-tuned retrieval reduced RMSE in 11 of
12 dataset–horizon settings for the LSTM and 10 of 12 for the QLSTM.
The uncorrected LSTM had lower RMSE in 9 of 12 settings. With
retrieval, each architecture had lower RMSE in 6 settings. QLSTM with
retrieval led at all three PTB-XL horizons, while LSTM with retrieval
led at all three BIDMC horizons. Retrieval reduced MAE in 11 of 12
settings for each forecaster. The corrected QLSTM had lower MAE than
the corrected LSTM in 8 of 12 settings. With fixed memory, the tuned
corrected LSTM had lower RMSE in 7 of 12 settings. These are descriptive
comparisons on the selected cohorts.

[Online RMSE gains by horizon (PDF)](../results/lstm-qlstm-ratl/online_rmse_gain.pdf)

### QuLTSF on the four physiological datasets

QuLTSF projects each input window to 1024 amplitudes, normalizes the state,
and applies three strongly entangling layers on ten qubits. Its linear head
maps the ten Pauli-Z expectations directly to the three forecast horizons.
The residual correction uses those same expectations as retrieval keys.
[QuLTSF paper](https://arxiv.org/abs/2412.13769) ·
[Reference implementation](https://github.com/chariharasuthan/QuLTSF/blob/main/models/QuLTSF.py)

The benchmark uses the frozen QLSTM cohorts, 12-sample windows, training
schedule, seeds, horizons, and fixed and online memory protocols. The NRMSE
report divides each run's RMSE by the observed test standard deviation of
that participant, averages over seeds, and weights participants equally.

```bash
for dataset in glucose ptb-xl bidmc chbmit; do
  python src/qlstm_experiments.py run --model qultsf --dataset "$dataset" \
    --bundle "/tmp/qrescp-qlstm/$dataset.npz" --output "results/qultsf-ratl/$dataset"
done
python src/qlstm_experiments.py nrmse --bundles /tmp/qrescp-qlstm \
  --output results/qultsf-ratl/nrmse.csv
```

[NRMSE by dataset, horizon, and memory mode](../results/qultsf-ratl/nrmse.csv)

### Similarity and retrieval representations

The experiment crosses six point forecasters (LSTM, GRU, QLSTM, QuLTSF,
Ridge and QRC) with all available retrieval representations on the four
physiological and five synthetic datasets. Each comparison reuses the same
point forecasts, residual labels and causal memory. LSTM and GRU hidden
states and the three quantum models' Pauli-Z readouts use cosine, squared
cosine and RBF similarities. The premeasurement states use squared
fidelity. For QLSTM this is the product of the four circuit fidelities, for
QuLTSF the shared unitary preserves the amplitude overlap, and for QRC we
compute Uhlmann fidelity on the final density matrix.

The real datasets use the saved cohorts and horizons. The synthetic datasets
reuse the main runs' lengths, seeds and horizons, with training and scoring
on separate chronological blocks of each series. The GRU uses a shared
multi-horizon head with 32 hidden units. For each combination, validation
MSE selects the number of neighbors, softmax temperature and correction
strength. Family-level comparisons also select the representation and
similarity within each family on validation. The report averages NRMSE over
seeds, participants, horizons and datasets with equal weights at each level.

```bash
for dataset in glucose ptb-xl bidmc chbmit paper-ar heteroscedastic-ar mackey-glass lorenz regime-scale; do
  python src/similarity_experiments.py --dataset "$dataset" --bundles /tmp/qrescp-qlstm \
    --output "results/similarity-ablation/$dataset"
done
python src/similarity_experiments.py --report results/similarity-ablation
```

[Results by dataset and horizon](../results/similarity-ablation/comparison.csv) ·
[Averages by forecaster and memory mode](../results/similarity-ablation/aggregate.csv) ·
[Online NRMSE gains by dataset](../results/similarity-ablation/family_nrmse.png)

### Learned top-k selection inspired by DeepSeek-V4

The indexer scores causal memory keys with four weighted ReLU dot-product
heads and a low-rank query projection, following the selection rule of the
DeepSeek-V4 indexer. Each key is the GRU hidden state for a 12-sample window.
One indexer per horizon learns a shared ranking from all six frozen
forecasters and all forecast seeds. After top-k selection, the GRU RBF score supplies the
softmax weights for the selected residuals. [DeepSeek-V4 indexer](https://arxiv.org/html/2606.19348v1#S2.SS3.SSS1)

The indexer fits on target timestamps in the 50%–65% block of the
development traces. Its soft target favors neighbors whose observed residual
would have reduced the query's error, averaging a distribution over
candidates for each of the six forecasters. It samples up to 32 query times
per record and seed, and up to 64 causally available candidates per query.
At evaluation, it ranks all entries available under the fixed or online
memory policy. The 65%–80% development block selects the correction settings,
and the final 20% of the test traces is reserved for scoring. The synthetic
series use the same chronological blocks within each independent series.
[RATL soft target](https://arxiv.org/html/2609.03937v1)

The report includes RBF on the standardized input window, RBF on the GRU
embedding, and the indexer in two settings. The matched setting uses the
GRU RBF baseline's number of neighbors, temperature and correction strength.
The tuned setting selects these parameters for the indexer on validation.

```bash
for dataset in glucose ptb-xl bidmc chbmit paper-ar heteroscedastic-ar mackey-glass lorenz regime-scale; do
  python src/indexer_experiments.py --dataset "$dataset" --bundles /tmp/qrescp-qlstm \
    --output "results/deepseek-indexer/$dataset"
done
python src/indexer_experiments.py --report results/deepseek-indexer
```

[NRMSE by dataset and horizon](../results/deepseek-indexer/comparison.csv) ·
[Averages by forecaster and memory mode](../results/deepseek-indexer/aggregate.csv)

### Coherence and memory in QRC residual retrieval

This experiment reuses the QRC point forecasts, seeded Hamiltonians, input
encoding, causal memories, and horizons of the nine-dataset comparison.
For the input replacement channel, the squared fidelity of two coherent
reservoir states factors exactly into the current-input fidelity and the
fidelity of the previous reduced memory. The final, shared unitary
preserves this product. [Fidelity properties](https://arxiv.org/abs/0806.1150)

The controls use the input alone, the memory alone, the diagonal of the
coherent memory, the populations from a reservoir dephased at every
substep, and the entire dephased state. The two memory-population controls
use the same current-input fidelity as the coherent state. RBF on the
12 standardized observations and recency give additional controls.

The matched-setting analysis uses the coherent variant's validation-selected
number of neighbors, temperature, and gain for all fidelity variants. A second
analysis tunes each variant on the same grid. Held-out diagnostics include
overlap with the coherent top 32, the error of the retrieved residuals against
the query's observed residual, and regime agreement on simulations with
known changes. Paired 95% bootstrap intervals resample participants or
independent synthetic series within each dataset, with equal weights over
datasets in the aggregate.

On BIDMC, dense and factorized fidelity calculations agree to within
4.3e-8 in the online test. Near ties change some neighbor selections,
with an NRMSE difference of up to 0.0031 from the earlier dense run.
The coherence ablation uses the factorized calculation throughout.

```bash
for dataset in glucose ptb-xl bidmc chbmit paper-ar heteroscedastic-ar mackey-glass lorenz regime-scale; do
  python src/qrc_coherence_experiments.py --dataset "$dataset" --bundles /tmp/qrescp-qlstm \
    --output "results/qrc-coherence/$dataset"
done
python src/qrc_coherence_experiments.py --report results/qrc-coherence
```

[NRMSE and neighbor overlap](../results/qrc-coherence/ablation.png) ·
[Paired differences](../results/qrc-coherence/paired_intervals.csv) ·
[Results by dataset and horizon](../results/qrc-coherence/comparison.csv)

### Encoding and dynamics across the three quantum architectures

This experiment keeps the point forecasts, residual labels, chronological
splits, and retrieval archives of the nine-dataset similarity benchmark
fixed within each architecture. The controls change only the retrieval
keys. The primary NRMSE comparisons use fixed settings selected for each
model's reference key on validation. A second analysis tunes each key
on the same validation grid. Both fixed and online archives are evaluated.

- **QRC.** The current input contribution and the previous reduced memory
  contribution factor under squared fidelity. The input-only key drops
  the second factor. Two further keys use the same diagonal memory
  readout, with and without dephasing after every unitary substep. The
  input state, including its off-diagonal elements, is injected unchanged
  in both trajectories.
- **QLSTM.** The product fidelity of the four final gate states equals
  the product of squared cosines of the differences in their input
  angles, because the subsequent unitaries are shared across windows.
  The controls use the same angle encoder with either zero recurrent
  hidden state or histories generated with CNOTs disabled or with all
  post-encoding gates disabled. The forecaster and the controls share
  the original trained weights for parameters kept in the intervention.
  Pauli-Z retrieval keys are also evaluated with and without these gates.
- **QuLTSF.** The fidelity of two final states equals the squared
  overlap of their normalized learned amplitudes. The circuit evolves a
  basis for the projection's span to verify this identity. Squared
  cosine on raw standardized windows controls for the learned projection.
  A separate RBF comparison uses the Pauli-Z expectations before versus
  after the circuit.

The script checks both exact fidelity identities on the evaluated
query–candidate pairs before using the equivalent scores for tie
handling. Each architecture includes RBF on the standardized 12-sample
windows and on the trained GRU hidden states. Diagnostics report
overlap of the top 32 neighbors and the error of individual retrieved
residuals. Paired 95% bootstrap intervals average across horizons and
model seeds, resample held-out participants or independent synthetic
series within each dataset, and give each dataset equal weight.

```bash
for dataset in glucose ptb-xl bidmc chbmit paper-ar heteroscedastic-ar mackey-glass lorenz regime-scale; do
  python src/architecture_experiments.py --dataset "$dataset" --bundles /tmp/qrescp-qlstm \
    --output "results/architecture-ablation/$dataset"
done
python src/architecture_experiments.py --report results/architecture-ablation
```

[Paired NRMSE contrasts](../results/architecture-ablation/paired_intervals.csv) ·
[Neighbor diagnostics](../results/architecture-ablation/neighbor_summary.csv) ·
[Figure](../results/architecture-ablation/architecture_contrasts.pdf)

### Delayed regime cue with an independent placebo

Each synthetic series is an ordered stream of episodes. An episode has
12 observations and a one-step-ahead target. The background is a stationary
AR(1) with coefficient 0.65 and unit variance. At 1, 4, or 8 steps before
the forecast origin, one observation is replaced by a noisy cue at
approximately −2 or +2. Before the change in regime, the target follows
the background AR mean plus noise. After the change, the target has an
additional offset of −1.25 or +1.25 determined by the episode's regime.
The placebo uses the same background, targets, and cue noise with an
independent cue sign. The two conditions share the same fitted point
forecaster within each model and delay.

Point forecasters train on 3,072 pre-change episodes. Eight independent
post-change series with informative cues select the correction parameters.
Twenty-four additional independent series are used for both test
conditions, with three model seeds. After an initial history of 128
episodes, each series supplies 128 test forecasts. Each query retrieves
from the previous 128 completed episodes. The reservoir and recurrent
models start every 12-sample episode from their initial state so that
they see the same amount of history.

The QRC comparison holds the diagonal fidelity readout fixed and
dephases after each unitary substep while preserving the injected state.
The QLSTM comparison holds the angle encoder fixed and removes CNOTs
from the history that supplies its final angles. QuLTSF uses fidelity of
the normalized amplitudes from its learned projection. All three use
GRU + RBF, raw-window RBF, and recency as classical controls. RBF on the
known cue position is a positive control using the observed value.

The primary analysis uses shared validation-selected settings within each
dynamic contrast and applies them to both cue conditions. A sensitivity
analysis selects settings separately for each key on the same validation
grid. The metrics are test NRMSE, same-regime membership among the top 32
neighbors, and donor NRMSE. Paired bootstrap intervals resample the 24
test series jointly across the delays and cue conditions, averaging model
seeds within each series. The contrast from 1 to 8 steps uses the
change in the informative-minus-placebo NRMSE effect.

```bash
for delay in 1 4 8; do
  python src/delayed_cue_experiments.py --delay "$delay" --output "results/delayed-cue/lag-$delay"
done
python src/delayed_cue_experiments.py --report results/delayed-cue
```

[Results by delay and condition](../results/delayed-cue/summary.csv) ·
[Paired NRMSE contrasts](../results/delayed-cue/paired_intervals.csv) ·
[Figure](../results/delayed-cue/delayed_cue.pdf)

### FakeSherbrooke noise and finite-shot retrieval

The four physiological cohorts use the original splits, model seeds, point
forecasts and causal archives. RBF similarity acts on the Pauli-Z keys.
The four conditions cross ideal versus calibrated device noise with exact
expectations versus 1,024 measurements per observable. For QLSTM, the
estimated expectations also feed the recurrence. For QRC, noise in the
compiled evolution accumulates throughout the reservoir trajectory.

The noise model uses the archived IBM FakeSherbrooke calibration, with
native-gate errors, relaxation during gates, and measurement errors.
Each circuit is compiled to a connected subset of the first ten physical
qubits. State preparation is idealized in all architectures. The QRC
input replacement channel is also idealized. The simulation samples
separate measurement batches for each Pauli-Z observable, so the shot
count applies per observable. The reported field of study is retrieval
with Pauli-Z keys and frozen point forecasts.

The primary comparison uses the same correction settings selected with
the ideal exact readout. A second analysis retunes the settings on
validation for each simulation condition. Paired bootstrap intervals
resample participants within each dataset and give equal weight to all
four datasets. The run manifests record the backend calibration date,
package versions, shot budget, and compiled gate counts.

```bash
python -m pip install qiskit==2.6.3 qiskit-aer==0.18.4 qiskit-ibm-runtime==0.52.1
for dataset in glucose ptb-xl bidmc chbmit; do
  python src/ibm_noise_experiments.py --dataset "$dataset" --bundles /tmp/qrescp-qlstm \
    --output "results/ibm-noise/$dataset"
done
python src/ibm_noise_experiments.py --report results/ibm-noise
```

[NRMSE by condition](../results/ibm-noise/comparison.csv) ·
[Paired contrasts](../results/ibm-noise/paired_intervals.csv) ·
[Neighbor overlap](../results/ibm-noise/neighbor_summary.csv) ·
[Figure](../results/ibm-noise/ibm_noise.pdf)

### Paired statistical tests for forecast correction

The inference script uses the archived held-out scores for the benchmark,
the architecture and coherence ablations, the delayed cue, FakeSherbrooke,
the learned indexer, and the historical residual retrieval runs.
The primary reporting table uses online memory and test NRMSE.
The historical runs additionally report RMSE within each dataset.

Methods are paired on the participant or series, model seed, and horizon.
The script averages seeds and horizons within each participant or series.
Aggregate effects give equal weight to each dataset. Synthetic series
sharing a generator seed across datasets form a single resampling unit.
The independent series in the delayed-cue experiment are paired across
delays and conditions. For the NRMSE contrasts, a positive effect means
that the method reduced error versus the reference.

Two-sided sign-flip tests use exact enumeration up to 16 independent
units and 49,999 Monte Carlo draws above that threshold. The test assumes
exchangeability of the paired effects under sign reversal. The script
reports nominal 95% intervals from 10,000 paired bootstrap draws.
It resamples participants within each dataset and retains the shared-seed
groups for synthetic series. Holm adjustment applies within each
question, population scope, archive mode, tuning protocol and metric.
The two analytic fidelity identities are recorded as exact equivalences.

```bash
python src/statistical_tests.py --results results --output results/statistical-tests
```

[Primary comparisons](../results/statistical-tests/primary_tests.csv) ·
[All comparisons](../results/statistical-tests/all_tests.csv) ·
[Inference parameters](../results/statistical-tests/run.json)

### Expanded held-out physiological cohorts

The expanded benchmark keeps the original development cohorts, model seeds,
horizons, kernels and validation-selected correction settings. It extends
only the independent test cohorts. The combined results include the original
and added participants. The statistical reports include a separate analysis
restricted to the new participants.

Glucose includes all nine previously unused BIG IDEAs participants.
PTB-XL uses one recording per patient from the full official fold 10.
BIDMC uses the remaining recordings with a usable prefix, causal residual
archive and nonzero test variation. CHB-MIT retains the FP1–F7 channel,
one interictal segment per participant and the four-hour seizure guard of
the original segment reader. The cohort manifests record the source and
inclusion decisions. The raw recordings are supplied separately.

```bash
for dataset in glucose ptb-xl bidmc chbmit; do
  python src/expand_cohorts.py --dataset "$dataset" --original /tmp/qrescp-qlstm \
    --output /tmp/qrescp-expanded --cache /tmp/qrescp-expanded-cache \
    --ptb /path/to/ptb-xl --chbmit-tools /path/to/QRC-EEG/src
  python src/expanded_benchmarks.py --dataset "$dataset" --workers 12 \
    --studies architecture-ablation qrc-coherence deepseek-indexer ibm-noise
  if [ "$dataset" = ptb-xl ] || [ "$dataset" = glucose ]; then
    python src/expanded_benchmarks.py --dataset "$dataset" --workers 12 \
      --studies similarity-ablation --compact-qrc
  else
    python src/expanded_benchmarks.py --dataset "$dataset" --workers 12 --studies similarity-ablation
  fi
done
python src/expanded_analysis.py --results results/expanded
```

Preparing PTB-XL requires WFDB. Preparing CHB-MIT uses the EDF range reader
from the QRC EEG project. The FakeSherbrooke run uses the Qiskit versions
listed in the noise section above. Batch evaluation retains intermediate
scores in the work directory so a retry can resume completed blocks.
For the PTB-XL and glucose similarity studies, the standalone
`--studies similarity-ablation --compact-qrc` run uses the exact
input–memory fidelity factorization and re-scores the original patients
with the same computation used for the added patients.

[Cohort manifests](../results/expanded/cohorts) ·
[Paired tests](../results/expanded/paired_tests.csv) ·
[Gains vs. the original forecaster](../results/expanded/gains.csv) ·
[Fidelity comparison figure](../results/expanded/expanded_fidelity.pdf)

### Held-out sensitivity to the number of neighbors

The expanded-cohort sweep evaluates QRC, QLSTM and QuLTSF with online
memory at 8, 16, 32, 64 and 128 neighbors. It uses each forecaster's
own state fidelity and its Pauli-Z readouts with RBF and cosine similarity.
For each curve, the correction gain and softmax temperature come from
the archived development selection and stay fixed as K changes. The
reported test NRMSE averages seeds and horizons per participant, then
participants per dataset. The `all_four` rows give each dataset equal
weight. `baseline_nrmse` is the corresponding uncorrected forecast.

Each dataset's `run.json` reports the largest absolute difference from
the archived NRMSE at the validation-selected K. Glucose and PTB-XL
agree to floating-point precision. Differences above numerical rounding
are confined to the original BIDMC and CHB-MIT participants. The sweep
uses freshly scored results at all five K values for every participant.

```bash
python src/top_k_experiments.py --workers 12
```

[Plot data by K](../results/expanded/top-k/summary.csv) ·
[Run settings by dataset](../results/expanded/top-k)

### Larger daily time-series benchmarks

The external evaluation uses 2,048 held-out series and 48 disjoint
development series per dataset. It takes the last 768 observations of each
eligible daily series. The IDs are ordered by a fixed seeded hash before
assigning the cohorts. Eligibility requires a complete window with nonzero
variation in the fitting prefix and test block. Exact duplicate normalized
windows are excluded. The per-series fitting prefix supplies the mean and
standard deviation used to put the series on comparable scales for tuning.

- M4 Daily combines the supplied historical and competition evaluation values
  into one chronological record per ID before the benchmark split. [M4 Daily](https://zenodo.org/records/4656548)
- M5 sums daily sales over stores for each product before splitting by product.
  [M5 data and documentation](https://github.com/Nixtla/datasetsforecast/blob/main/datasetsforecast/m5.py)
- Wikipedia Web Traffic uses the daily archive with missing entries represented
  explicitly. [Wikipedia daily archive](https://zenodo.org/records/4656080)
- Australian Weather uses daily rainfall, minimum and maximum temperature,
  and solar radiation. [Australian Weather in the Monash archive](https://forecastingdata.org/)

The forecasts use 1-, 7-, and 14-day horizons and three model seeds. The pretrained models and retrieval settings use the new development cohorts.
The QRC readout uses the first 40% of each individual series.
Test memory admits only residual labels available by the query's forecast
origin. Each dataset runs the architecture and readout ablations, similarity
grid, QRC coherence controls, learned indexer, FakeSherbrooke simulation at
1,024 shots per observable, and held-out K sweep. The pooled report weights
the four datasets equally. Confidence intervals and tests pair scores by
series. Common shocks and related series in a source archive can introduce
dependence among those units, so the nominal intervals describe this
series-level analysis.

```bash
python src/long_series_data.py
for dataset in m4-daily m5-daily wikipedia-daily aus-weather; do
  python src/long_series_experiments.py --dataset "$dataset" --workers 8
done
python src/long_series_analysis.py
```

[Cohort sizes](../results/long-series/cohorts.csv) ·
[Gains vs. uncorrected forecasts](../results/long-series/gains.csv) ·
[Paired tests](../results/long-series/paired_tests.csv) ·
[Plot data by K](../results/long-series/top-k/summary.csv)

### Joint inference across eight real datasets

Run `python src/combined_analysis.py` after generating the expanded physiological
and daily results. The script checks the seed and horizon grid against each
test manifest and reproduces all 48 archived online NRMSE gains before
writing the joint results.

The main two-sided paired test averages the three seeds and three horizons
within each participant or series and weights each dataset equally. The
bootstrap resamples paired units within datasets. The reported percentage
intervals use both the corrected and reference scores in each resample.
`gain_pct` measures the reduction in mean NRMSE, while `macro_pct` averages
the eight percentage reductions.

Related series may share shocks. As a sensitivity analysis, we enumerate
all 256 sign assignments across the eight dataset differences, using
absolute differences for `dataset_effect_p_holm` and percentage reductions
for `dataset_gain_pct_p_holm`. Each analysis applies Holm adjustment across
the six comparisons with uncorrected predictors. Comparisons against
classical retrieval controls form a separate family. The ideal condition
uses fidelity and the simulated device condition uses Pauli Z, so their
difference also reflects a change in representation.

[Joint gains](../results/combined/gains.csv) ·
[Joint tests including controls](../results/combined/paired_tests.csv) ·
[Individual datasets](../results/combined/by_dataset.csv) ·
[Inference settings](../results/combined/inference.json)
