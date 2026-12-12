"""Paired inference for the point-forecast experiments in the paper."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from datasets import SYNTHETIC
from qlstm_experiments import SPECS

REAL = tuple(SPECS)
DATASETS = (*REAL, *SYNTHETIC)
QUANTUM = ("QRC", "QLSTM", "QuLTSF")
RNG_SEED = 20261208
BOOTSTRAPS = 10_000
MONTE_CARLO = 49_999
MAX_EXACT_UNITS = 16
PAIR_KEYS = ["dataset", "subject", "seed", "horizon"]
ARCHITECTURE_CONTROLS = {
    "QRC": (("state", "input_only"),
            ("state", "coherent_diagonal"),
            ("coherent_diagonal", "dephased_history")),
    "QLSTM": (("state", "input_only"),
              ("state", "no_entanglers_history"),
              ("state", "no_circuit_history"),
              ("pauli_z", "no_entanglers_z"),
              ("pauli_z", "no_circuit_z")),
    "QuLTSF": (("state", "raw_cosine_squared"), ("pauli_z", "encoded_z")),
}
COHERENCE_CONTROLS = (
    ("coherent_state", "input_only"),
    ("coherent_state", "memory_only"),
    ("coherent_state", "diagonal_memory"),
    ("coherent_state", "dephased_dynamics_memory"),
    ("coherent_state", "dephased_state"),
    ("diagonal_memory", "dephased_dynamics_memory"),
)
CUE_CONTROLS = {"QRC": ("coherent_diagonal", "dephased_history"),
                "QLSTM": ("state", "no_entanglers_history")}
READOUT_CONTRASTS = (("ibm_shots", "ideal_shots"), ("ibm_exact", "ideal_exact"))


@lru_cache(maxsize=32)
def sign_draws(n):
    if n <= MAX_EXACT_UNITS:
        patterns = np.arange(2**n, dtype=np.uint32)[:, None]
        bits = (patterns >> np.arange(n, dtype=np.uint32)) & 1
        return 2 * bits.astype(float) - 1
    rng = np.random.default_rng(np.random.SeedSequence([RNG_SEED, 17, n]))
    return 2 * rng.integers(0, 2, size=(MONTE_CARLO, n), dtype=np.int8).astype(float) - 1


@lru_cache(maxsize=32)
def bootstrap_draws(n, stratum):
    rng = np.random.default_rng(np.random.SeedSequence([RNG_SEED, 31, n, stratum]))
    return rng.integers(n, size=(BOOTSTRAPS, n))


def sign_flip(values, observed):
    exact = len(values) <= MAX_EXACT_UNITS
    cutoff = abs(observed) - 1e-12 * max(1., abs(observed))
    if len(values) > 512:
        # Preserve the original random stream without allocating a multi-GB sign matrix.
        rng = np.random.default_rng(np.random.SeedSequence([RNG_SEED, 17, len(values)]))
        exceed = 0
        for start in range(0, MONTE_CARLO, 512):
            size = min(512, MONTE_CARLO - start)
            bits = rng.integers(0, 2, size=(size, len(values)), dtype=np.int8)
            exceed += np.count_nonzero(np.abs((2 * bits - 1) @ values) >= cutoff)
        return (exceed + 1) / (MONTE_CARLO + 1), "monte_carlo_sign_flip"
    null = np.abs(sign_draws(len(values)) @ values)
    exceed = np.count_nonzero(null >= cutoff)
    if exact:
        return exceed / len(null), "exact_sign_flip"
    return (exceed + 1) / (len(null) + 1), "monte_carlo_sign_flip"


def holm(values):
    order = np.argsort(values)
    adjusted = np.empty(len(values))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(values[order] * (len(values) - np.arange(len(values)))))
    return adjusted


def read_suite(root, suite, datasets=DATASETS, filename="metrics.csv"):
    return pd.concat([pd.read_csv(root / suite / d / filename, dtype={"subject": str}).assign(dataset=d)
                      for d in datasets], ignore_index=True)


def pair_table(rows, metric="nrmse", *, index=PAIR_KEYS, method="representation"):
    table = rows.pivot(index=index, columns=method, values=metric)
    observed = table.to_numpy()
    if table.empty or not np.isfinite(observed).all():
        raise ValueError(f"Incomplete pairing for {metric}.")
    return table


def scopes_for(datasets, *, real_datasets=REAL):
    datasets = tuple(datasets)
    if datasets == ("synthetic_cue",):
        return {"independent_series": datasets}
    real = tuple(d for d in real_datasets if d in datasets)
    synthetic = tuple(d for d in SYNTHETIC if d in datasets)
    scopes = {d: (d,) for d in datasets}
    if len(real) > 1:
        scopes["real"] = real
    if len(synthetic) > 1:
        scopes["synthetic"] = synthetic
    if real and synthetic:
        scopes["all"] = (*real, *synthetic)
    return scopes


def weighted_strata(effects, members):
    """Keep series generated with a shared seed together across datasets."""
    strata = []
    synthetic = {}
    for dataset, effect in zip(members, effects):
        weighted = effect / (len(members) * len(effect))
        if dataset in SYNTHETIC:
            synthetic[dataset] = weighted
        else:
            strata.append(weighted.to_numpy())
    if synthetic:
        by_seed = pd.DataFrame(synthetic)
        availability = by_seed.notna().apply(tuple, axis=1)
        for _, rows in by_seed.groupby(availability):
            strata.append(rows.sum(axis=1).to_numpy())
    return strata


class PairedTests:
    def __init__(self, *, real_datasets=REAL):
        self.rows = []
        self.real_datasets = real_datasets

    def add(self, table, method, reference, *, study, family, model, memory,
            settings, metric="nrmse", contrast="direct", primary_scope=None, identity=False,
            separate_datasets=False):
        values = table[[method, reference]]
        if values.isna().any().any():
            raise ValueError(f"Incomplete pairs for {study}: {method} vs {reference}.")
        if identity and not np.allclose(values[method], values[reference], rtol=0, atol=1e-12):
            raise ValueError("An exact fidelity identity changed the forecasts.")
        units = values.groupby(["dataset", "subject"]).mean()
        direction = 1 if metric in {"regime_match_at_32", "overlap_at_32"} else -1
        info = {"study": study, "family": family, "model": model, "memory": memory,
                "settings": settings, "metric": metric, "contrast": contrast,
                "method": method, "reference": reference, "higher_effect_means": "favors_method"}
        datasets = units.index.get_level_values("dataset").unique()
        scopes = ({name: (name,) for name in datasets} if separate_datasets else
                  scopes_for(datasets, real_datasets=self.real_datasets))
        for scope, members in scopes.items():
            groups = [units.xs(d, level="dataset") for d in members]
            count = len(groups)
            means = np.mean([group.mean().to_numpy() for group in groups], axis=0)
            effects = [direction * (group[method] - group[reference]) for group in groups]
            strata = weighted_strata(effects, members)
            weighted = np.concatenate(strata)
            effect = weighted.sum()
            if identity:
                low, high, p, procedure = 0., 0., np.nan, "analytic_identity"
            else:
                bootstrap = np.sum([x[bootstrap_draws(len(x), i)].sum(axis=1)
                                    for i, x in enumerate(strata)], axis=0)
                low, high = np.quantile(bootstrap, [0.025, 0.975])
                p, procedure = sign_flip(weighted, effect)

            report_pct = metric in {"nrmse", "rmse"} and contrast == "direct" and means[1] > 0
            tier = "primary" if primary_scope == scope and memory == "online" else "secondary"
            group = ("real_by_dataset" if scope in self.real_datasets else
                     "synthetic_by_dataset" if scope in SYNTHETIC else scope)
            self.rows.append({**info, "scope": scope, "multiplicity_scope": group, "tier": tier,
                              "datasets": count, "units": len(weighted), "dataset_unit_pairs": sum(map(len, groups)),
                              "units_favoring_method": np.count_nonzero(weighted > 0),
                              "mean_method": means[0], "mean_reference": means[1],
                              "effect": effect, "gain_pct": 100 * effect / means[1] if report_pct else np.nan,
                              "ci95_lower": low, "ci95_upper": high, "p_raw": p, "test": procedure})

    def report(self):
        frame = pd.DataFrame(self.rows)
        frame["p_holm"] = np.nan
        frame["family_size"] = 0
        eligible = frame[frame.p_raw.notna()]
        blocks = ["family", "multiplicity_scope", "memory", "settings", "metric"]
        for _, group in eligible.groupby(blocks):
            frame.loc[group.index, "p_holm"] = holm(group.p_raw.to_numpy())
            frame.loc[group.index, "family_size"] = len(group)
        return frame


def architecture_tests(root, tests, datasets=DATASETS):
    full = read_suite(root, "architecture-ablation", datasets)
    donors = read_suite(root, "architecture-ablation", datasets, filename="neighbors.csv")
    mechanism_scope = "all" if any(dataset in SYNTHETIC for dataset in datasets) else "real"
    for (model, memory), group in full.groupby(["model", "memory"]):
        fidelity = "encoded" if model == "QuLTSF" else "state"
        tuned = pair_table(group[group.settings.isin(("tuned", "baseline"))])
        tests.add(tuned, fidelity, "none", study="architecture-ablation", family="gain_vs_uncorrected",
                  model=model, memory=memory, settings="tuned", primary_scope="real")
        for comparator in ("gru_rbf", "window_rbf"):
            tests.add(tuned, fidelity, comparator, study="architecture-ablation", family="classical_controls",
                      model=model, memory=memory, settings="tuned", primary_scope="real")
        controls = ARCHITECTURE_CONTROLS[model]
        for setting in ("matched", "tuned"):
            table = pair_table(group[group.settings.eq(setting)])
            for method, reference in controls:
                tests.add(table, method, reference, study="architecture-ablation", family="circuit_mechanisms",
                          model=model, memory=memory, settings=setting,
                          primary_scope=mechanism_scope if setting == "matched" else None)
        if model in ("QLSTM", "QuLTSF"):
            tests.add(tuned, "encoded", "state", study="architecture-ablation", family="fidelity_identity",
                      model=model, memory=memory, settings="tuned", identity=True)

        subset = donors[donors.model.eq(model) & donors.memory.eq(memory)]
        table = pair_table(subset, metric="donor_nrmse")
        for method, reference in controls:
            tests.add(table, method, reference, study="architecture-ablation", family="circuit_mechanisms",
                      model=model, memory=memory, settings="neighbors", metric="donor_nrmse")


def similarity_tests(root, tests, datasets=DATASETS, *, fidelity_controls=False):
    suite = "similarity-ablation"
    raw = read_suite(root, suite, datasets)
    selection = read_suite(root, suite, datasets, filename="selected.csv")
    families = {"hidden": "Classical hidden", "Z": "Pauli Z", "state": "Quantum state"}
    selection["family"] = selection.representation.str.split().str[-1].map(families)
    key = ["dataset", "model", "memory", "horizon", "horizon_unit"]
    modes = ["representation", "similarity"]
    candidates = selection.dropna(subset=["family"]).sort_values(["validation_mse", "gamma", *modes])
    winners = candidates.drop_duplicates([*key, "family"])
    selected = raw.merge(winners[[*key, *modes, "family"]], on=[*key, *modes], validate="many_to_one")
    selected["representation"] = selected.pop("family")
    baseline = raw[raw.representation.isin(("none", "recent"))]
    for (model, memory), group in pd.concat([baseline, selected]).groupby(["model", "memory"]):
        table = pair_table(group)
        for method in families.values():
            for reference in ("none", "recent"):
                tests.add(table, method, reference, study=suite, family="similarity_families_baseline",
                          model=model, memory=memory, settings="validation_selected")
        for reference in ("Classical hidden", "Pauli Z"):
            tests.add(table, "Quantum state", reference, study=suite, family="similarity_families_comparison",
                      model=model, memory=memory, settings="validation_selected")
        if model in QUANTUM:
            own_fidelity = raw[raw.model.eq(model) & raw.memory.eq(memory)
                               & raw.representation.eq(f"{model} state")]
            recency = group[group.representation.eq("recent")]
            combined = pair_table(pd.concat([own_fidelity, recency]))
            tests.add(combined, f"{model} state", "recent", study=suite, family="own_fidelity_vs_recency",
                      model=model, memory=memory, settings="tuned", primary_scope="real")
            if fidelity_controls:
                references = raw[raw.model.eq(model) & raw.memory.eq(memory)
                                 & (raw.representation.eq("none")
                                    | (raw.representation.eq("GRU hidden") & raw.similarity.eq("rbf")))]
                controls = pair_table(pd.concat([own_fidelity, recency, references]))
                for reference in ("none", "recent", "GRU hidden"):
                    tests.add(controls, f"{model} state", reference, study=suite, family="similarity_benchmark",
                              model=model, memory=memory, settings="tuned", primary_scope="real")


def noise_tests(root, tests, datasets=REAL):
    suite = "ibm-noise"
    metrics = read_suite(root, suite, datasets)
    diagnostics = read_suite(root, suite, datasets, filename="neighbors.csv")
    readout_modes = ("ideal_exact", "ideal_shots", "ibm_exact", "ibm_shots")
    for (model, memory), rows in metrics.groupby(["model", "memory"]):
        tuned = pair_table(rows[rows.settings.isin(("tuned", "baseline"))])
        tests.add(tuned, "ibm_shots", "none", study=suite, family="gain_vs_uncorrected",
                  model=model, memory=memory, settings="tuned", primary_scope="real")
        for method in readout_modes[:-1]:
            tests.add(tuned, method, "none", study=suite, family="noise_sensitivity_gain",
                      model=model, memory=memory, settings="tuned")
        for setting in ("matched", "tuned"):
            table = pair_table(rows[rows.settings.eq(setting)])
            for method, reference in READOUT_CONTRASTS:
                tests.add(table, method, reference, study=suite, family="device_noise",
                          model=model, memory=memory, settings=setting,
                          primary_scope="real" if method == "ibm_shots" and setting == "tuned" else None)
            for method, reference in (("ideal_shots", "ideal_exact"), ("ibm_shots", "ibm_exact")):
                tests.add(table, method, reference, study=suite, family="finite_shots",
                          model=model, memory=memory, settings=setting)
            tests.add(table, "ibm_shots", "ideal_exact", study=suite, family="device_noise_total",
                      model=model, memory=memory, settings=setting)
            combined = table.assign(ibm_shot_effect=table.ibm_shots - table.ibm_exact,
                                    ideal_shot_effect=table.ideal_shots - table.ideal_exact)
            tests.add(combined, "ibm_shot_effect", "ideal_shot_effect", study=suite,
                      family="noise_by_shots", model=model, memory=memory, settings=setting,
                      contrast="interaction")

        subset = diagnostics[diagnostics.model.eq(model) & diagnostics.memory.eq(memory)]
        for metric in ("overlap_at_32", "donor_nrmse"):
            table = pair_table(subset, metric=metric)
            for method, reference in READOUT_CONTRASTS:
                tests.add(table, method, reference, study=suite, family="device_noise",
                          model=model, memory=memory, settings="neighbors", metric=metric)


def cue_tests(root, tests):
    delays = (1, 4, 8)
    raw = read_suite(root, "delayed-cue", [f"lag-{d}" for d in delays])
    raw = raw.assign(dataset="synthetic_cue", subject=raw.series.astype(str))
    by = ["dataset", "subject", "seed", "delay", "condition"]
    for (model, setting), rows in raw[raw.settings.isin(("matched", "tuned"))].groupby(["model", "settings"]):
        model_key = "encoded" if model == "QuLTSF" else "state"
        for metric in ("nrmse", "regime_match_at_32"):
            table = pair_table(rows, metric=metric, index=by, method="method")
            info = {"study": "delayed-cue", "model": model, "memory": "online",
                    "settings": setting, "metric": metric}
            for delay in delays:
                for condition in ("informative", "placebo"):
                    group = table.xs((delay, condition), level=("delay", "condition"))
                    for comparator in ("gru_rbf", "window_rbf", "cue_rbf", "recency"):
                        tests.add(group, model_key, comparator, family="cue_baselines",
                                  contrast=f"{condition}_{delay}", **info)
                    if model in CUE_CONTROLS:
                        method, reference = CUE_CONTROLS[model]
                        tests.add(group, method, reference, family="cue_dynamics",
                                  contrast=f"{condition}_{delay}", **info)
                    if setting == "tuned" and metric == "nrmse":
                        baseline = raw[raw.model.eq(model) & raw.settings.eq("baseline")
                                       & raw.delay.eq(delay) & raw.condition.eq(condition)]
                        pairs = group[[model_key]].join(baseline.set_index(["dataset", "subject", "seed"])
                                                        .nrmse.rename("none"), validate="one_to_one")
                        tests.add(pairs, model_key, "none", family="cue_gain_vs_uncorrected",
                                  contrast=f"{condition}_{delay}", **info)
                if metric == "regime_match_at_32":
                    wide = table.xs(delay, level="delay")[model_key].unstack("condition")
                    tests.add(wide, "informative", "placebo", family="cue_regime_match",
                              contrast=f"cue_effect_{delay}", **info)
            if model in CUE_CONTROLS:
                method, reference = CUE_CONTROLS[model]
                contrast = table[method] - table[reference]
                cells = contrast.unstack(["delay", "condition"])
                cue_effect = {}
                for delay in delays:
                    informative = cells[delay, "informative"]
                    placebo = cells[delay, "placebo"]
                    cue_effect[delay] = informative - placebo
                    pairs = pd.DataFrame({"informative": informative, "placebo": placebo})
                    tests.add(pairs, "informative", "placebo", family="cue_interactions",
                              contrast=f"cue_effect_{delay}", **info)
                pairs = pd.DataFrame({"delay_8": cue_effect[8], "delay_1": cue_effect[1]})
                tests.add(pairs, "delay_8", "delay_1", family="cue_interactions",
                          contrast="cue_effect_8_minus_1",
                          primary_scope="independent_series" if setting == "matched" and metric == "nrmse" else None,
                          **info)


def supplementary_tests(root, tests, datasets=DATASETS):
    suite = "qrc-coherence"
    raw = read_suite(root, suite, datasets)
    for (memory, settings), rows in raw[raw.settings.isin(("matched", "tuned"))].groupby(["memory", "settings"]):
        table = pair_table(rows)
        for method, reference in COHERENCE_CONTROLS:
            tests.add(table, method, reference, study=suite, family="qrc_coherence_controls",
                      model="QRC", memory=memory, settings=settings)

    suite = "deepseek-indexer"
    raw = read_suite(root, suite, datasets)
    for (model, memory), rows in raw.groupby(["model", "memory"]):
        table = pair_table(rows)
        for settings, method in (("matched", "Learned top-k, matched settings"), ("tuned", "Learned top-k")):
            for reference in ("GRU hidden", "Observation window"):
                tests.add(table, method, reference, study=suite, family="learned_indexer",
                          model=model, memory=memory, settings=settings)


def historical_tests(root, tests):
    for dataset, (_, _, horizon, _, _) in SPECS.items():
        for model in ("QRC", "QLSTM", "QuLTSF", "LSTM"):
            source = f"{dataset}-ratl" if model == "QRC" else f"{model.lower()}-ratl/{dataset}"
            metrics = pd.read_csv(root / source / "metrics.csv", dtype={"subject": str})
            metrics = metrics.rename(columns={horizon: "horizon"}).assign(dataset=dataset)
            method_prefix = "Hidden-state" if model == "LSTM" else "Quantum"
            for memory, rows in metrics.groupby("memory"):
                table = pair_table(rows, metric="rmse", method="method")
                for setting, name in (("direct", "Direct"), ("tuned", "tuned")):
                    for reference in (model.upper(), "Recent mean"):
                        tests.add(table, f"{method_prefix} {name}", reference, study="historical-ratl",
                                  family="historical_ratl", model=model, memory=memory, settings=setting,
                                  metric="rmse", separate_datasets=True)


def run(results, output):
    tests = PairedTests()
    architecture_tests(results, tests)
    similarity_tests(results, tests)
    noise_tests(results, tests)
    cue_tests(results, tests)
    supplementary_tests(results, tests)
    historical_tests(results, tests)
    report = tests.report()
    keys = ["study", "family", "model", "memory", "settings", "metric", "contrast", "method", "reference", "scope"]
    if report.duplicated(keys).any():
        raise ValueError("Duplicate statistical comparisons.")
    report = report.sort_values(keys).reset_index(drop=True)
    output.mkdir(parents=True, exist_ok=True)
    report.to_csv(output / "all_tests.csv", index=False)
    report[report.tier.eq("primary")].to_csv(output / "primary_tests.csv", index=False)
    manifest = {
        "primary_metric": "nrmse",
        "primary_memory": "online",
        "unit": "held-out participant or independent synthetic series",
        "unit_aggregation": "mean over matched seeds and horizons",
        "dataset_aggregation": "equal weight per dataset",
        "effect": "positive favors method",
        "sign_flip": "two-sided exact or Monte Carlo",
        "max_units_exact": MAX_EXACT_UNITS,
        "monte_carlo_draws": MONTE_CARLO,
        "bootstrap_draws": BOOTSTRAPS,
        "bootstrap": "resample participants within dataset and synthetic seeds within shared-availability strata",
        "synthetic_seed_groups": "shared series seeds across synthetic datasets use a common sign and bootstrap draw",
        "multiplicity": "Holm within family, multiplicity scope, memory, settings and metric",
        "seed": RNG_SEED,
    }
    (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(report)} contrasts, including {report.tier.eq('primary').sum()} primary contrasts.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/statistical-tests"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.results, args.output)


if __name__ == "__main__":
    main()
