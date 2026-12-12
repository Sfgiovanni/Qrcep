"""Report expanded physiological-cohort performance with paired tests."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from statistical_tests import (
    ARCHITECTURE_CONTROLS,
    COHERENCE_CONTROLS,
    QUANTUM,
    READOUT_CONTRASTS,
    REAL,
    PairedTests,
    pair_table,
)

TRIALS = ("architecture-ablation", "similarity-ablation", "ibm-noise", "qrc-coherence", "deepseek-indexer")


def read_metrics(root, study, cohort):
    columns = ["subject", "seed", "horizon", "model", "memory", "representation", "similarity", "nrmse"]
    if study in ("architecture-ablation", "ibm-noise", "qrc-coherence"):
        columns.append("settings")
    frames = []
    for dataset in REAL:
        where = root / study / dataset
        meta = json.loads((where / "run.json").read_text())
        selected = set(meta["new_test"] if cohort == "new_only" else meta["test"])
        rows = pd.read_csv(where / "metrics.csv", usecols=columns, dtype={"subject": str})
        rows = rows[rows.memory.eq("online") & rows.subject.isin(selected)]
        if set(rows.subject) != selected:
            raise ValueError(f"Missing held-out participants for {study}/{dataset}.")
        frames.append(rows.assign(dataset=dataset))
    return pd.concat(frames, ignore_index=True)


def select_similarity(rows):
    # Pair the evaluated forecaster's state fidelity with the three references
    # shown in the efficacy figure.
    state = rows.representation.eq(rows.model + " state") & rows.similarity.eq("fidelity")
    observed = (rows.representation.eq("none") & rows.similarity.eq("none")
                | rows.representation.eq("recent") & rows.similarity.eq("recency")
                | rows.representation.eq("GRU hidden") & rows.similarity.eq("rbf"))
    return rows[rows.model.isin(QUANTUM) & (state | observed)]


def run_comparisons(root, cohort):
    tests = PairedTests()
    for study in TRIALS:
        rows = read_metrics(root, study, cohort)
        if study == "similarity-ablation":
            rows = select_similarity(rows)
        for model, group in rows.groupby("model"):
            common = {"study": study, "model": model, "memory": "online"}
            if study == "architecture-ablation":
                fidelity = "encoded" if model == "QuLTSF" else "state"
                table = pair_table(group[group.settings.isin(("tuned", "baseline"))])
                tests.add(table, fidelity, "none", family="gain_vs_uncorrected", settings="tuned",
                          primary_scope="real", **common)
                for reference in ("gru_rbf", "window_rbf"):
                    tests.add(table, fidelity, reference, family="classical_controls", settings="tuned",
                              primary_scope="real", **common)
                for settings in ("matched", "tuned"):
                    matched = pair_table(group[group.settings.eq(settings)])
                    for method, reference in ARCHITECTURE_CONTROLS[model]:
                        tests.add(matched, method, reference, family="circuit_mechanisms", settings=settings,
                                  primary_scope="real" if settings == "matched" else None, **common)
                if model in ("QLSTM", "QuLTSF"):
                    tests.add(table, "encoded", "state", family="fidelity_identity", settings="tuned",
                              identity=True, **common)
            elif study == "similarity-ablation":
                table = pair_table(group)
                for reference in ("none", "recent", "GRU hidden"):
                    tests.add(table, f"{model} state", reference, family="similarity_benchmark",
                              settings="tuned", primary_scope="real", **common)
            elif study == "ibm-noise":
                table = pair_table(group[group.settings.isin(("tuned", "baseline"))])
                tests.add(table, "ibm_shots", "none", family="gain_vs_uncorrected", settings="tuned",
                          primary_scope="real", **common)
                for settings in ("matched", "tuned"):
                    table = pair_table(group[group.settings.eq(settings)])
                    for method, reference in READOUT_CONTRASTS:
                        tests.add(table, method, reference, family="device_noise", settings=settings,
                                  primary_scope="real" if method == "ibm_shots" else None, **common)
                    tests.add(table, "ideal_shots", "ideal_exact", family="finite_shots",
                              settings=settings, **common)
            elif study == "qrc-coherence":
                for settings in ("matched", "tuned"):
                    table = pair_table(group[group.settings.eq(settings)])
                    for method, reference in COHERENCE_CONTROLS:
                        tests.add(table, method, reference, family="qrc_coherence_controls",
                                  settings=settings, **common)
            else:
                table = pair_table(group)
                for settings, method in (("matched", "Learned top-k, matched settings"),
                                         ("tuned", "Learned top-k")):
                    for reference in ("GRU hidden", "Observation window"):
                        tests.add(table, method, reference, family="learned_indexer", settings=settings, **common)
        print(f"{cohort}: {study} contrasts computed", flush=True)
    return tests.report().assign(test_cohort=cohort)


def plot_fidelity(frame, output):
    import matplotlib.pyplot as plt

    filters = (
        frame.study.eq("similarity-ablation") & frame.test_cohort.eq("expanded")
        & frame.multiplicity_scope.eq("real_by_dataset")
    )
    shown = frame[filters]
    datasets = {"glucose": "Glucose", "ptb-xl": "PTB-XL", "bidmc": "BIDMC", "chbmit": "CHB-MIT"}
    style = (
        ("none", "No correction", "#c18521", "o", -0.22),
        ("recent", "Recent residuals", "#287974", "s", 0.00),
        ("GRU hidden", "GRU + RBF", "#25496a", "D", 0.22),
    )
    positions = np.arange(len(datasets))
    fig = plt.figure(figsize=(8, 3.7), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=(1, 0.15))
    first = fig.add_subplot(grid[0, 0])
    axes = [first, *(fig.add_subplot(grid[0, i], sharex=first, sharey=first) for i in (1, 2))]
    for i, (ax, model) in enumerate(zip(axes, QUANTUM)):
        by_model = shown[shown.model.eq(model)]
        for reference, title, color, marker, offset in style:
            rows = by_model[by_model.reference.eq(reference)].set_index("scope").loc[list(datasets)]
            err = np.maximum(0, np.array([rows.effect - rows.ci95_lower, rows.ci95_upper - rows.effect]))
            ax.errorbar(rows.effect, positions + offset, xerr=err, fmt=marker, label=title,
                        color=color, capsize=2, markersize=4, linewidth=1.2)
        ax.set_title(f"({chr(97 + i)}) {model}", loc="left", fontweight="bold")
        ax.axvline(0, color="#858585", linewidth=1, linestyle="--")
        ax.set_yticks(positions, datasets.values())
        ax.tick_params(axis="y", labelleft=i == 0)
        ax.grid(axis="x", color="#e3e3e3")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    footer = fig.add_subplot(grid[1, :])
    footer.set_axis_off()
    footer.text(0.5, 0.82, "ΔNRMSE (reference − fidelity retrieval)", fontsize=10, ha="center", va="center")
    footer.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(output / f"expanded_fidelity.{extension}", dpi=300)
    plt.close(fig)


def run(root):
    complete = pd.concat([run_comparisons(root, cohort) for cohort in ("expanded", "new_only")], ignore_index=True)
    complete.to_csv(root / "paired_tests.csv", index=False)
    complete[complete.tier.eq("primary")].to_csv(root / "primary_tests.csv", index=False)
    gains = complete[complete.family.eq("gain_vs_uncorrected")].copy()
    gains.to_csv(root / "gains.csv", index=False)
    plot_fidelity(complete, root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/expanded"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.results)
