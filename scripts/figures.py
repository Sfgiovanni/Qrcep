"""Build the paper tables and plots from checked-in results, without training."""

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1] / "results"
MODELS = ("QRC", "QLSTM", "QuLTSF")
COLORS = ("#086B72", "#B55121", "#534997")
CONDITIONS = {"architecture-ablation": "Ideal fidelity", "ibm-noise": "IBM noise simulation"}
NAMES = {"glucose": "Glucose", "ptb-xl": "PTB-XL", "bidmc": "BIDMC", "chbmit": "CHB-MIT",
         "m4-daily": "M4 Daily", "m5-daily": "M5 Daily", "wikipedia-daily": "Wikipedia",
         "aus-weather": "Australian Weather"}


def export(fig, output, name):
    for extension in ("pdf", "png", "svg"):
        fig.savefig(output / f"{name}.{extension}", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def gains(output):
    scores = pd.read_csv(ROOT / "combined/by_dataset.csv").query("reference == 'none'").copy()
    scores["condition"] = scores.study.map(CONDITIONS)
    scores["dataset"] = scores.scope.map(NAMES)
    if len(scores) != 48 or scores[["condition", "dataset"]].isna().any().any():
        raise ValueError("Expected both conditions for each of 24 model/dataset pairs")
    scores[["dataset", "model", "condition", "units", "mean_reference", "mean_method",
            "gain_pct", "p_holm"]].to_csv(output / "by_dataset.csv", index=False)
    pooled = pd.read_csv(ROOT / "combined/gains.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4), sharey=True)
    fig.subplots_adjust(left=.12, right=.98, bottom=.25, top=.78, wspace=.1)
    for ax, (study, label) in zip(axes, CONDITIONS.items()):
        ax.set_title(label, loc="left", fontsize=13, pad=14, weight="bold")
        ax.axvline(0, color="#536575", lw=1)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E0E7EB", lw=.75)
        for i, (model, color) in enumerate(zip(MODELS, COLORS)):
            row = pooled[(pooled.study == study) & (pooled.model == model)].iloc[0]
            y = 2 - i
            x = row.gain_pct
            ax.plot([row.gain_pct_ci95_lower, row.gain_pct_ci95_upper], [y, y], "|-",
                    color=color, lw=2, markersize=8)
            ax.scatter(x, y, s=72, color=color, zorder=3, edgecolor="white")
            ax.text(row.gain_pct_ci95_upper + 1.5, y, f"{x:.1f}%", va="center", color=color, weight="bold")
        ax.set(xticks=range(-10, 41, 10), xlim=(-15, 53), ylim=(-.55, 2.55),
               yticks=[2, 1, 0], yticklabels=MODELS)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    fig.text(.52, .06, "Reduction in mean NRMSE vs. uncorrected forecast (95% CI)", ha="center")
    export(fig, output, "nrmse")


def top_k(output):
    combined = pd.concat([pd.read_csv(ROOT / group / "top-k/summary.csv")
                          for group in ("expanded", "long-series")], ignore_index=True)
    rows = combined[combined.dataset.ne("all_four")]
    keys = ["model", "similarity", "neighbors"]
    if len(rows) != 360 or not rows.groupby(keys).dataset.nunique().eq(8).all():
        raise ValueError("Missing K results")
    avg = rows.groupby(keys, as_index=False)[["nrmse", "baseline_nrmse"]].mean()
    avg.to_csv(output / "top_k_all_eight.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for ax, model in zip(axes, MODELS):
        group = avg[avg.model.eq(model)]
        ax.set_title(model, loc="left", fontweight="bold")
        ax.grid(axis="y", color="#E0E7EB", lw=.75)
        for key, label, marker, color in zip(("fidelity", "rbf", "cosine"),
                                            ("Fidelity", "Z + RBF", "Z + cosine"), "os^", COLORS):
            curve = group[group.similarity.eq(key)].sort_values("neighbors")
            ax.plot(curve.neighbors.astype(str), curve.nrmse, marker=marker, color=color, label=label)
        ax.set_xlabel("Neighbors (K)")
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    axes[0].set_ylabel("Mean test NRMSE")
    axes[0].legend(fontsize=8, frameon=False)
    export(fig, output, "top_k")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("build/figures"))
    target = parser.parse_args().output
    target.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "text.color": "#163044", "axes.labelcolor": "#163044",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                         "axes.spines.bottom": False, "xtick.major.size": 0, "ytick.major.size": 0,
                         "xtick.color": "#344B60", "ytick.color": "#344B60", "pdf.fonttype": 42,
                         "svg.fonttype": "none"})
    gains(target)
    top_k(target)
