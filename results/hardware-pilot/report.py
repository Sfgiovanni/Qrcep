"""Build the hardware pilot summary and plot after replaying all three jobs."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root = Path(__file__).resolve().parent
rows = pd.read_csv(root / "metrics.csv")
if (
    len(rows) != 144
    or rows.duplicated(["dataset", "seed", "horizon_days", "condition"]).any()
):
    raise ValueError("Missing or duplicate pilot results.")
datasets = {
    "m4-daily": "M4 Daily",
    "m5-daily": "M5 Daily",
    "wikipedia-daily": "Wikipedia",
    "aus-weather": "Australian Weather",
}
main = rows.groupby(["dataset", "condition"]).nrmse.mean().unstack().loc[list(datasets)]
main.insert(0, "baseline", rows.groupby("dataset").baseline.mean())
main["hardware_gain_pct"] = 100 * (1 - main.kingston_512 / main.baseline)
main["hardware_minus_ideal_512"] = main.kingston_512 - main.ideal_512
main["series"] = rows.groupby("dataset").subject.first()
main.to_csv(root / "comparison.csv")
print(main.round(6).to_string())
print("Mean per-series reduction", main.hardware_gain_pct.mean())
print("Pooled reduction", 100 * (1 - main.kingston_512.mean() / main.baseline.mean()))
print("By horizon and series:")
hardware = rows[rows.condition.eq("kingston_512")]
print(
    "Improved cells",
    int((hardware.nrmse < hardware.baseline).sum()),
    "/",
    len(hardware),
)
by_h = hardware.groupby(["dataset", "horizon_days"])[["baseline", "nrmse"]].mean()
by_h["gain_pct"] = 100 * (1 - by_h.nrmse / by_h.baseline)
by_h.to_csv(root / "by_horizon.csv")
print(by_h.round(4).to_string())
plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "ytick.major.size": 0,
        "xtick.major.size": 0,
        "axes.labelcolor": "#32475b",
    }
)
fig, ax = plt.subplots(figsize=(9.4, 4.4))
fig.subplots_adjust(left=0.23, bottom=0.18, top=0.75, right=0.95)
fig.text(
    0.04,
    0.91,
    "QRC residual retrieval on IBM Kingston",
    fontsize=16,
    weight="bold",
    color="#173345",
)
fig.text(
    0.04,
    0.84,
    "One test series per dataset  /  3 seeds  /  1, 7 and 14 days  /  512 shots per circuit",
    color="#465c70",
)
for k, (field, label, color) in enumerate(
    [
        ("ideal_z", "Exact Pauli Z", "#9baac3"),
        ("ideal_512", "Ideal, 512 shots", "#d77734"),
        ("kingston_512", "IBM Kingston", "#086f71"),
    ]
):
    ys = np.arange(4) * 1.26 + (k - 1) * 0.29
    gain = 100 * (1 - main[field] / main.baseline)
    ax.barh(ys, gain, color=color, label=label, height=0.23)
    for i, x in enumerate(gain):
        ax.text(
            x + 1.2,
            ys[i],
            f"{x:.1f}%",
            ha="left",
            va="center",
            color="#21384a",
            fontsize=9,
        )
ax.set(
    yticks=np.arange(4) * 1.26,
    yticklabels=list(datasets.values()),
    xlim=(0, 104),
    ylim=(4.36, -0.58),
)
ax.set_axisbelow(True)
ax.grid(axis="x", color="#dce3e8", lw=0.7)
ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
ax.set_xlabel("Reduction in mean test NRMSE vs. uncorrected QRC", labelpad=9)
ax.legend(
    loc="lower left", bbox_to_anchor=(-0.02, 0.985), ncol=3, frameon=False, fontsize=9
)
for suffix in ["pdf", "png", "svg"]:
    fig.savefig(root / f"pilot.{suffix}", dpi=170)
