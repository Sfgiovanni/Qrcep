"""Plot per-series NRMSE changes and export a comparison table."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root = Path(__file__).resolve().parent
names = {
    "glucose": "Glucose",
    "ptb-xl": "PTB-XL",
    "bidmc": "BIDMC",
    "chbmit": "CHB-MIT",
    "m4-daily": "M4 Daily",
    "m5-daily": "M5 Daily",
    "wikipedia-daily": "Wikipedia",
    "aus-weather": "Australian Weather",
}
m = pd.read_csv(root / "metrics.csv")
assert len(m) == 288
df = m.groupby(["dataset", "condition"]).nrmse.mean().unstack().loc[list(names)]
df.insert(0, "baseline", m.groupby("dataset").baseline.mean())
df["gain_hardware_pct"] = 100 * (1 - df.kingston_128 / df.baseline)
df["gain_ideal_128_pct"] = 100 * (1 - df.ideal_128 / df.baseline)
df["gain_fake_128_pct"] = 100 * (1 - df.fake_sherbrooke_128 / df.baseline)
hw = m[m.condition == "kingston_128"]
df["improved_seed_horizon_pairs"] = hw.nrmse.lt(hw.baseline).groupby(hw.dataset).sum()
df["series"] = hw.groupby("dataset").subject.first()
df.to_csv(root / "comparison.csv")
print(df.round(4).to_string())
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
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.subplots_adjust(left=0.10, bottom=0.22, top=0.73, right=0.96, wspace=0.62)
fig.text(
    0.035,
    0.91,
    "Residual retrieval with QRC embeddings measured on IBM Kingston",
    fontsize=16,
    weight="bold",
    color="#173345",
)
fig.text(
    0.035,
    0.84,
    "One series per dataset   /   3 seeds   /   3 horizons   /   128 shots per circuit   /   Simulated reservoir history",
    color="#465c70",
)
lo = min(0, df[["gain_hardware_pct", "gain_ideal_128_pct"]].min().min())
hi = max(0, df[["gain_hardware_pct", "gain_ideal_128_pct"]].max().max())
for ax, (pos, title) in zip(axes, [(0, "Physiological signals"), (4, "Daily series")]):
    table = df.iloc[pos : pos + 4]
    ax.set_title(title, loc="left", fontweight="bold", fontsize=11, pad=7)
    ax.axvline(0, lw=1, color="#718293")
    for k, (field, label, col) in enumerate(
        [
            ("gain_ideal_128_pct", "Ideal simulation", "#99afc5"),
            ("gain_hardware_pct", "IBM Kingston", "#016a65"),
        ]
    ):
        y = np.arange(4) * 1.15 + (k - 0.5) * 0.33
        ax.barh(y, table[field], height=0.27, color=col, label=label)
        for yi, x in zip(y, table[field]):
            ax.text(
                x + (1 if x >= 0 else -1),
                yi,
                f"{x:.1f}%",
                fontsize=9,
                va="center",
                ha="left" if x >= 0 else "right",
                color="#203a50",
            )
    ax.set(
        yticks=np.arange(4) * 1.15,
        yticklabels=[names[key] for key in table.index],
        xlim=(lo - 13 if lo < 0 else -2, hi + 14),
        ylim=(4, -0.56),
    )
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dce3e8", lw=0.7)
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
fig.text(
    0.5,
    0.125,
    "Reduction in mean test NRMSE relative to uncorrected QRC",
    ha="center",
    color="#32475b",
)
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="lower center",
    bbox_to_anchor=(0.5, 0.005),
    ncol=2,
    frameon=False,
)
for suffix in ["pdf", "png", "svg"]:
    fig.savefig(root / f"kingston_128.{suffix}", dpi=180)
