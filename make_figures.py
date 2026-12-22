"""
make_figures.py
---------------
Redraws two charts from the CSV files in results/ using exactly the same plotting code as
evaluate.py and threshold_sweep.py, but with readable model names instead of the internal
experiment names (e.g. "+ETIS+BKAI" instead of "multicentre3"). No GPU needed.

    python make_figures.py

Overwrites results/domain_shift.png and results/recall_vs_false_alarms.png.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# same default font as the original Colab/Kaggle runs
plt.rcParams["font.family"] = "DejaVu Sans"

OUT = Path("results")
EXPERIMENTS = ["baseline", "strongaug", "multicentre", "multicentre3", "multicentre4", "finetune"]
LABELS = {
    "baseline": "Baseline",
    "strongaug": "Strong aug.",
    "multicentre": "+ETIS",
    "multicentre3": "+ETIS+BKAI",
    "multicentre4": "+ETIS+BKAI\n+PolypGen",
    "finetune": "Fine-tuned",
}
COLORS = {"baseline": "#3B6EA8", "strongaug": "#8A8A8A", "multicentre": "#2E9E6B",
          "multicentre3": "#7B4FB0", "multicentre4": "#C2417A", "finetune": "#D9822B"}
TARGET_RECALL = 0.95


def domain_shift():
    df = pd.read_csv(OUT / "results.csv")
    pivot = df.pivot(index="experiment", columns="dataset", values="mAP50")
    pivot = pivot.reindex([e for e in EXPERIMENTS if e in pivot.index])
    cols = ["Kvasir (same hospital)", "CVC-ClinicDB (new hospital)"]
    x = np.arange(len(pivot))
    width = 0.38
    colors = ["#3B6EA8", "#D9822B"]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, col in enumerate(cols):
        vals = pivot[col].values
        bars = ax.bar(x + (i - 0.5) * width, vals, width, label=col, color=colors[i])
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=9)
    ax.set_xticks(x, [LABELS[e] for e in pivot.index])
    ax.set_ylabel("mAP@0.5")
    ax.set_ylim(0, 1.05)
    ax.set_title("Polyp detection: same hospital vs a new hospital")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "domain_shift.png", dpi=200)
    plt.close(fig)


def recall_vs_false_alarms():
    df = pd.read_csv(OUT / "threshold_sweep.csv")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for exp, g in df.groupby("experiment", sort=False):
        ax.plot(g["false alarms per frame"], g["recall"], marker="o", ms=3,
                label=LABELS.get(exp, exp).replace("\n", ""), color=COLORS.get(exp))
        for _, row in g[g["threshold"].isin([0.1, 0.25, 0.5])].iterrows():
            ax.annotate(f"{row['threshold']:.2f}", (row["false alarms per frame"], row["recall"]),
                        textcoords="offset points", xytext=(4, -10), fontsize=7, color=COLORS.get(exp))
    ax.axhline(TARGET_RECALL, ls="--", lw=1, color="#C0392B")
    ax.text(ax.get_xlim()[1], TARGET_RECALL, f" target recall {TARGET_RECALL:.0%}",
            va="bottom", ha="right", fontsize=8, color="#C0392B")
    ax.set_xlabel("False alarms per frame (lower is better)")
    ax.set_ylabel("Recall: share of polyps caught (higher is better)")
    ax.set_title("Catching more polyps costs more false alarms (new hospital)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "recall_vs_false_alarms.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    domain_shift()
    recall_vs_false_alarms()
    print("Saved results/domain_shift.png and results/recall_vs_false_alarms.png")
