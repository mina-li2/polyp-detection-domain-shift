"""
make_figures.py
---------------
Redraws the paper / README charts from the CSV files in results/, with readable model names.
No GPU or trained models needed: run it after evaluate.py, threshold_sweep.py and solutions.py.

    python make_figures.py

Overwrites results/domain_shift.png, results/recall_vs_false_alarms.png and
results/solutions_curve.png.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R = Path("results")

# Display order, readable names and colours (the multi-hospital models share a purple scale)
MODELS = [
    ("baseline", "Norway only\n(baseline)", "#3B6EA8"),
    ("strongaug", "Strong\naugmentation", "#8C8C8C"),
    ("finetune", "Fine-tuned\n(+103 CVC frames)", "#D98A2B"),
    ("multicentre", "+ Paris", "#B9A3D6"),
    ("multicentre3", "+ Paris\n+ Hanoi", "#8A63C2"),
    ("multicentre4", "+ Paris + Hanoi\n+ PolypGen", "#4B2A8C"),
]
NAME = {k: n.replace("\n", " ") for k, n, _ in MODELS}
COLOR = {k: c for k, _, c in MODELS}

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def domain_shift():
    df = pd.read_csv(R / "results.csv")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    w = 0.38
    for i, (k, label, _) in enumerate(MODELS):
        rows = df[df.experiment == k].set_index("dataset")["mAP50"]
        same = rows[[d for d in rows.index if "Kvasir" in d][0]]
        new = rows[[d for d in rows.index if "CVC" in d][0]]
        b1 = ax.bar(i - w / 2, same, w, color="#BFCFE3", edgecolor="#3B6EA8", label="Kvasir (training hospital)" if i == 0 else None)
        b2 = ax.bar(i + w / 2, new, w, color="#3B6EA8", label="CVC-ClinicDB (new hospital)" if i == 0 else None)
        for b, v in ((b1[0], same), (b2[0], new)):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([m[1] for m in MODELS], fontsize=9)
    ax.set_ylim(0.75, 1.0)
    ax.set_ylabel("mAP50")
    ax.set_title("Same hospital vs new hospital (seed 42)", fontsize=11)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    ax.axvline(2.5, color="#DDDDDD", lw=1)
    fig.tight_layout()
    fig.savefig(R / "domain_shift.png", dpi=200)
    plt.close(fig)


def recall_vs_false_alarms():
    df = pd.read_csv(R / "threshold_sweep.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for k, _, c in MODELS:
        g = df[df.experiment == k].sort_values("false alarms per frame")
        if g.empty:
            continue
        lw = 2.4 if k in ("baseline", "multicentre4") else 1.4
        ax.plot(g["false alarms per frame"], g["recall"], "-", color=c, lw=lw, label=NAME[k])
        p = g[(g.threshold - 0.10).abs() < 1e-9]
        if not p.empty:
            ax.plot(p["false alarms per frame"], p["recall"], "o", color=c, ms=6, mec="white", mew=1)
    ax.axhline(0.95, ls="--", lw=1, color="#C0392B")
    ax.text(0.005, 0.953, "95% recall", color="#C0392B", fontsize=8, va="bottom")
    ax.set_xlim(0, 0.45)
    ax.set_ylim(0.5, 1.0)
    ax.set_xlabel("False alarms per frame (lower is better)")
    ax.set_ylabel("Recall: share of polyp boxes found")
    ax.set_title("Recall vs false alarms on the new hospital (dots = threshold 0.10)", fontsize=11)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(R / "recall_vs_false_alarms.png", dpi=200)
    plt.close(fig)


def solutions_curve(budget=0.3):
    df = pd.read_csv(R / "solutions.csv")
    colors = {"baseline": "#3B6EA8", "colour norm": "#2E9E6A", "temporal": "#D98A2B",
              "colour norm + temporal": "#B03A5B"}
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for v, g in df.groupby("variant", sort=False):
        g = g.sort_values("false alarms per frame")
        ax.plot(g["false alarms per frame"], g["recall"], "-o", ms=3, lw=1.8 if v == "baseline" else 1.3,
                color=colors.get(v), label=v)
    ax.axvline(budget, ls="--", lw=1, color="#888888")
    ax.text(budget + 0.01, 0.52, f"{budget} false alarms / frame", fontsize=8, color="#666666", rotation=90, va="bottom")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0.5, 1.0)
    ax.set_xlabel("False alarms per frame (lower is better)")
    ax.set_ylabel("Recall: share of polyp boxes found")
    ax.set_title("Fixes without retraining (baseline model, new hospital)", fontsize=11)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(R / "solutions_curve.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    domain_shift()
    recall_vs_false_alarms()
    solutions_curve()
    print("Saved results/domain_shift.png, results/recall_vs_false_alarms.png, results/solutions_curve.png")
