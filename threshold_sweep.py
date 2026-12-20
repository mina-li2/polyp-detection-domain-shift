"""
threshold_sweep.py
------------------
Missing a polyp is worse than a false alarm. For each confidence threshold, this
shows how many real polyps are caught (recall) and how many false alarms appear
per frame, on the CVC-ClinicDB test sequences (the "new hospital").

No training: each model runs once, then every threshold is tested.

Outputs (in results/):
  threshold_sweep.csv           recall + false alarms per frame at every threshold
  recall_vs_false_alarms.png    the trade-off curve for each model

Usage:
    python threshold_sweep.py
    python threshold_sweep.py --target-recall 0.95
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from metrics import frame_stats, predict_folder, weights_for

EXPERIMENTS = ["baseline", "strongaug", "multicentre", "multicentre3", "multicentre4", "finetune"]
COLORS = {"baseline": "#3B6EA8", "strongaug": "#8A8A8A", "multicentre": "#2E9E6B", "multicentre3": "#7B4FB0", "multicentre4": "#C2417A", "finetune": "#D9822B"}
IMG_DIR = Path("data/yolo/cvc/images/test")
THRESHOLDS = np.round(np.arange(0.05, 0.91, 0.05), 2)
OUT = Path("results")


def sweep(exp, images):
    weights = weights_for(exp)
    if weights is None:
        print(f"skipping {exp}: no weights")
        return []
    data = predict_folder(weights, images)
    rows = []
    for t in THRESHOLDS:
        s = frame_stats(data, t)
        rows.append({"experiment": exp, "threshold": t, "recall": round(s["recall"], 3),
                     "missed polyps": s["missed"], "false alarms": s["false_alarms"],
                     "false alarms per frame": round(s["fa_per_frame"], 3)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-recall", type=float, default=0.95)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    images = sorted(IMG_DIR.iterdir())
    df = pd.DataFrame([r for exp in EXPERIMENTS for r in sweep(exp, images)])
    if df.empty:
        raise SystemExit("No trained models found.")
    df.to_csv(OUT / "threshold_sweep.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for exp, g in df.groupby("experiment", sort=False):
        ax.plot(g["false alarms per frame"], g["recall"], marker="o", ms=3,
                label=exp, color=COLORS.get(exp))
        for _, row in g[g["threshold"].isin([0.1, 0.25, 0.5])].iterrows():
            ax.annotate(f"{row['threshold']:.2f}", (row["false alarms per frame"], row["recall"]),
                        textcoords="offset points", xytext=(4, -10), fontsize=7, color=COLORS.get(exp))
    ax.axhline(args.target_recall, ls="--", lw=1, color="#C0392B")
    ax.text(ax.get_xlim()[1], args.target_recall, f" target recall {args.target_recall:.0%}",
            va="bottom", ha="right", fontsize=8, color="#C0392B")
    ax.set_xlabel("False alarms per frame (lower is better)")
    ax.set_ylabel("Recall: share of polyps caught (higher is better)")
    ax.set_title("Catching more polyps costs more false alarms (new hospital)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "recall_vs_false_alarms.png", dpi=200)

    print(f"\nCVC test set: {len(images)} frames")
    print(f"Threshold 0.25 (the usual default) vs the threshold needed for {args.target_recall:.0%} recall:\n")
    for exp, g in df.groupby("experiment", sort=False):
        d = g[g["threshold"] == 0.25].iloc[0]
        hit = g[g["recall"] >= args.target_recall]
        print(f"{exp:10s} @0.25: recall {d['recall']:.3f}, missed {d['missed polyps']}, "
              f"false alarms/frame {d['false alarms per frame']:.2f}")
        if len(hit):
            b = hit.sort_values("threshold").iloc[-1]
            print(f"{'':10s} to reach {args.target_recall:.0%} recall: threshold {b['threshold']:.2f}, "
                  f"missed {b['missed polyps']}, false alarms/frame {b['false alarms per frame']:.2f}")
        else:
            print(f"{'':10s} never reaches {args.target_recall:.0%} recall "
                  f"(best: {g['recall'].max():.3f} at threshold {g.loc[g['recall'].idxmax(), 'threshold']:.2f})")
    print(f"\nSaved {OUT/'threshold_sweep.csv'} and {OUT/'recall_vs_false_alarms.png'}")


if __name__ == "__main__":
    main()
