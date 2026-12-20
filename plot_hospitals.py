"""
plot_hospitals.py
-----------------
The headline figure: how performance at the unseen hospital (CVC-ClinicDB,
Barcelona) changes as more hospitals are added to training.

  1 hospital  = baseline      (Norway)
  2 hospitals = multicentre   (Norway + Paris)
  3 hospitals = multicentre3  (Norway + Paris + Hanoi)
  4 datasets  = multicentre4  (+ PolypGen, itself 6 centres)

Reads results/seeds.csv (from seeds_compare.py): mean and standard deviation over
the 3 seeds, one panel per metric.

Output: results/hospitals_curve.png

Usage:
    python plot_hospitals.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

OUT = Path("results")
STEPS = [("baseline", 1, "Norway"),
         ("multicentre", 2, "+ Paris"),
         ("multicentre3", 3, "+ Hanoi"),
         ("multicentre4", 4, "+ PolypGen\n(6 centres)")]
PANELS = [("mAP50", "mAP50"),
          ("recall @0.10", "Recall at screening threshold 0.10"),
          ("polyps caught >=50% frames", "Polyps caught in ≥50% of frames (of 21)")]
COLOR = "#3B6EA8"


def main():
    df = pd.read_csv(OUT / "seeds.csv")
    rows = []
    for model, n, label in STEPS:
        g = df[df["model"] == model]
        if g.empty:
            continue
        rows.append({"n": n, "label": label, "runs": len(g),
                     **{f"{c} mean": g[c].mean() for c, _ in PANELS},
                     **{f"{c} sd": g[c].std(ddof=0) for c, _ in PANELS}})
    s = pd.DataFrame(rows)
    if len(s) < 2:
        raise SystemExit("Need at least two of baseline / multicentre / multicentre3 in results/seeds.csv")

    fig, axes = plt.subplots(1, len(PANELS), figsize=(11, 3.6))
    for ax, (col, title) in zip(axes, PANELS):
        m, sd = s[f"{col} mean"], s[f"{col} sd"]
        ax.errorbar(s["n"], m, yerr=sd, marker="o", ms=6, capsize=4, lw=1.8, color=COLOR)
        for x, y, e in zip(s["n"], m, sd):
            txt = f"{y:.1f}" if "polyps" in col else f"{y:.3f}"
            ax.annotate(txt, (x, y + e), textcoords="offset points", xytext=(0, 6),
                        ha="center", fontsize=8)
        ax.set_xticks(s["n"], [f"{n}\n{l}" for n, l in zip(s["n"], s["label"])], fontsize=8)
        ax.set_xlim(0.6, s["n"].max() + 0.4)
        lo, hi = (m - sd).min(), (m + sd).max()
        pad = (hi - lo) * 0.35 + (0.5 if "polyps" in col else 0.01)
        top = hi + pad * 1.6
        if "polyps" in col:
            top = min(top, 21.6)  # 21 polyps is the maximum
        ax.set_ylim(lo - pad, top)
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_xlabel("Training datasets", fontsize=9)
    n_runs = int(s["runs"].min())
    fig.suptitle(f"Adding training data from more hospitals: results at an unseen hospital "
                 f"(mean ± SD over {n_runs} seeds)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "hospitals_curve.png", dpi=200)
    print(s.round(3).to_string(index=False))
    print(f"\nSaved {OUT / 'hospitals_curve.png'}")


if __name__ == "__main__":
    main()
