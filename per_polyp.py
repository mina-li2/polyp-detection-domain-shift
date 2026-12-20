"""
per_polyp.py
------------
In a real colonoscopy a polyp is visible across many frames. Missing it in one
frame doesn't matter if the model flags it in others. This script measures:

  per-frame recall : share of polyp boxes detected in individual frames
  per-polyp recall : share of polyps (CVC video sequences) detected in at least
                     one frame, and in at least half of their frames

It also builds the data-efficiency chart: how recall on the new hospital changes
with the number of CVC sequences used for fine-tuning (0 = baseline).

All numbers use the CVC test sequences (9-29) at the screening threshold (0.10).

Outputs (in results/):
  per_polyp.csv          per-frame and per-polyp results for every model
  per_sequence.csv       how many frames of each polyp each model caught
  data_efficiency.png    recall vs amount of new-hospital fine-tuning data

Usage:
    python per_polyp.py
"""

from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from metrics import (CHOSEN_THRESHOLD, frame_number, frame_stats, match, predict_folder,
                     sequence_of, weights_for)

IMG_DIR = Path("data/yolo/cvc/images/test")
OUT = Path("results")
MAIN = ["baseline", "strongaug", "multicentre", "multicentre3", "multicentre4", "finetune"]
DATA_EFF = {0: "baseline", 1: "finetune_seq1", 2: "finetune_seq2", 3: "finetune_seq3", 5: "finetune"}


def seq_of_image(p):
    return sequence_of(frame_number(Path(p).name.split("_", 1)[1]))


def evaluate(exp, images, t=CHOSEN_THRESHOLD):
    weights = weights_for(exp)
    if weights is None:
        return None, None
    data = predict_folder(weights, images)
    fs = frame_stats(data, t)

    per_seq = defaultdict(lambda: [0, 0])  # seq -> [frames where every polyp box was found, frames]
    for img, preds, gt in data:
        tp, _ = match(preds, gt, t)
        s = seq_of_image(img)
        per_seq[s][0] += int(tp == len(gt) and len(gt) > 0)
        per_seq[s][1] += 1

    n = len(per_seq)
    any_hit = sum(1 for hit, _ in per_seq.values() if hit > 0)
    half_hit = sum(1 for hit, tot in per_seq.values() if hit >= tot / 2)
    summary = {
        "experiment": exp,
        "frame recall": round(fs["recall"], 3),
        "false alarms per frame": round(fs["fa_per_frame"], 3),
        "polyps (sequences)": n,
        "polyps found in >=1 frame": any_hit,
        "per-polyp recall": round(any_hit / n, 3),
        "polyps found in >=50% of frames": half_hit,
        "per-polyp recall (>=50% frames)": round(half_hit / n, 3),
    }
    seq_rows = [{"experiment": exp, "sequence": s, "frames caught": h, "frames": tot,
                 "share caught": round(h / tot, 2)} for s, (h, tot) in sorted(per_seq.items())]
    return summary, seq_rows


def plot_data_efficiency(df):
    if len(df) < 2:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(df["cvc frames"], df["frame recall"], marker="o", color="#3B6EA8", label="per-frame recall")
    ax.plot(df["cvc frames"], df["per-polyp recall (>=50% frames)"], marker="s", color="#D9822B",
            label="polyps caught in ≥50% of frames")
    for _, r in df.iterrows():
        ax.annotate(f"{int(r['cvc sequences'])} seq", (r["cvc frames"], r["frame recall"]),
                    textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7)
    ax.set_xlabel("New-hospital frames added during fine-tuning")
    ax.set_ylabel(f"Recall on unseen sequences (threshold {CHOSEN_THRESHOLD})")
    ax.set_ylim(0, 1.05)
    ax.set_title("How much new-hospital data does it take?")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "data_efficiency.png", dpi=200)
    print(f"saved {OUT / 'data_efficiency.png'}")


def main():
    OUT.mkdir(exist_ok=True)
    images = sorted(IMG_DIR.iterdir())
    ft_imgs = sorted(Path("data/yolo/cvc/images/finetune").iterdir())

    summaries, seq_rows, cache = [], [], {}
    for exp in MAIN + [e for e in DATA_EFF.values() if e not in MAIN]:
        s, rows = evaluate(exp, images)
        if s is None:
            continue
        cache[exp] = s
        if exp in MAIN:
            summaries.append(s)
            seq_rows += rows
    if not summaries:
        raise SystemExit("No trained models found.")

    pd.DataFrame(summaries).to_csv(OUT / "per_polyp.csv", index=False)
    pd.DataFrame(seq_rows).to_csv(OUT / "per_sequence.csv", index=False)
    print(f"\nCVC test: {len(images)} frames, {summaries[0]['polyps (sequences)']} polyps "
          f"(video sequences), threshold {CHOSEN_THRESHOLD}\n")
    print(pd.DataFrame(summaries).to_string(index=False))

    eff = []
    for k, exp in DATA_EFF.items():
        if exp in cache:
            n_frames = sum(1 for p in ft_imgs if seq_of_image(p) <= k)
            eff.append({"cvc sequences": k, "cvc frames": n_frames, **cache[exp]})
    eff = pd.DataFrame(eff)
    if len(eff) > 1:
        eff.to_csv(OUT / "data_efficiency.csv", index=False)
        print("\nData efficiency:\n" + eff[["cvc sequences", "cvc frames", "frame recall",
              "false alarms per frame", "per-polyp recall", "per-polyp recall (>=50% frames)"]]
              .to_string(index=False))
        plot_data_efficiency(eff)
    print(f"\nSaved {OUT/'per_polyp.csv'} and {OUT/'per_sequence.csv'}")


if __name__ == "__main__":
    main()
