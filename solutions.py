"""
solutions.py
------------
Two fixes for the new-hospital drop that need NO retraining:

  colour norm : recolour each new-hospital frame so its colour and brightness
                statistics (LAB mean/std) match the training hospital's average
                (Reinhard colour transfer). Needs no labels from the new hospital.
  temporal    : keep a box only if a polyp is also detected (IoU >= 0.3) in at
                least K of the neighbouring frames (+/- W) of the same video.
                One-frame "flicker" false alarms disappear, so a lower threshold
                can be used to catch more polyps.

Variants compared on the CVC-ClinicDB test sequences (9-29), baseline model:
  baseline, colour norm, temporal, colour norm + temporal

Outputs (in results/):
  solutions.csv          recall / false alarms / per-polyp recall at every threshold
  solutions_curve.png    recall vs false alarms per frame for each variant

Usage:
    python solutions.py
    python solutions.py --budget 0.3 --window 2 --min-support 2
"""

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO

from metrics import frame_number, iou, load_gt, match, sequence_of, weights_for

TEST_DIR = Path("data/yolo/cvc/images/test")
SOURCE_DIR = Path("data/yolo/kvasir/images/train")
OUT = Path("results")
THRESHOLDS = np.round(np.concatenate([[0.01, 0.02, 0.03], np.arange(0.05, 0.91, 0.05)]), 2)
COLORS = {"baseline": "#3B6EA8", "colour norm": "#2E9E6B",
          "temporal": "#D9822B", "colour norm + temporal": "#B03A6E"}


# ------------------------------------------------------------ colour normalisation
def lab_stats(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    return lab.reshape(-1, 3).mean(0), lab.reshape(-1, 3).std(0) + 1e-6


def source_stats(paths):
    means, stds = zip(*(lab_stats(cv2.imread(str(p))) for p in paths))
    return np.mean(means, 0), np.mean(stds, 0)


def normalise(img, tgt_mean, tgt_std):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    m, s = lab.reshape(-1, 3).mean(0), lab.reshape(-1, 3).std(0) + 1e-6
    lab = (lab - m) / s * tgt_std + tgt_mean
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


# ------------------------------------------------------------ prediction
def predict(model, images, transform=None):
    out = []
    for p in images:
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        if transform is not None:
            img = transform(img)
        r = model.predict(img, conf=0.01, verbose=False)[0]
        preds = [b.xyxy[0].tolist() + [float(b.conf)] for b in r.boxes]
        out.append((p, preds, load_gt(p, w, h)))
    return out


# ------------------------------------------------------------ temporal filter
def seq_of(p):
    return sequence_of(frame_number(Path(p).name.split("_", 1)[1]))


def temporal_filter(data, t, window, min_support):
    """Return per-frame prediction lists keeping only boxes supported by neighbours."""
    by_seq = defaultdict(list)
    for i, (p, _, _) in enumerate(data):
        by_seq[seq_of(p)].append(i)
    kept = [None] * len(data)
    for idxs in by_seq.values():
        idxs.sort(key=lambda i: frame_number(Path(data[i][0]).name.split("_", 1)[1]))
        live = [[q for q in data[i][1] if q[4] >= t] for i in idxs]
        for k, i in enumerate(idxs):
            keep = []
            for p in live[k]:
                support = 0
                for j in range(max(0, k - window), min(len(idxs), k + window + 1)):
                    if j != k and any(iou(p, q) >= 0.3 for q in live[j]):
                        support += 1
                if support >= min_support:
                    keep.append(p)
            kept[i] = keep
    return kept


# ------------------------------------------------------------ scoring
def score(data, kept_preds, t):
    tp = fp = n_gt = 0
    per_seq = defaultdict(lambda: [0, 0])
    for (p, _, gt), preds in zip(data, kept_preds):
        a, b = match(preds, gt, t)
        tp, fp, n_gt = tp + a, fp + b, n_gt + len(gt)
        s = per_seq[seq_of(p)]
        s[0] += int(a == len(gt) and len(gt) > 0)
        s[1] += 1
    n = len(per_seq)
    return {"recall": tp / max(n_gt, 1), "missed": n_gt - tp,
            "fa_per_frame": fp / max(len(data), 1),
            "per_polyp_any": sum(h > 0 for h, _ in per_seq.values()) / n,
            "per_polyp_half": sum(h >= tot / 2 for h, tot in per_seq.values()) / n}


def sweep(name, data, temporal, window, min_support):
    rows = []
    for t in THRESHOLDS:
        kept = (temporal_filter(data, t, window, min_support) if temporal
                else [[q for q in preds if q[4] >= t] for _, preds, _ in data])
        s = score(data, kept, t)
        rows.append({"variant": name, "threshold": t, "recall": round(s["recall"], 3),
                     "missed polyps": s["missed"],
                     "false alarms per frame": round(s["fa_per_frame"], 3),
                     "per-polyp recall": round(s["per_polyp_any"], 3),
                     "per-polyp recall (>=50% frames)": round(s["per_polyp_half"], 3)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="baseline", help="which trained model to use")
    ap.add_argument("--budget", type=float, default=0.3, help="false alarms per frame allowed")
    ap.add_argument("--window", type=int, default=2, help="neighbouring frames each side")
    ap.add_argument("--min-support", type=int, default=2, help="neighbours that must agree")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    weights = weights_for(args.exp)
    if weights is None:
        raise SystemExit(f"No weights for {args.exp}")
    model = YOLO(str(weights))
    images = sorted(TEST_DIR.iterdir())

    print("Computing training-hospital colour statistics...")
    mean, std = source_stats(sorted(SOURCE_DIR.iterdir()))
    print("Predicting on original frames...")
    raw = predict(model, images)
    print("Predicting on colour-normalised frames...")
    normed = predict(model, images, lambda im: normalise(im, mean, std))

    rows = (sweep("baseline", raw, False, args.window, args.min_support)
            + sweep("colour norm", normed, False, args.window, args.min_support)
            + sweep("temporal", raw, True, args.window, args.min_support)
            + sweep("colour norm + temporal", normed, True, args.window, args.min_support))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "solutions.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, g in df.groupby("variant", sort=False):
        ax.plot(g["false alarms per frame"], g["recall"], marker="o", ms=3, label=name, color=COLORS[name])
    ax.axvline(args.budget, ls="--", lw=1, color="#888888")
    ax.text(args.budget, 0.02, f" budget {args.budget}", fontsize=8, color="#666666")
    ax.set_xlabel("False alarms per frame (lower is better)")
    ax.set_ylabel("Recall: share of polyps caught")
    ax.set_title(f"Fixes without retraining ({args.exp} model, new hospital)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "solutions_curve.png", dpi=200)

    print(f"\nCVC test: {len(images)} frames. Best result for each fix with at most "
          f"{args.budget} false alarms per frame:\n")
    best = []
    for name, g in df.groupby("variant", sort=False):
        ok = g[g["false alarms per frame"] <= args.budget]
        if ok.empty:
            continue
        best.append(ok.sort_values(["recall", "false alarms per frame"], ascending=[False, True]).iloc[0])
    print(pd.DataFrame(best).to_string(index=False))
    print("\nAt the chosen screening threshold 0.10:\n")
    print(df[df["threshold"] == 0.10].to_string(index=False))
    print(f"\nSaved {OUT/'solutions.csv'} and {OUT/'solutions_curve.png'}")


if __name__ == "__main__":
    main()
