"""
seeds_compare.py
----------------
Is the multi-centre gain real, or luck? Compares baseline vs multicentre trained
with 3 different random seeds (42, 1, 2) on the CVC-ClinicDB test sequences.

Expects these runs (train with: python train.py --exp <exp> --epochs 50 --seed <n>):
  runs/baseline, runs/baseline_s1, runs/baseline_s2
  runs/multicentre, runs/multicentre_s1, runs/multicentre_s2

Outputs (in results/):
  seeds.csv            every metric for every run
  seeds_summary.csv    mean and standard deviation per model, plus how often multicentre won

Usage:
    python seeds_compare.py
"""

from pathlib import Path

import pandas as pd
from ultralytics import YOLO

from metrics import CHOSEN_THRESHOLD, frame_stats, predict_folder
from per_polyp import evaluate as per_polyp_eval

SEEDS = {42: "", 1: "_s1", 2: "_s2"}
MODELS = ["baseline", "multicentre", "multicentre3", "multicentre4"]
TEST = Path("data/yolo/cvc/images/test")
OUT = Path("results")


def run_metrics(name, images):
    w = Path(f"runs/{name}/weights/best.pt")
    if not w.exists():
        return None
    m = YOLO(str(w)).val(data="data/cvc_test.yaml", split="test", plots=False, verbose=False,
                         project=str(Path("runs/eval").resolve()), name=f"seed_{name}", exist_ok=True)
    data = predict_folder(w, images)
    s10, s25 = frame_stats(data, CHOSEN_THRESHOLD), frame_stats(data, 0.25)
    pp, _ = per_polyp_eval(name, images)
    return {"mAP50": m.box.map50, "mAP50-95": m.box.map,
            "recall @0.10": s10["recall"], "false alarms/frame @0.10": s10["fa_per_frame"],
            "recall @0.25": s25["recall"], "false alarms/frame @0.25": s25["fa_per_frame"],
            "polyps caught >=50% frames": pp["polyps found in >=50% of frames"]}


def main():
    OUT.mkdir(exist_ok=True)
    images = sorted(TEST.iterdir())
    rows = []
    for model in MODELS:
        for seed, suf in SEEDS.items():
            r = run_metrics(model + suf, images)
            if r is None:
                print(f"missing runs/{model + suf}, skipping")
                continue
            rows.append({"model": model, "seed": seed, **{k: round(float(v), 3) for k, v in r.items()}})
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No runs found.")
    df.to_csv(OUT / "seeds.csv", index=False)
    print("\nEvery run (CVC test, new hospital):\n")
    print(df.to_string(index=False))

    metrics = [c for c in df.columns if c not in ("model", "seed")]
    summary = []
    for model, g in df.groupby("model", sort=False):
        row = {"model": model, "runs": len(g)}
        for c in metrics:
            row[c] = f"{g[c].mean():.3f} ± {g[c].std(ddof=0):.3f}"
        summary.append(row)

    # Head-to-head per seed against the baseline: higher is better except false alarms
    piv = df.pivot(index="seed", columns="model")
    if "baseline" in df.model.values:
        for other in [m for m in MODELS if m != "baseline" and m in df.model.values]:
            wins = {"model": f"{other} beats baseline (same seed)", "runs": ""}
            for c in metrics:
                b, m = piv[c]["baseline"], piv[c][other]
                better = (m < b) if "false alarms" in c else (m > b)
                wins[c] = f"{int(better.sum())} of {int((b.notna() & m.notna()).sum())}"
            summary.append(wins)
    sm = pd.DataFrame(summary)
    sm.to_csv(OUT / "seeds_summary.csv", index=False)
    print("\nMean ± standard deviation over seeds:\n")
    print(sm.to_string(index=False))
    print(f"\nSaved {OUT/'seeds.csv'} and {OUT/'seeds_summary.csv'}")


if __name__ == "__main__":
    main()
