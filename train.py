"""
train.py
--------
  baseline  : Train on Kvasir (hospital A) only.
  strongaug : Kvasir only, with heavy colour/brightness/rotation augmentation.
  multicentre: Train from scratch (COCO weights) on Kvasir (Norway) + ETIS-Larib (Paris),
              validated on Kvasir like the baseline. No Barcelona data is used.
  multicentre3: Same, plus BKAI-IGH NeoPolyp (Hanoi): three training hospitals.
  multicentre4: Same, plus PolypGen single frames (6 more centres).
  finetune  : Continue training the baseline on Kvasir + CVC fine-tuning sequences
              (hospital B). The checkpoint is chosen by RECALL on separate CVC
              validation sequences, because missing a polyp is the costly error.

Usage:
    python train.py --exp baseline --epochs 50
    python train.py --exp strongaug --epochs 50
    python train.py --exp multicentre --epochs 50   # needs prepare_data.py --etis
    python train.py --exp multicentre3 --epochs 50  # needs --etis and --bkai
    python train.py --exp multicentre4 --epochs 50  # needs --etis, --bkai and --polypgen
    python train.py --exp finetune                  # uses all 5 fine-tuning sequences
    python train.py --exp finetune --ft-seqs 1      # data-efficiency runs: 1, 2, 3 sequences

Weights: runs/<name>/weights/best.pt (fine-tuned runs also get best_recall.pt)
"""

import argparse
import shutil
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

from metrics import CHOSEN_THRESHOLD, frame_number, frame_stats, predict_folder, sequence_of

COMMON = dict(
    imgsz=640,
    batch=16,
    patience=20,      # stop early if validation score stops improving
    project=str(Path("runs").resolve()),  # absolute path so weights land in runs/<name>/
    exist_ok=True,
    seed=42,
    plots=True,
)

STRONG_AUG = dict(
    hsv_h=0.03, hsv_s=0.8, hsv_v=0.6,  # colour and brightness: scopes and lighting differ
    degrees=20, flipud=0.5, fliplr=0.5, scale=0.5, mixup=0.1,
)

YOLO_DIR = Path("data/yolo").resolve()
MAX_FA_PER_FRAME = 0.5   # false-alarm budget when choosing the fine-tuned checkpoint


def finetune_data_yaml(n_seqs):
    """Training list = all Kvasir train images + CVC fine-tuning images from sequences 1..n_seqs."""
    kvasir = sorted((YOLO_DIR / "kvasir/images/train").iterdir())
    cvc = [p for p in sorted((YOLO_DIR / "cvc/images/finetune").iterdir())
           if sequence_of(frame_number(p.name.split("_", 1)[1])) <= n_seqs]
    if not cvc:
        raise SystemExit("No CVC fine-tuning images found. Rerun prepare_data.py.")
    lst = Path(f"data/finetune_seq{n_seqs}.txt").resolve()
    lst.write_text("\n".join(str(p) for p in kvasir + cvc) + "\n")
    yaml = Path(f"data/finetune_seq{n_seqs}.yaml")
    yaml.write_text(f"train: {lst}\nval: {YOLO_DIR / 'cvc/images/val'}\nnames:\n  0: polyp\n")
    print(f"Fine-tuning on {len(kvasir)} Kvasir + {len(cvc)} CVC images (sequences 1-{n_seqs})")
    return yaml, len(cvc)


def select_by_recall(run_dir: Path):
    """Score every saved epoch on the CVC validation sequences and keep the one that
    misses the fewest polyps at the screening threshold, among checkpoints with at most
    MAX_FA_PER_FRAME false alarms per frame (ties: fewer false alarms). The cap stops it
    from picking a half-trained checkpoint that flags everything."""
    wdir = run_dir / "weights"
    ckpts = sorted(wdir.glob("epoch*.pt"), key=lambda p: int(p.stem[5:])) + [wdir / "last.pt"]
    val_imgs = sorted((YOLO_DIR / "cvc/images/val").iterdir())
    rows = []
    for ck in ckpts:
        s = frame_stats(predict_folder(ck, val_imgs), CHOSEN_THRESHOLD)
        rows.append({"checkpoint": ck.name, "val_recall": round(s["recall"], 3),
                     "val_fa_per_frame": round(s["fa_per_frame"], 3)})
    df = pd.DataFrame(rows)
    df.to_csv(run_dir / "checkpoint_selection.csv", index=False)
    ok = df[df["val_fa_per_frame"] <= MAX_FA_PER_FRAME]
    if ok.empty:
        print(f"warning: no checkpoint under {MAX_FA_PER_FRAME} false alarms/frame, taking the fewest")
        best = df.sort_values("val_fa_per_frame").iloc[0]
    else:
        best = ok.sort_values(["val_recall", "val_fa_per_frame"], ascending=[False, True]).iloc[0]
    shutil.copy(wdir / best["checkpoint"], wdir / "best_recall.pt")
    for ck in wdir.glob("epoch*.pt"):  # free disk space, these are ~40 MB each
        ck.unlink()
    print(f"Selected {best['checkpoint']}: CVC val recall {best['val_recall']:.3f}, "
          f"{best['val_fa_per_frame']:.2f} false alarms/frame -> {wdir / 'best_recall.pt'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=["baseline", "strongaug", "multicentre", "multicentre3", "multicentre4", "finetune"], required=True)
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42,
                    help="random seed; runs with a seed other than 42 are saved as <exp>_s<seed>")
    ap.add_argument("--ft-seqs", type=int, default=5, choices=[1, 2, 3, 4, 5],
                    help="how many CVC fine-tuning sequences to use (5 = all)")
    args = ap.parse_args()
    COMMON["seed"] = args.seed
    suffix = "" if args.seed == 42 else f"_s{args.seed}"

    if args.exp == "baseline":
        YOLO(args.model).train(data="data/kvasir.yaml", name="baseline" + suffix,
                               epochs=args.epochs or 100, **COMMON)
        name = "baseline" + suffix

    elif args.exp == "strongaug":
        YOLO(args.model).train(data="data/kvasir.yaml", name="strongaug" + suffix,
                               epochs=args.epochs or 100, **COMMON, **STRONG_AUG)
        name = "strongaug" + suffix

    elif args.exp in ("multicentre", "multicentre3", "multicentre4"):
        # multicentre  = Kvasir (Norway) + ETIS (Paris)
        # multicentre3 = Kvasir (Norway) + ETIS (Paris) + BKAI (Hanoi)
        # multicentre4 = those three + PolypGen (6 centres)
        extras = {"multicentre": ["etis"], "multicentre3": ["etis", "bkai"],
                  "multicentre4": ["etis", "bkai", "polypgen"]}[args.exp]
        files = sorted((YOLO_DIR / "kvasir/images/train").iterdir())
        counts = [f"{len(files)} Kvasir"]
        for e in extras:
            d = YOLO_DIR / e / "images/train"
            if not d.exists():
                raise SystemExit(f"No {e.upper()} data. Run prepare_data.py with --{e} first.")
            imgs = sorted(d.iterdir())
            files += imgs
            counts.append(f"{len(imgs)} {e.upper()}")
        lst = Path(f"data/{args.exp}_train.txt").resolve()
        lst.write_text("\n".join(str(p) for p in files) + "\n")
        yaml = Path(f"data/{args.exp}.yaml")
        yaml.write_text(f"train: {lst}\nval: {YOLO_DIR / 'kvasir/images/val'}\nnames:\n  0: polyp\n")
        print("Training on " + " + ".join(counts) + " images")
        YOLO(args.model).train(data=str(yaml), name=args.exp + suffix,
                               epochs=args.epochs or 100, **COMMON)
        name = args.exp + suffix

    else:
        base = Path("runs/baseline/weights/best.pt")
        if not base.exists():
            raise SystemExit("Run the baseline experiment first (python train.py --exp baseline)")
        yaml, _ = finetune_data_yaml(args.ft_seqs)
        name = "finetune" if args.ft_seqs == 5 else f"finetune_seq{args.ft_seqs}"
        run_dir = Path("runs") / name
        if run_dir.exists():
            shutil.rmtree(run_dir)  # don't mix checkpoints from an older run
        common = {**COMMON, "patience": 100}  # train all epochs; we select by recall afterwards
        YOLO(str(base)).train(data=str(yaml), name=name, epochs=args.epochs or 30,
                              lr0=0.002, save_period=1, **common)
        select_by_recall(run_dir)

    print(f"Finished: runs/{name}/weights/")


if __name__ == "__main__":
    main()
