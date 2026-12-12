"""
prepare_data.py
---------------
Converts the two polyp datasets (which come with segmentation MASKS) into
YOLO detection format (one bounding box per polyp).

Why masks -> boxes?  Both datasets give a black/white mask showing exactly
which pixels are polyp. YOLO detection wants boxes, so for every separate
white blob in the mask we draw the tightest box around it.

Output layout:
    data/yolo/kvasir/images/{train,val,test}   + matching labels/
    data/yolo/cvc/images/{finetune,val,test}   + matching labels/
    data/kvasir.yaml      -> train/val/test all from Kvasir (hospital A)
    data/cvc_test.yaml    -> CVC-ClinicDB val + test frames (hospital B)

CVC-ClinicDB is split by VIDEO SEQUENCE so no polyp appears in two splits:
    sequences 1-5   (103 frames) -> finetune   (only used by the fine-tuning runs)
    sequences 6-8   ( 74 frames) -> val        (picks the best fine-tuned checkpoint)
    sequences 9-29  (435 frames) -> test       (never used for training or selection)

Usage:
    python prepare_data.py --kvasir raw/Kvasir-SEG --cvc raw/CVC-ClinicDB
"""

import argparse
import random
import re
import shutil
from pathlib import Path

import cv2
import numpy as np

from metrics import frame_number, sequence_of

IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
MIN_BLOB_FRACTION = 0.001  # ignore mask specks smaller than 0.1% of the image
FINETUNE_SEQS = 5           # CVC sequences 1-5 for fine-tuning
VAL_SEQS = 3                # CVC sequences 6-8 for picking the fine-tuned checkpoint


# ---------------------------------------------------------------- helpers
def find_dir(root: Path, candidates):
    """Find the first sub-folder (searching recursively) whose name matches one of the candidates."""
    candidates = [c.lower() for c in candidates]
    for p in sorted(root.rglob("*")):
        if p.is_dir() and p.name.lower() in candidates:
            return p
    raise FileNotFoundError(f"Couldn't find any of {candidates} inside {root}")


def list_images(folder: Path):
    return {p.stem: p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS}


def mask_to_yolo_boxes(mask_path: Path):
    """Read a mask, split it into separate blobs, return YOLO boxes (cx, cy, w, h normalised)."""
    mask = cv2.imread(str(mask_path), cv2.IMREAD_COLOR)
    if mask is None:
        raise ValueError(f"Could not read mask {mask_path}")
    # Take the brightest channel so coloured masks (BKAI: red/green polyps on black)
    # work the same as black-and-white ones.
    mask = mask.max(axis=2)
    h, w = mask.shape
    # JPG masks (Kvasir) have fuzzy edges, so threshold to pure black/white
    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    boxes = []
    for i in range(1, n):  # label 0 is background
        x, y, bw, bh, area = stats[i]
        if area < MIN_BLOB_FRACTION * h * w:
            continue
        boxes.append(((x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h))
    return boxes


def write_sample(img_path: Path, mask_path: Path, out_root: Path, split: str, prefix: str):
    img_out = out_root / "images" / split
    lbl_out = out_root / "labels" / split
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    name = f"{prefix}_{img_path.stem}"
    if img_path.suffix.lower() in {".tif", ".tiff", ".bmp"}:
        img = cv2.imread(str(img_path))
        cv2.imwrite(str(img_out / f"{name}.png"), img)
    else:
        shutil.copy(img_path, img_out / f"{name}{img_path.suffix.lower()}")

    boxes = mask_to_yolo_boxes(mask_path)
    with open(lbl_out / f"{name}.txt", "w") as f:
        for cx, cy, bw, bh in boxes:
            f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
    return len(boxes)


def pair_up(img_dir: Path, mask_dir: Path):
    imgs, masks = list_images(img_dir), list_images(mask_dir)
    common = sorted(set(imgs) & set(masks))
    if not common:
        # Some datasets (e.g. ETIS-Larib) name masks differently, like "p12" for image "12":
        # fall back to matching on the number in the filename.
        def num(k):
            m = re.search(r"\d+", k)
            return m.group() if m else k
        imgs = {num(k): v for k, v in imgs.items()}
        masks = {num(k): v for k, v in masks.items()}
        common = sorted(set(imgs) & set(masks))
    if not common:
        raise RuntimeError(f"No matching image/mask filenames between {img_dir} and {mask_dir}")
    missing = len(imgs) - len(common)
    if missing:
        print(f"  warning: {missing} images had no mask and were skipped")
    return [(imgs[k], masks[k]) for k in common]


# ---------------------------------------------------------------- datasets
def prepare_kvasir(kvasir_root: Path, out_root: Path, seed: int):
    print("Kvasir-SEG (hospital A, used for training)")
    pairs = pair_up(find_dir(kvasir_root, ["images"]), find_dir(kvasir_root, ["masks"]))
    random.Random(seed).shuffle(pairs)
    n = len(pairs)
    n_train, n_val = int(0.8 * n), int(0.1 * n)
    splits = {
        "train": pairs[:n_train],
        "val": pairs[n_train:n_train + n_val],
        "test": pairs[n_train + n_val:],
    }
    for split, items in splits.items():
        boxes = sum(write_sample(i, m, out_root, split, "kvasir") for i, m in items)
        print(f"  {split:6s}: {len(items):4d} images, {boxes:4d} polyp boxes")


def prepare_cvc(cvc_root: Path, out_root: Path):
    print("CVC-ClinicDB (hospital B, the 'new hospital' test)")
    pairs = pair_up(
        find_dir(cvc_root, ["original", "images"]),
        find_dir(cvc_root, ["ground truth", "groundtruth", "masks"]),
    )
    # Split by video sequence: neighbouring frames of one video are near-duplicates,
    # so a polyp must never appear in two different splits.
    def split_of(seq):
        if seq <= FINETUNE_SEQS:
            return "finetune"
        if seq <= FINETUNE_SEQS + VAL_SEQS:
            return "val"
        return "test"

    splits = {"finetune": [], "val": [], "test": []}
    for img, mask in pairs:
        seq = sequence_of(frame_number(img))
        splits[split_of(seq)].append((img, mask))
    for split, items in splits.items():
        seqs = sorted({sequence_of(frame_number(i)) for i, _ in items})
        boxes = sum(write_sample(i, m, out_root, split, "cvc") for i, m in items)
        print(f"  {split:8s}: {len(items):4d} images, {boxes:4d} polyp boxes, "
              f"sequences {seqs[0]}-{seqs[-1]}")


def image_dir_with_most_files(root: Path, exclude: Path):
    """Folder (anywhere under root) holding the most image files, other than `exclude`."""
    best, best_n = None, 0
    for d in [root, *root.rglob("*")]:
        if d.is_dir() and d.resolve() != exclude.resolve():
            n = len(list_images(d))
            if n > best_n:
                best, best_n = d, n
    if best is None:
        raise FileNotFoundError(f"No image folder found inside {root}")
    return best


def prepare_etis(etis_root: Path, out_root: Path):
    print("ETIS-Larib (hospital C, Paris, extra training data)")
    mask_dir = find_dir(etis_root, ["ground truth", "groundtruth", "ground_truth", "masks"])
    # The official release keeps images in a folder named after the dataset itself,
    # so pick the folder with the most images that isn't the mask folder.
    img_dir = image_dir_with_most_files(etis_root, mask_dir)
    pairs = pair_up(img_dir, mask_dir)
    boxes = sum(write_sample(i, m, out_root, "train", "etis") for i, m in pairs)
    print(f"  train   : {len(pairs):4d} images, {boxes:4d} polyp boxes (all used for training)")


def best_named_dir(root: Path, names):
    """Among folders named one of `names`, the one holding the most images."""
    names = [n.lower() for n in names]
    cands = [d for d in [root, *root.rglob("*")] if d.is_dir() and d.name.lower() in names]
    cands = [(len(list_images(d)), d) for d in cands]
    cands = [c for c in cands if c[0] > 0]
    if not cands:
        raise FileNotFoundError(f"No folder named {names} with images inside {root}")
    return max(cands, key=lambda c: c[0])[1]


def prepare_bkai(bkai_root: Path, out_root: Path):
    print("BKAI-IGH NeoPolyp (hospital D, Hanoi, extra training data)")
    mask_dir = best_named_dir(bkai_root, ["train_gt"])
    img_dir = best_named_dir(bkai_root, ["train"])
    pairs = pair_up(img_dir, mask_dir)
    boxes = sum(write_sample(i, m, out_root, "train", "bkai") for i, m in pairs)
    print(f"  train   : {len(pairs):4d} images, {boxes:4d} polyp boxes (all used for training)")


def write_yamls(data_dir: Path):
    yolo = (data_dir / "yolo").resolve()
    names = "names:\n  0: polyp\n"
    (data_dir / "kvasir.yaml").write_text(
        f"path: {yolo / 'kvasir'}\ntrain: images/train\nval: images/val\ntest: images/test\n{names}"
    )
    (data_dir / "cvc_test.yaml").write_text(
        f"path: {yolo / 'cvc'}\ntrain: images/finetune\nval: images/val\ntest: images/test\n{names}"
    )
    print(f"Wrote kvasir.yaml and cvc_test.yaml to {data_dir}/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kvasir", required=True, type=Path, help="unzipped Kvasir-SEG folder")
    ap.add_argument("--cvc", required=True, type=Path, help="unzipped CVC-ClinicDB folder")
    ap.add_argument("--etis", type=Path, default=None,
                    help="optional: unzipped ETIS-Larib folder (extra training hospital)")
    ap.add_argument("--bkai", type=Path, default=None,
                    help="optional: unzipped BKAI-IGH NeoPolyp folder (extra training hospital)")
    ap.add_argument("--out", default=Path("data"), type=Path)
    ap.add_argument("--seed", default=42, type=int)
    args = ap.parse_args()

    yolo_root = args.out / "yolo"
    if yolo_root.exists():
        shutil.rmtree(yolo_root)  # start clean so reruns don't double up files

    prepare_kvasir(args.kvasir, yolo_root / "kvasir", args.seed)
    prepare_cvc(args.cvc, yolo_root / "cvc")
    if args.etis:
        prepare_etis(args.etis, yolo_root / "etis")
    if args.bkai:
        prepare_bkai(args.bkai, yolo_root / "bkai")
    write_yamls(args.out)
    print("Done. Next: python train.py --exp baseline")


if __name__ == "__main__":
    main()
