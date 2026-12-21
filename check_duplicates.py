"""
check_duplicates.py
-------------------
Second, stricter leakage check for PolypGen. prepare_data.py already dropped PolypGen
frames whose whole-image hash matched a CVC-ClinicDB or Kvasir val/test image. Whole-image
hashes are dominated by the black octagonal border that many endoscopes add, so this script
compares only the CENTRE of each image (middle 60%), where the tissue is, with a larger
256-bit hash, and also checks horizontally flipped copies.

Compares every PolypGen training frame with every CVC-ClinicDB frame (all splits) and every
Kvasir val/test image.

Outputs (in results/):
  duplicate_check.csv   closest protected image for each PolypGen frame and its distance
  duplicate_check.jpg   the 12 closest pairs (PolypGen left, protected image right)

Usage:
    python check_duplicates.py
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

YOLO = Path("data/yolo")
OUT = Path("results")
EXTS = {".jpg", ".jpeg", ".png"}
FLAG = 20  # of 256 bits; pairs this close are printed as possible duplicates


def centre_hash(img, size=16):
    h, w = img.shape[:2]
    c = img[int(h * .2):int(h * .8), int(w * .2):int(w * .8)]
    g = cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), (size + 1, size), interpolation=cv2.INTER_AREA)
    return np.packbits((g[:, 1:] > g[:, :-1]).flatten())


def hashes(folders, flips=False):
    names, hs = [], []
    for d in folders:
        for p in sorted(d.iterdir()) if d.exists() else []:
            if p.suffix.lower() not in EXTS:
                continue
            img = cv2.imread(str(p))
            names.append(p)
            hs.append(centre_hash(img))
            if flips:
                names.append(p)
                hs.append(centre_hash(cv2.flip(img, 1)))
    return names, np.array(hs, dtype=np.uint8)


def main():
    OUT.mkdir(exist_ok=True)
    pg_names, pg = hashes([YOLO / "polypgen/images/train"], flips=True)
    pr_names, pr = hashes([YOLO / "cvc/images" / s for s in ("finetune", "val", "test")] +
                          [YOLO / "kvasir/images" / s for s in ("val", "test")])
    if not len(pg) or not len(pr):
        raise SystemExit("Run prepare_data.py with --polypgen first.")
    # Hamming distance between every PolypGen hash and every protected hash
    lut = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)
    dist = np.stack([lut[np.bitwise_xor(h, pr)].sum(1) for h in pg])
    best = dist.argmin(1)
    rows = pd.DataFrame({"polypgen": [p.name for p in pg_names],
                         "nearest_protected": [pr_names[j].name for j in best],
                         "distance": dist[np.arange(len(pg)), best]})
    rows = rows.sort_values("distance").drop_duplicates("polypgen")
    rows.to_csv(OUT / "duplicate_check.csv", index=False)

    print(f"Compared {rows.shape[0]} PolypGen frames (and their mirror images) with "
          f"{len(pr)} CVC-ClinicDB / Kvasir val-test images, centre crops, 256-bit hash.")
    print("Closest distances:", rows.distance.head(10).tolist())
    print(f"Pairs within {FLAG} bits (possible duplicates): {(rows.distance <= FLAG).sum()}")
    print("Distance distribution (all frames):")
    print(rows.distance.describe().round(1).to_string())

    lookup_pg = {p.name: p for p in pg_names}
    lookup_pr = {p.name: p for p in pr_names}
    tiles = []
    for _, r in rows.head(12).iterrows():
        a, b = cv2.imread(str(lookup_pg[r.polypgen])), cv2.imread(str(lookup_pr[r.nearest_protected]))
        pair = np.hstack([cv2.resize(a, (256, 208)), cv2.resize(b, (256, 208))])
        cv2.putText(pair, f"d={r.distance}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles.append(pair)
    cv2.imwrite(str(OUT / "duplicate_check.jpg"), np.vstack(tiles))
    print(f"Saved {OUT / 'duplicate_check.csv'} and {OUT / 'duplicate_check.jpg'}")


if __name__ == "__main__":
    main()
